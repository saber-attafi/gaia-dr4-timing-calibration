#!/usr/bin/env python3
"""Fetch live TAP_SCHEMA.columns and chunked gaiadr4.nss_two_body_orbit rows for Villanova KIC crossmatches."""
import json
import os
import pickle
import time
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table
from astroquery.gaia import Gaia

BASE_DIR = "/home/antigravity/dr4_timing_cal"
DL_DIR = os.path.join(BASE_DIR, "downloads")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints", "nss_chunks")
os.makedirs(CKPT_DIR, exist_ok=True)


def log(msg):
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {msg}", flush=True)


def main():
    # 1. Inspect kepler_dr4_1to1.fits with memmap=True
    xmatch_path = os.path.join(DL_DIR, "kepler_dr4_1to1.fits")
    with fits.open(xmatch_path, memmap=True) as hdul:
        cols = hdul[1].columns.names
        kepid = np.asarray(hdul[1].data["kepid"], dtype=np.int64)
        source_id = np.asarray(hdul[1].data["source_id"], dtype=np.int64)
        has_nss = np.asarray(hdul[1].data["has_nss_two_body_orbit"]) if "has_nss_two_body_orbit" in cols else None
        ref_epoch_col = hdul[1].data["ref_epoch"][:5] if "ref_epoch" in cols else None
    log(f"kepler_dr4_1to1.fits: rows={len(kepid)}, unique_kic={len(np.unique(kepid))}, unique_source_id={len(np.unique(source_id))}")
    log(f"xmatch has_nss_two_body_orbit present: {has_nss is not None}, ref_epoch sample: {ref_epoch_col}")

    # 2. Read Villanova KICs
    vil_path = os.path.join(DL_DIR, "villanova_kepler_eb.csv")
    vil = pd.read_csv(vil_path, comment="#", header=None)
    # Parse header names from the last comment line starting with #KIC
    with open(vil_path) as f:
        header_line = None
        for line in f:
            if line.startswith("#KIC"):
                header_line = line.lstrip("#").strip().rstrip(",")
                break
    col_names = [c.strip() for c in header_line.split(",")]
    # Drop trailing empty column from trailing comma
    vil = vil.iloc[:, :len(col_names)]
    vil.columns = col_names
    log(f"Villanova rows={len(vil)}, unique KIC={vil['KIC'].nunique()}, cols={col_names}")

    # Crossmatch Villanova -> 1-to-1
    xm = pd.DataFrame({"kepid": kepid, "source_id": source_id})
    if has_nss is not None:
        xm["has_nss_two_body_orbit"] = has_nss
    vil_kics = set(vil["KIC"].astype(np.int64).unique())
    xm_vil = xm[xm["kepid"].isin(vil_kics)].copy()
    all_sids = sorted(xm_vil["source_id"].unique().tolist())
    log(f"Villanova KICs matched in 1-to-1: {xm_vil['kepid'].nunique()} / {len(vil_kics)}, unique source_ids={len(all_sids)}")

    # 3. Query live TAP_SCHEMA.columns for gaiadr4.nss_two_body_orbit
    log("Querying live TAP_SCHEMA.columns for gaiadr4.nss_two_body_orbit...")
    q_schema = (
        "SELECT column_name, datatype, unit, description "
        "FROM TAP_SCHEMA.columns "
        "WHERE table_name = 'gaiadr4.nss_two_body_orbit'"
    )
    job = Gaia.launch_job_async(q_schema)
    schema_tbl = job.get_results()
    schema_df = schema_tbl.to_pandas()
    schema_csv = os.path.join(BASE_DIR, "live_schema_full.csv")
    schema_df.to_csv(schema_csv, index=False)
    cols_present = set(schema_df["column_name"].astype(str).tolist())
    log(f"Live schema saved ({len(cols_present)} columns) -> {schema_csv}")

    # Log ref_epoch / time description from schema
    time_rows = schema_df[schema_df["column_name"].str.contains("time|peri|epoch|period", case=False, na=False)]
    log("Key time/period columns from live schema:")
    for _, r in time_rows.iterrows():
        log(f"  {r['column_name']:28s} unit={str(r['unit']):10s} desc={str(r['description'])[:110]}")

    # 4. Chunked async TAP query for ALL matched source_ids (do NOT pre-filter by has_nss flag, to be safe)
    wanted_cols = [
        "source_id", "solution_type", "nss_solution_type",
        "period", "period_error",
        "t_periastron", "t_periastron_error",
        "eccentricity", "eccentricity_error",
        "arg_periastron", "arg_periastron_error",
        "eclipse_time_primary", "eclipse_time_secondary",
        "eclipse_time_primary_error", "eclipse_time_secondary_error",
        "inclination", "inclination_error",
        "a_thiele_innes", "b_thiele_innes", "f_thiele_innes", "g_thiele_innes",
        "semi_major_axis", "semi_major_axis_error",
        "bit_index", "correlations", "flags", "significance", "goodness_of_fit",
        "ref_epoch",
    ]
    sel_cols = [c for c in wanted_cols if c in cols_present]
    log(f"Selecting {len(sel_cols)} columns from gaiadr4.nss_two_body_orbit: {sel_cols}")

    chunk_size = 1000
    chunks = [all_sids[i : i + chunk_size] for i in range(0, len(all_sids), chunk_size)]
    log(f"Fetching {len(all_sids)} source_ids in {len(chunks)} chunks...")
    for ci, ch in enumerate(chunks):
        cp = os.path.join(CKPT_DIR, f"chunk_{ci:03d}.pkl")
        if os.path.exists(cp):
            log(f"  Chunk {ci:03d} already cached -> {cp}")
            continue
        upload_tbl = Table({"source_id": np.asarray(ch, dtype=np.int64)})
        col_sql = ", ".join(f"n.{c}" for c in sel_cols)
        q = f"""
        SELECT {col_sql}
        FROM gaiadr4.nss_two_body_orbit AS n
        JOIN tap_upload.my_sids AS u
          ON n.source_id = u.source_id
        """
        for attempt in range(1, 5):
            try:
                j = Gaia.launch_job_async(
                    q,
                    upload_resource=upload_tbl,
                    upload_table_name="my_sids",
                    verbose=False,
                )
                res = j.get_results()
                # Convert to pandas preserving array columns (correlations) as Python lists/arrays
                data_dict = {}
                for cname in res.colnames:
                    col = res[cname]
                    if cname == "correlations":
                        vals = []
                        for v in col:
                            if v is None or np.ma.is_masked(v) and np.all(np.ma.getmaskarray(v)):
                                vals.append(None)
                            else:
                                vals.append(np.asarray(v, dtype=np.float64).tolist())
                        data_dict[cname] = vals
                    else:
                        arr = np.ma.filled(col.data, np.nan) if hasattr(col, "mask") and np.issubdtype(col.dtype, np.floating) else col.data
                        if col.dtype.kind in ("S", "U", "O"):
                            data_dict[cname] = [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr]
                        else:
                            data_dict[cname] = np.asarray(arr)
                df_c = pd.DataFrame(data_dict)
                with open(cp, "wb") as f:
                    pickle.dump(df_c, f)
                log(f"  Chunk {ci:03d}/{len(chunks)}: {len(ch)} sids -> {len(df_c)} NSS rows saved to {cp}")
                break
            except Exception as e:
                log(f"  Chunk {ci:03d} attempt {attempt} failed: {e}")
                time.sleep(3 * attempt)
        else:
            raise RuntimeError(f"Chunk {ci:03d} failed after 4 attempts.")

    # Summary of ref_epoch and fetched rows
    dfs = []
    for ci in range(len(chunks)):
        with open(os.path.join(CKPT_DIR, f"chunk_{ci:03d}.pkl"), "rb") as f:
            dfs.append(pickle.load(f))
    nss = pd.concat(dfs, ignore_index=True)
    log(f"DONE: total gaiadr4.nss_two_body_orbit rows={len(nss)}, unique source_id={nss['source_id'].nunique()}")
    if "ref_epoch" in nss.columns:
        log(f"Unique ref_epoch values in live data: {sorted(nss['ref_epoch'].dropna().unique().tolist())}")
    log(f"Solution types: {nss['solution_type'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
