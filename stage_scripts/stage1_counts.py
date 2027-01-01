#!/usr/bin/env python3
"""
stage1_counts.py -- Independent Stage 1 replication (COUNTS ONLY, STRICTLY OUTCOME-BLIND).
FORBIDDEN: DeltaT, z, any fractional cycle residual, any photometry/TPF/FLUX.
"""
import datetime
import glob
import hashlib
import json
import os
import pickle
import platform
import subprocess
import numpy as np
import pandas as pd
import astropy
import astroquery
import scipy
from astropy.io import fits

BASE_DIR = "/home/antigravity/dr4_timing_cal"
DL_DIR = os.path.join(BASE_DIR, "downloads")
KI_DIR = os.path.join(DL_DIR, "known_issues")
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints", "nss_chunks")
REPO_CAL = os.path.join(BASE_DIR, "gaia-dr4-timing-calibration")
REPO_K72 = os.path.join(BASE_DIR, "kic7269493-single-transit")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def period_bin(p):
    if p < 2.0:
        return "<2"
    elif p < 10.0:
        return "2-10"
    elif p <= 50.0:
        return "10-50"
    else:
        return ">50"


def count_bins(series_p):
    out = {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0}
    for p in series_p:
        out[period_bin(float(p))] += 1
    return out


def load_known_issues():
    lists_spec = {
        "NSSEclipsingSpectroSBxExcludedSrcs": (
            os.path.join(KI_DIR, "gaia-dr4-known-issue-NSSEclipsingSpectroSBxExcludedSrcs", "esbxtoReject.csv"),
            "csv_header",
        ),
        "SourceEnvSpuriousSources": (
            os.path.join(KI_DIR, "gaia-dr4-known-issue-SourceEnvSpuriousSources", "gaia-dr4-known-issue-SourceEnvironment_SpuriousSources.txt"),
            "plain_lines",
        ),
        "NSSSpuriousSrcRVStwobodyorbit": (
            os.path.join(KI_DIR, "gaia-dr4-known-issue-NSSSpuriousSrcRVStwobodyorbit", "gaia-dr4-known-issue-NSSSpuriousSrcRVStwobodyorbit.csv"),
            "csv_header",
        ),
    }
    combined = set()
    summary = {}
    for name, (path, fmt) in lists_spec.items():
        ids = set()
        raw_rows = 0
        with open(path, encoding="utf-8", errors="ignore") as f:
            for i, line in enumerate(f):
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                if fmt == "csv_header" and s.lower().startswith("source_id"):
                    continue
                first_tok = s.split(",")[0].strip().split()[0]
                if first_tok.isdigit():
                    raw_rows += 1
                    ids.add(int(first_tok))
        combined |= ids
        summary[name] = {
            "path": path,
            "raw_rows": raw_rows,
            "unique_source_ids": len(ids),
            "sha256": sha256_file(path),
        }
    return combined, summary


def load_villanova():
    vil_path = os.path.join(DL_DIR, "villanova_kepler_eb.csv")
    comments = []
    header_line = None
    with open(vil_path, encoding="utf-8", errors="ignore") as f:
        for line in f:
            if line.startswith("#KIC"):
                header_line = line.lstrip("#").strip().rstrip(",")
                break
            elif line.startswith("#"):
                comments.append(line.strip())
    col_names = [c.strip() for c in header_line.split(",")]
    df = pd.read_csv(vil_path, comment="#", header=None)
    df = df.iloc[:, :len(col_names)]
    df.columns = col_names
    df["KIC"] = df["KIC"].astype(np.int64)
    for c in ["period", "period_err", "bjd0", "bjd0_err", "morph"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df, comments, col_names


def load_nss_checkpoints():
    files = sorted(glob.glob(os.path.join(CKPT_DIR, "chunk_*.pkl")))
    if not files:
        raise RuntimeError("No NSS chunk checkpoints found.")
    dfs = []
    for p in files:
        with open(p, "rb") as f:
            dfs.append(pickle.load(f))
    nss = pd.concat(dfs, ignore_index=True)
    nss["source_id"] = nss["source_id"].astype(np.int64)
    return nss, len(files)


def reconstruct_corr_audit(row, bit_index_params):
    """
    Reconstruct full correlation matrix using live GDR4 bit_index_params.json
    (upper triangle, column-major order, matching section4_count.py).
    Also check PD on BOTH the full matrix and the 4x4 (period, t_periastron, eccentricity, arg_periastron) submatrix.
    """
    stype = str(row["solution_type"])
    pnames = bit_index_params.get(stype)
    if pnames is None:
        return {
            "status_full": f"unknown_solution_type_{stype}",
            "status_sub4": f"unknown_solution_type_{stype}",
            "full_min_eig": None,
            "sub4_min_eig": None,
            "M": None,
            "corr_len": len(row["correlations"]) if row["correlations"] is not None else 0,
            "bit_index": int(row["bit_index"]) if pd.notna(row["bit_index"]) else None,
            "missing_targets_in_pnames": None,
        }

    M = len(pnames)
    expected_len = M * (M - 1) // 2
    cv = row["correlations"]
    bit_index = int(row["bit_index"]) if pd.notna(row["bit_index"]) else -1
    if cv is None or len(cv) == 0:
        return {"status_full": "missing_correlations", "status_sub4": "missing_correlations", "full_min_eig": None, "sub4_min_eig": None, "M": M, "corr_len": 0, "bit_index": bit_index}
    if len(cv) != expected_len:
        return {"status_full": f"corr_len_mismatch_{len(cv)}_vs_{expected_len}", "status_sub4": f"corr_len_mismatch_{len(cv)}_vs_{expected_len}", "full_min_eig": None, "sub4_min_eig": None, "M": M, "corr_len": len(cv), "bit_index": bit_index}
    if not np.all(np.isfinite(cv)):
        return {"status_full": "non_finite_correlations", "status_sub4": "non_finite_correlations", "full_min_eig": None, "sub4_min_eig": None, "M": M, "corr_len": len(cv), "bit_index": bit_index}
    if bit_index < 0:
        return {"status_full": "invalid_bit_index", "status_sub4": "invalid_bit_index", "full_min_eig": None, "sub4_min_eig": None, "M": M, "corr_len": len(cv), "bit_index": bit_index}

    # Build full M x M correlation matrix (column-major upper triangle)
    full_corr = np.eye(M, dtype=np.float64)
    idx = 0
    for j in range(1, M):
        for i in range(j):
            val = float(cv[idx])
            full_corr[i, j] = val
            full_corr[j, i] = val
            idx += 1

    ev_full = np.linalg.eigvalsh(full_corr)
    min_ev_full = float(np.min(ev_full))
    status_full = "ok" if min_ev_full > 0 else "non_positive_definite_full"

    # Extract 4x4 submatrix for (period, t_periastron, eccentricity, arg_periastron)
    targets = ["period", "t_periastron", "eccentricity", "arg_periastron"]
    missing = [t for t in targets if t not in pnames]
    if missing:
        return {
            "status_full": status_full,
            "status_sub4": f"missing_target_params_{','.join(missing)}",
            "full_min_eig": min_ev_full,
            "sub4_min_eig": None,
            "M": M,
            "corr_len": len(cv),
            "bit_index": bit_index,
            "missing_targets_in_pnames": missing,
        }

    # Verify target params are active via bit_index (bit M-1-k corresponds to pnames[k])
    sub_idx = [pnames.index(t) for t in targets]
    fitted_flags = {t: bool((bit_index >> (M - 1 - pnames.index(t))) & 1) for t in targets}
    if not all(fitted_flags.values()):
        unfitted = [t for t, ok in fitted_flags.items() if not ok]
        return {
            "status_full": status_full,
            "status_sub4": f"target_not_fitted_{','.join(unfitted)}",
            "full_min_eig": min_ev_full,
            "sub4_min_eig": None,
            "M": M,
            "corr_len": len(cv),
            "bit_index": bit_index,
            "fitted_flags": fitted_flags,
        }

    sub4 = full_corr[np.ix_(sub_idx, sub_idx)].copy()
    ev_sub4 = np.linalg.eigvalsh(sub4)
    min_ev_sub4 = float(np.min(ev_sub4))
    status_sub4 = "ok" if min_ev_sub4 > 0 else "non_positive_definite_sub4"

    return {
        "status_full": status_full,
        "status_sub4": status_sub4,
        "full_min_eig": min_ev_full,
        "sub4_min_eig": min_ev_sub4,
        "M": M,
        "corr_len": len(cv),
        "bit_index": bit_index,
        "fitted_flags": fitted_flags,
        "missing_targets_in_pnames": [],
    }


def evaluate_pool(pool_df, nss_df, bit_index_params, label):
    """Evaluate Track A and Track B counts and full diagnostics for a Villanova+xmatch pool."""
    # Join on source_id (all NSS rows for all Villanova rows in pool)
    merged = pool_df[["KIC", "source_id", "period", "period_err", "bjd0", "bjd0_err", "morph"]].rename(
        columns={"period": "P_V", "period_err": "P_V_err"}
    ).merge(nss_df, on="source_id", how="inner")

    # Track unique solution rows by (source_id, solution_type, period, t_periastron, bit_index)
    # Wait: if a KIC has duplicate Villanova rows, keep them noted clearly
    nss_in_pool = nss_df[nss_df["source_id"].isin(set(pool_df["source_id"]))].copy()
    # Map representative Villanova period per source_id (for binning)
    vil_p_map = pool_df.groupby("source_id")["P_V" if "P_V" in pool_df.columns else "period"].first().to_dict()
    nss_in_pool["P_V"] = nss_in_pool["source_id"].map(vil_p_map)

    # Track A finite check
    ta_finite_mask = (
        np.isfinite(nss_in_pool["period"]) & np.isfinite(nss_in_pool["period_error"]) &
        np.isfinite(nss_in_pool["t_periastron"]) & np.isfinite(nss_in_pool["t_periastron_error"]) &
        np.isfinite(nss_in_pool["eccentricity"]) & np.isfinite(nss_in_pool["eccentricity_error"]) &
        np.isfinite(nss_in_pool["arg_periastron"]) & np.isfinite(nss_in_pool["arg_periastron_error"])
    )
    ta_fin = nss_in_pool[ta_finite_mask].copy()

    # Audit every finite Track A row
    audits = []
    ta_kept_full = []
    ta_lost_full = []
    ta_kept_sub4 = []
    for _, r in ta_fin.iterrows():
        a = reconstruct_corr_audit(r, bit_index_params)
        rec = {
            "source_id": int(r["source_id"]),
            "solution_type": str(r["solution_type"]),
            "P_V": float(r["P_V"]),
            "P_G": float(r["period"]),
            **a,
        }
        audits.append(rec)
        if a["status_full"] == "ok" and a["status_sub4"] == "ok":
            ta_kept_full.append(rec)
        else:
            ta_lost_full.append(rec)
        if a["status_sub4"] == "ok":
            ta_kept_sub4.append(rec)

    # Also build summary of excluded reasons (non-ok on full or sub4)
    excl_reasons = {}
    for rec in ta_lost_full:
        key = f"full={rec['status_full']}|sub4={rec['status_sub4']}"
        excl_reasons[key] = excl_reasons.get(key, 0) + 1

    # Track B: EclipsingBinary with finite eclipse_time_primary and/or eclipse_time_secondary
    eb = nss_in_pool[nss_in_pool["solution_type"] == "EclipsingBinary"].copy()
    et1 = np.isfinite(eb["eclipse_time_primary"])
    et2 = np.isfinite(eb["eclipse_time_secondary"])
    tb_kept = eb[et1 | et2].copy()

    # EclipsingSpectroSB1/SB2 diagnostic
    esbx = nss_in_pool[nss_in_pool["solution_type"].isin(["EclipsingSpectroSB1", "EclipsingSpectroSB2"])].copy()
    esbx_diag = []
    for st, g in esbx.groupby("solution_type"):
        esbx_diag.append({
            "solution_type": st,
            "n_rows": int(len(g)),
            "unique_source_ids": int(g["source_id"].nunique()),
            "finite_period": int(np.isfinite(g["period"]).sum()),
            "finite_period_err": int(np.isfinite(g["period_error"]).sum()),
            "finite_t_periastron": int(np.isfinite(g["t_periastron"]).sum()),
            "finite_t_periastron_err": int(np.isfinite(g["t_periastron_error"]).sum()),
            "finite_eccentricity": int(np.isfinite(g["eccentricity"]).sum()),
            "finite_eccentricity_err": int(np.isfinite(g["eccentricity_error"]).sum()),
            "finite_arg_periastron": int(np.isfinite(g["arg_periastron"]).sum()),
            "finite_arg_periastron_err": int(np.isfinite(g["arg_periastron_error"]).sum()),
            "finite_eclipse_time_primary": int(np.isfinite(g["eclipse_time_primary"]).sum()),
            "finite_eclipse_time_secondary": int(np.isfinite(g["eclipse_time_secondary"]).sum()),
            "in_bit_index_params": st in bit_index_params,
            "bit_index_values": sorted(int(x) for x in g["bit_index"].dropna().unique().tolist()),
            "corr_lengths": sorted(set(len(x) if x is not None else 0 for x in g["correlations"])),
        })

    # OrbitalAlternative explicit tracking
    oa = nss_in_pool[nss_in_pool["solution_type"] == "OrbitalAlternative"].copy()
    oa_rows = []
    for _, r in oa.iterrows():
        a = reconstruct_corr_audit(r, bit_index_params)
        oa_rows.append({
            "source_id": int(r["source_id"]),
            "bit_index": int(r["bit_index"]),
            "finite_P_Tp_e_w_and_errs": bool(ta_finite_mask.loc[r.name]),
            "corr_len": a["corr_len"],
            "status_full": a["status_full"],
            "status_sub4": a["status_sub4"],
            "full_min_eig": a["full_min_eig"],
            "sub4_min_eig": a["sub4_min_eig"],
        })

    ta_kept_df = pd.DataFrame(ta_kept_full) if ta_kept_full else pd.DataFrame(columns=["source_id", "solution_type", "P_V"])
    ta_kept_sub4_df = pd.DataFrame(ta_kept_sub4) if ta_kept_sub4 else pd.DataFrame(columns=["source_id", "solution_type", "P_V"])

    return {
        "summary": {
            "label": label,
            "villanova_rows": int(len(pool_df)),
            "villanova_unique_kic": int(pool_df["KIC"].nunique()),
            "nss_solution_rows": int(len(nss_in_pool)),
            "nss_unique_source_ids": int(nss_in_pool["source_id"].nunique()),
            "nss_solution_types": {str(k): int(v) for k, v in nss_in_pool["solution_type"].value_counts().items()},
            "track_A": {
                "finite_P_Tp_e_omega_and_errors_rows": int(len(ta_fin)),
                "finite_by_solution_type": {str(k): int(v) for k, v in ta_fin["solution_type"].value_counts().items()},
                "excluded_corr_reasons": excl_reasons,
                "N_solutions": int(len(ta_kept_df)),
                "N_unique_sources": int(ta_kept_df["source_id"].nunique()) if len(ta_kept_df) else 0,
                "N_solutions_if_sub4_pd_only": int(len(ta_kept_sub4_df)),
                "N_unique_sources_if_sub4_pd_only": int(ta_kept_sub4_df["source_id"].nunique()) if len(ta_kept_sub4_df) else 0,
                "solution_types": {str(k): int(v) for k, v in ta_kept_df["solution_type"].value_counts().items()} if len(ta_kept_df) else {},
                "period_bins_villanova_solutions": count_bins(ta_kept_df["P_V"]) if len(ta_kept_df) else {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0},
                "period_bins_villanova_unique_sources": count_bins(ta_kept_df.groupby("source_id")["P_V"].first()) if len(ta_kept_df) else {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0},
            },
            "track_B": {
                "eclipsing_binary_rows": int(len(eb)),
                "excluded_no_finite_eclipse_time": int(len(eb) - len(tb_kept)),
                "N_solutions": int(len(tb_kept)),
                "N_unique_sources": int(tb_kept["source_id"].nunique()),
                "has_primary_and_secondary": int((et1 & et2).sum()),
                "period_bins_villanova_solutions": count_bins(tb_kept["P_V"]),
                "period_bins_villanova_unique_sources": count_bins(tb_kept.groupby("source_id")["P_V"].first()),
            },
        },
        "audit": {
            "track_A_lost_rows": ta_lost_full,
            "track_A_kept_full_rows": ta_kept_full,
            "esbx_diag": esbx_diag,
            "orbital_alternative_rows": oa_rows,
        },
    }


def main():
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    gov_docs = {
        "PRE_REGISTRATION_dr4_timing_cal.txt": os.path.join(REPO_CAL, "PRE_REGISTRATION_dr4_timing_cal.txt"),
        "selftest_result_and_clarification.txt": os.path.join(REPO_CAL, "selftest_result_and_clarification.txt"),
        "CLARIFICATIONS_1_before_stage2.txt": os.path.join(REPO_CAL, "CLARIFICATIONS_1_before_stage2.txt"),
    }

    # 1. Known issues scrub lists
    scrub_ids, scrub_summary = load_known_issues()

    # 2. Villanova catalog
    vil, vil_comments, vil_cols = load_villanova()

    # 3. Conroy 2014 ETV flags
    with open(os.path.join(DL_DIR, "conroy2014_etv_flags.json")) as f:
        conroy = json.load(f)
    etv_flag_set = set(int(x) for x in conroy["all_flagged_union"])
    etv_third_body_and_rapp = set(int(x) for x in conroy["tableresults_third_body"]) | set(int(x) for x in conroy["tablerapp_rappaport_xmatch"])

    # 4. Crossmatch kepler_dr4_1to1.fits (memmap=True)
    xmatch_path = os.path.join(DL_DIR, "kepler_dr4_1to1.fits")
    with fits.open(xmatch_path, memmap=True) as hdul:
        xm_kic = np.asarray(hdul[1].data["kepid"], dtype=np.int64)
        xm_sid = np.asarray(hdul[1].data["source_id"], dtype=np.int64)
    xm = pd.DataFrame({"KIC": xm_kic, "source_id": xm_sid})

    # 5. Live GDR4 bit_index_params.json
    with open(os.path.join(BASE_DIR, "bit_index_params.json")) as f:
        bit_index_params = json.load(f)

    # 6. NSS checkpoints
    nss, n_chunks = load_nss_checkpoints()

    # Write run_manifest.json FIRST
    commit_cal = subprocess.check_output(["git", "-C", REPO_CAL, "rev-parse", "HEAD"], text=True).strip()
    commit_k72 = subprocess.check_output(["git", "-C", REPO_K72, "rev-parse", "HEAD"], text=True).strip()
    manifest = {
        "created_at_utc": now_utc,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "astropy": astropy.__version__,
            "astroquery": astroquery.__version__,
            "scipy": scipy.__version__,
        },
        "repos": {
            "gaia-dr4-timing-calibration": {"url": "https://github.com/saber-attafi/gaia-dr4-timing-calibration", "commit": commit_cal},
            "kic7269493-single-transit": {"url": "https://github.com/saber-attafi/kic7269493-single-transit", "commit": commit_k72},
        },
        "governing_docs_sha256": {k: sha256_file(v) for k, v in gov_docs.items()},
        "scripts_sha256": {
            "parse_bit_index.py": sha256_file(os.path.join(BASE_DIR, "parse_bit_index.py")),
            "fetch_nss_data.py": sha256_file(os.path.join(BASE_DIR, "fetch_nss_data.py")),
            "stage1_counts.py": sha256_file(os.path.abspath(__file__)),
        },
        "seed": 20261230,
        "catalogs": {
            "gaia_kepler_dr4_1to1": {
                "url": "https://users.flatironinstitute.org/~mbedell/gaia-kepler/kepler_dr4_1to1.fits",
                "sha256": sha256_file(xmatch_path),
                "rows": int(len(xm)),
            },
            "villanova_kepler_eb": {
                "url": "https://keplerebs.villanova.edu/ (POST format=file_csv)",
                "header_comments": vil_comments,
                "columns": vil_cols,
                "bjd0_scale_note": "BJD_TDB - 2400000 (verified from values ~54953-55000 corresponding to Kepler Q0/Q1)",
                "sha256": sha256_file(os.path.join(DL_DIR, "villanova_kepler_eb.csv")),
            },
            "known_issues": scrub_summary,
            "conroy2014_etv": {
                "url": conroy["source"],
                "note": "VizieR J/AJ/147/45 returned 404/timeout; extracted directly from arXiv:1306.0512v2 ms.tex (Tables tableresults=177, tablerapp=21, tableMT=31; union=229 unique KICs).",
                "tableresults_count": len(conroy["tableresults_third_body"]),
                "tablerapp_count": len(conroy["tablerapp_rappaport_xmatch"]),
                "tableMT_count": len(conroy["tableMT_parabolic"]),
                "all_flagged_union_count": len(etv_flag_set),
            },
            "gaiadr4_nss_two_body_orbit": {
                "schema_csv": os.path.join(BASE_DIR, "live_schema_full.csv"),
                "bit_index_doc_url": "https://gea.esac.esa.int/archive/documentation/GDR4/Gaia_archive/chap_datamodel/sec_dm_non--single_stars/ssec_dm_nss_two_body_orbit.html",
                "ref_epoch_tcb_jd": 2457936.875,
                "n_chunks": n_chunks,
                "rows_fetched": int(len(nss)),
                "unique_source_ids": int(nss["source_id"].nunique()),
            },
        },
        "forbidden_check": {
            "DeltaT_computed": False,
            "z_computed": False,
            "fractional_residual_computed": False,
            "photometry_or_tpf_used": False,
        },
    }
    with open(os.path.join(BASE_DIR, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    # Section 2 cuts IN ORDER
    # Cut 1: Crossmatch Villanova in 1-to-1
    c1 = vil.merge(xm, on="KIC", how="inner")
    excl_c1 = int(len(vil) - len(c1))

    # Cut 2: Known-issues scrub
    c2 = c1[~c1["source_id"].isin(scrub_ids)].copy()
    excl_c2 = int(len(c1) - len(c2))

    # Cut 3: Villanova finite and > 0 for period, period_err, bjd0, bjd0_err
    ok_p = np.isfinite(c2["period"]) & (c2["period"] > 0)
    ok_pe = np.isfinite(c2["period_err"]) & (c2["period_err"] > 0)
    ok_b = np.isfinite(c2["bjd0"]) & (c2["bjd0"] > 0)
    ok_be = np.isfinite(c2["bjd0_err"]) & (c2["bjd0_err"] > 0)
    c3 = c2[ok_p & ok_pe & ok_b & ok_be].copy()
    excl_c3 = int(len(c2) - len(c3))

    # Cut 4: Morphology > 0.7 stratum
    morph_gt = c3["morph"] > 0.7
    stratum_morph = c3[morph_gt].copy()
    c4 = c3[~morph_gt].copy()

    # Cut 5: Conroy et al. 2014 ETV stratum (all 3 tables union = 229 flagged KICs)
    etv_mask_c4 = c4["KIC"].isin(etv_flag_set)
    stratum_etv = c4[etv_mask_c4].copy()
    primary_pool = c4[~etv_mask_c4].copy()
    overlap_etv_morph = int(stratum_morph["KIC"].isin(etv_flag_set).sum())

    # Evaluate primary and strata
    res_primary = evaluate_pool(primary_pool, nss, bit_index_params, "primary")
    res_morph = evaluate_pool(stratum_morph, nss, bit_index_params, "stratum_morph_gt_0.7")
    res_etv = evaluate_pool(stratum_etv, nss, bit_index_params, "stratum_conroy2014_etv")

    # Save primary pool table (for Stage 2a, NO DeltaT/z)
    primary_pool.to_csv(os.path.join(BASE_DIR, "primary_pool_stage1.csv"), index=False)

    ta_n = res_primary["summary"]["track_A"]["N_unique_sources"]
    tb_n = res_primary["summary"]["track_B"]["N_unique_sources"]

    def gate_str(n):
        if n >= 100:
            return "PROCEED_VERDICT_ELIGIBLE"
        elif n >= 30:
            return "PROCEED_DESCRIPTIVE_ONLY"
        return "STOP_INCONCLUSIVE"

    stage1 = {
        "stage": "STAGE_1_COUNTS_ONLY",
        "generated_at_utc": now_utc,
        "pre_registration_sha256": manifest["governing_docs_sha256"]["PRE_REGISTRATION_dr4_timing_cal.txt"],
        "script_sha256": manifest["scripts_sha256"]["stage1_counts.py"],
        "nss_fetch_mode": f"loaded_{n_chunks}_checkpoints",
        "inputs": {
            "kepler_dr4_1to1_rows": int(len(xm)),
            "kepler_dr4_1to1_unique_kic": int(xm["KIC"].nunique()),
            "kepler_dr4_1to1_unique_source_id": int(xm["source_id"].nunique()),
            "villanova_rows": int(len(vil)),
            "villanova_unique_kic": int(vil["KIC"].nunique()),
            "villanova_duplicate_kic_rows": int(len(vil) - vil["KIC"].nunique()),
            "known_issues_total_unique_source_ids": int(len(scrub_ids)),
            "conroy2014_all_flagged_unique_kic": int(len(etv_flag_set)),
            "conroy2014_third_body_plus_rapp_unique_kic": int(len(etv_third_body_and_rapp)),
            "gaiadr4_nss_rows_fetched_for_xmatch": int(len(nss)),
            "gaiadr4_nss_unique_source_ids_fetched_for_xmatch": int(nss["source_id"].nunique()),
        },
        "section2_cuts_in_order": {
            "1_crossmatch_villanova_in_1to1": {
                "kept_rows": int(len(c1)),
                "kept_unique_kic": int(c1["KIC"].nunique()),
                "excluded_not_in_1to1_rows": excl_c1,
            },
            "2_known_issues_scrub": {
                "kept_rows": int(len(c2)),
                "kept_unique_kic": int(c2["KIC"].nunique()),
                "excluded_scrub_rows": excl_c2,
            },
            "3_villanova_finite_positive_period_bjd0_errors": {
                "kept_rows": int(len(c3)),
                "kept_unique_kic": int(c3["KIC"].nunique()),
                "excluded_rows": excl_c3,
                "exclusion_detail_nonexclusive": {
                    "period_bad": int((~ok_p).sum()),
                    "period_err_bad": int((~ok_pe).sum()),
                    "bjd0_bad": int((~ok_b).sum()),
                    "bjd0_err_bad": int((~ok_be).sum()),
                },
            },
            "4_morphology_gt_0.7_stratum": {
                "kept_primary_rows": int(len(c4)),
                "kept_primary_unique_kic": int(c4["KIC"].nunique()),
                "excluded_to_stratum_rows": int(len(stratum_morph)),
                "morph_missing_kept_in_primary_rows": int(c4["morph"].isna().sum()),
            },
            "5_conroy2014_etv_stratum": {
                "kept_primary_rows": int(len(primary_pool)),
                "kept_primary_unique_kic": int(primary_pool["KIC"].nunique()),
                "excluded_to_stratum_rows": int(len(stratum_etv)),
                "overlap_etv_also_in_morph_gt_0.7_rows": overlap_etv_morph,
                "duplicate_kic_rows_in_primary_pool": int(len(primary_pool) - primary_pool["KIC"].nunique()),
            },
        },
        "primary": res_primary["summary"],
        "strata": {
            "morph_gt_0.7": res_morph["summary"],
            "conroy2014_etv": res_etv["summary"],
        },
        "gates": {
            "track_A_N_unique_sources": int(ta_n),
            "track_A_gate": gate_str(ta_n),
            "track_B_N_unique_sources": int(tb_n),
            "track_B_gate": gate_str(tb_n),
        },
    }

    with open(os.path.join(BASE_DIR, "stage1_counts.json"), "w") as f:
        json.dump(stage1, f, indent=2)
    with open(os.path.join(BASE_DIR, "stage1_audit.json"), "w") as f:
        json.dump(res_primary["audit"], f, indent=2)

    print("=== STAGE 1 DONE ===")
    print(f"Primary pool: {len(primary_pool)} rows ({primary_pool['KIC'].nunique()} unique KIC)")
    print(f"Track A: {res_primary['summary']['track_A']['N_solutions']} sol ({ta_n} unique src) | finite={res_primary['summary']['track_A']['finite_P_Tp_e_omega_and_errors_rows']}")
    print(f"Track A if sub4 PD only: {res_primary['summary']['track_A']['N_solutions_if_sub4_pd_only']} sol ({res_primary['summary']['track_A']['N_unique_sources_if_sub4_pd_only']} unique src)")
    print(f"Track B: {res_primary['summary']['track_B']['N_solutions']} sol ({tb_n} unique src)")
    print(f"OrbitalAlternative in primary pool: {len(res_primary['audit']['orbital_alternative_rows'])}")
    print(f"EclipsingSpectroSBx in primary pool: {res_primary['audit']['esbx_diag']}")


if __name__ == "__main__":
    main()
