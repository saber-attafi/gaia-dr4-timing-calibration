#!/usr/bin/env python3
"""
stage2a_counts.py -- Independent Stage 2a replication (STRICTLY OUTCOME-BLIND).
FORBIDDEN: computing, saving, printing, or logging DeltaT, any residual, or z.
The cycle index k is obtained by rounding; the fractional residual is discarded immediately.
No photometry, no TPF.
"""
import datetime
import glob
import hashlib
import json
import math
import os
import pickle
import numpy as np
import pandas as pd
from astropy.time import Time

BASE_DIR = "/home/antigravity/dr4_timing_cal"
CKPT_DIR = os.path.join(BASE_DIR, "checkpoints", "nss_chunks")
REPO_CAL = os.path.join(BASE_DIR, "gaia-dr4-timing-calibration")

N_MC = 5000
SEED = 20261230
REF_JD_TCB = 2457936.875      # J2017.5 TCB
BKJD_OFFSET = 2454833.0       # BKJD = BJD_TDB - 2454833.0
VILLANOVA_BJD0_OFFSET = 2400000.0


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tcb_rel_to_bkjd(dt_days):
    jd = REF_JD_TCB + np.asarray(dt_days, dtype=np.float64)
    return Time(jd, format="jd", scale="tcb").tdb.jd - BKJD_OFFSET


def true_anomaly_to_mean_anomaly(nu, e):
    s = np.sqrt(np.maximum(0.0, 1.0 - e * e)) * np.sin(nu)
    c = e + np.cos(nu)
    E = np.arctan2(s, c)
    return E - e * np.sin(E)


def conj_time_rel(period, t_peri, e, omega_deg, which=0):
    omega = np.deg2rad(omega_deg)
    nu = (0.5 * np.pi - omega) if which == 0 else (1.5 * np.pi - omega)
    M = true_anomaly_to_mean_anomaly(nu, e)
    M = (M + np.pi) % (2.0 * np.pi) - np.pi
    return t_peri + (M / (2.0 * np.pi)) * period


def period_bin(p):
    if p < 2.0:
        return "<2"
    elif p < 10.0:
        return "2-10"
    elif p <= 50.0:
        return "10-50"
    return ">50"


def count_bins(vals):
    out = {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0}
    for v in vals:
        out[period_bin(float(v))] += 1
    return out


def classify_ratio(p_gaia, p_v):
    if not (np.isfinite(p_gaia) and np.isfinite(p_v) and p_v > 0 and p_gaia > 0):
        return "other"
    r = p_gaia / p_v
    if abs(r - 1.0) <= 0.01:
        return "primary_ratio_1"
    if abs(r / 0.5 - 1.0) <= 0.01:
        return "alias_0.5"
    if abs(r / 2.0 - 1.0) <= 0.01:
        return "alias_2.0"
    return "other"


def extract_sub4_corr(row, bit_index_params):
    """Build full correlation matrix using live GDR4 bit_index_params.json, check full PD, extract 4x4 submatrix."""
    stype = str(row["solution_type"])
    pnames = bit_index_params.get(stype)
    if pnames is None:
        return None, f"unknown_solution_type_{stype}"
    M = len(pnames)
    cv = row["correlations"]
    if cv is None or len(cv) != M * (M - 1) // 2 or not np.all(np.isfinite(cv)):
        return None, "bad_correlations"
    full_corr = np.eye(M, dtype=np.float64)
    idx = 0
    for j in range(1, M):
        for i in range(j):
            v = float(cv[idx])
            full_corr[i, j] = v
            full_corr[j, i] = v
            idx += 1
    if np.min(np.linalg.eigvalsh(full_corr)) <= 0:
        return None, "non_positive_definite_full"
    targets = ["period", "t_periastron", "eccentricity", "arg_periastron"]
    if not all(t in pnames for t in targets):
        return None, "missing_target_params"
    sub_idx = [pnames.index(t) for t in targets]
    bit_index = int(row["bit_index"])
    if not all(bool((bit_index >> (M - 1 - k)) & 1) for k in sub_idx):
        return None, "target_param_not_fitted"
    sub4 = full_corr[np.ix_(sub_idx, sub_idx)].copy()
    if np.min(np.linalg.eigvalsh(sub4)) <= 0:
        return None, "non_positive_definite_sub4"
    return sub4, "ok"


def main():
    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    gov_docs = {
        "PRE_REGISTRATION_dr4_timing_cal.txt": os.path.join(REPO_CAL, "PRE_REGISTRATION_dr4_timing_cal.txt"),
        "selftest_result_and_clarification.txt": os.path.join(REPO_CAL, "selftest_result_and_clarification.txt"),
        "CLARIFICATIONS_1_before_stage2.txt": os.path.join(REPO_CAL, "CLARIFICATIONS_1_before_stage2.txt"),
    }
    gov_sha = {k: sha256_file(v) for k, v in gov_docs.items()}

    # Update run_manifest.json
    manifest_path = os.path.join(BASE_DIR, "run_manifest.json")
    with open(manifest_path) as f:
        manifest = json.load(f)
    manifest["stage2a_updated_at_utc"] = now_utc
    manifest["scripts_sha256"]["stage2a_counts.py"] = sha256_file(os.path.abspath(__file__))
    manifest["governing_docs_sha256"] = gov_sha
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    with open(os.path.join(BASE_DIR, "bit_index_params.json")) as f:
        bit_index_params = json.load(f)

    # Load primary pool from Stage 1 and NSS checkpoints
    pool = pd.read_csv(os.path.join(BASE_DIR, "primary_pool_stage1.csv"))
    pool["source_id"] = pool["source_id"].astype(np.int64)
    # Representative Villanova row per source_id (or keep all if needed - let's check both)
    vil_by_sid = pool.groupby("source_id").first().reset_index()

    files = sorted(glob.glob(os.path.join(CKPT_DIR, "chunk_*.pkl")))
    nss = pd.concat([pickle.load(open(p, "rb")) for p in files], ignore_index=True)
    nss["source_id"] = nss["source_id"].astype(np.int64)
    nss_p = nss[nss["source_id"].isin(set(pool["source_id"]))].copy()

    # Merge Villanova ephemeris (P_V, bjd0, bjd0_err) — one per source_id matching Stage 1 solution counting
    df = nss_p.merge(
        vil_by_sid[["source_id", "KIC", "period", "period_err", "bjd0", "bjd0_err", "morph"]].rename(
            columns={"period": "P_V", "period_err": "P_V_err"}
        ),
        on="source_id",
        how="inner",
    )

    # ---- TRACK A ----
    ta_mask = (
        np.isfinite(df["period"]) & np.isfinite(df["period_error"]) &
        np.isfinite(df["t_periastron"]) & np.isfinite(df["t_periastron_error"]) &
        np.isfinite(df["eccentricity"]) & np.isfinite(df["eccentricity_error"]) &
        np.isfinite(df["arg_periastron"]) & np.isfinite(df["arg_periastron_error"])
    )
    ta_fin = df[ta_mask].copy().reset_index(drop=True)

    rng = np.random.default_rng(SEED)
    ta_rows = []
    ta_corr_excl = {}
    nonpos_mc_details = []

    for idx, r in ta_fin.iterrows():
        sub4, status = extract_sub4_corr(r, bit_index_params)
        if status != "ok":
            ta_corr_excl[status] = ta_corr_excl.get(status, 0) + 1
            continue

        P_V = float(r["P_V"])
        bjd0_bkjd = float(r["bjd0"]) + VILLANOVA_BJD0_OFFSET - BKJD_OFFSET
        sigma_V = float(r["bjd0_err"])

        mean = np.array([
            float(r["period"]),
            float(r["t_periastron"]),
            float(r["eccentricity"]),
            float(r["arg_periastron"]),
        ], dtype=np.float64)
        errs = np.array([
            float(r["period_error"]),
            float(r["t_periastron_error"]),
            float(r["eccentricity_error"]),
            float(r["arg_periastron_error"]),
        ], dtype=np.float64)
        cov = np.outer(errs, errs) * sub4

        # Nominal conjunction & rounded cycle index k (DISCARD fractional residual immediately!)
        tc0_nom = float(conj_time_rel(mean[0], mean[1], mean[2], mean[3], which=0))
        k = int(round(((bjd0_bkjd + BKJD_OFFSET - REF_JD_TCB) - tc0_nom) / mean[0]))
        # NOTE: Do NOT compute, store, or print tnom - bjd0_bkjd or any residual!

        draws = rng.multivariate_normal(mean, cov, size=N_MC)
        pd_ = draws[:, 0]
        tpd = draws[:, 1]
        ed = np.clip(draws[:, 2], 0.0, 0.9999)
        wd = draws[:, 3]

        n_nonpos = int(np.sum(pd_ <= 0.0))
        tmc_rel = conj_time_rel(pd_, tpd, ed, wd, which=0) + k * pd_
        tmc_bkjd = tcb_rel_to_bkjd(tmc_rel)
        sigma_G_all = float(np.std(tmc_bkjd, ddof=1))
        sigma_tot_all = math.sqrt(sigma_G_all ** 2 + sigma_V ** 2)
        ratio_sig_all = sigma_tot_all / P_V

        if n_nonpos > 0:
            pos_mask = pd_ > 0.0
            if np.sum(pos_mask) >= 2:
                sigma_G_pos = float(np.std(tmc_bkjd[pos_mask], ddof=1))
                sigma_tot_pos = math.sqrt(sigma_G_pos ** 2 + sigma_V ** 2)
                ratio_sig_pos = sigma_tot_pos / P_V
            else:
                sigma_tot_pos = None
                ratio_sig_pos = None
            nonpos_mc_details.append({
                "source_id": int(r["source_id"]),
                "solution_type": str(r["solution_type"]),
                "P_V": P_V,
                "P_G": mean[0],
                "P_G_err": errs[0],
                "n_nonpos_draws": n_nonpos,
                "frac_nonpos_draws": n_nonpos / float(N_MC),
                "sigma_tot_over_Pv_all_draws": ratio_sig_all,
                "sigma_tot_over_Pv_pos_draws": ratio_sig_pos,
                "would_exclude_by_Pv_over_6_all_draws": bool(sigma_tot_all > P_V / 6.0),
            })

        rclass = classify_ratio(mean[0], P_V)
        ta_rows.append({
            "source_id": int(r["source_id"]),
            "solution_type": str(r["solution_type"]),
            "P_V": P_V,
            "P_G": mean[0],
            "sigma_G": sigma_G_all,
            "sigma_V": sigma_V,
            "sigma_tot": sigma_tot_all,
            "sigma_tot_over_Pv": ratio_sig_all,
            "cut_ratio": sigma_tot_all / (P_V / 6.0),
            "n_nonpos_draws": n_nonpos,
            "pass_sigma_cut": bool(sigma_tot_all <= P_V / 6.0),
            "ratio_class": rclass,
        })

    ta_df = pd.DataFrame(ta_rows)

    # Track A counts (exclude non_positive_mc_period from main kept? Wait: report BOTH!)
    ta_no_nonpos = ta_df[ta_df["n_nonpos_draws"] == 0].copy()
    ta_after_sig = ta_no_nonpos[ta_no_nonpos["pass_sigma_cut"]].copy()
    ta_after_sig_incl_nonpos = ta_df[ta_df["pass_sigma_cut"]].copy()

    # Check +-3% of sigma_tot = P_V/6 threshold (all valid Track A solutions after stage 1, excluding non_positive_mc_period)
    near_cut_3pct_excl = ta_no_nonpos[(ta_no_nonpos["cut_ratio"] >= 0.97) & (ta_no_nonpos["cut_ratio"] <= 1.03)]
    near_cut_3pct_all = ta_df[(ta_df["cut_ratio"] >= 0.97) & (ta_df["cut_ratio"] <= 1.03)]

    def bin_stats_for_sub(sub):
        return {
            "N_solutions": int(len(sub)),
            "N_unique_sources": int(sub["source_id"].nunique()) if len(sub) else 0,
            "period_bins_solutions": count_bins(sub["P_V"]) if len(sub) else {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0},
            "period_bins_unique_sources": count_bins(sub.groupby("source_id")["P_V"].first()) if len(sub) else {"<2": 0, "2-10": 0, "10-50": 0, ">50": 0},
        }

    # Excluded sigma_too_large per period bin (on ta_no_nonpos)
    excl_by_bin = {}
    for b in ["<2", "2-10", "10-50", ">50"]:
        sub_b = ta_no_nonpos[ta_no_nonpos["P_V"].apply(period_bin) == b]
        n_tot = int(len(sub_b))
        n_ex = int((~sub_b["pass_sigma_cut"]).sum())
        excl_by_bin[b] = {
            "excluded": n_ex,
            "total": n_tot,
            "fraction": round(n_ex / n_tot, 4) if n_tot else 0.0,
        }

    ta_primary = ta_after_sig[ta_after_sig["ratio_class"] == "primary_ratio_1"]
    ta_primary_incl_nonpos = ta_after_sig_incl_nonpos[ta_after_sig_incl_nonpos["ratio_class"] == "primary_ratio_1"]

    # ---- TRACK B ----
    tb_df = df[
        (df["solution_type"] == "EclipsingBinary") &
        (np.isfinite(df["eclipse_time_primary"]) | np.isfinite(df["eclipse_time_secondary"]))
    ].copy()
    tb_df["ratio_class"] = [classify_ratio(float(pg), float(pv)) for pg, pv in zip(tb_df["period"], tb_df["P_V"])]

    stage2a = {
        "stage": "STAGE_2A_OUTCOME_BLIND",
        "generated_at_utc": now_utc,
        "seed": SEED,
        "n_mc_draws": N_MC,
        "script_sha256": manifest["scripts_sha256"]["stage2a_counts.py"],
        "governing_docs_sha256": gov_sha,
        "forbidden_check": {
            "DeltaT_computed_or_stored": False,
            "z_computed_or_stored": False,
            "fractional_cycle_residual_discarded": True,
            "photometry_or_tpf_used": False,
        },
        "track_A": {
            "stage1_input": bin_stats_for_sub(ta_df),
            "stage1_excluded_corr_reasons": ta_corr_excl,
            "mc_non_positive_period_count": int(len(nonpos_mc_details)),
            "after_dropping_non_positive_mc_period": bin_stats_for_sub(ta_no_nonpos),
            "excluded_sigma_too_large": {
                "N_solutions": int((~ta_no_nonpos["pass_sigma_cut"]).sum()),
                "N_unique_sources": int(ta_no_nonpos[~ta_no_nonpos["pass_sigma_cut"]]["source_id"].nunique()),
                "by_period_bin": excl_by_bin,
            },
            "after_sigma_tot_le_Pv_over_6": bin_stats_for_sub(ta_after_sig),
            "after_sigma_tot_le_Pv_over_6_if_nonpos_kept": bin_stats_for_sub(ta_after_sig_incl_nonpos),
            "period_ratio_classes_before_sigma_cut_solutions": {
                k: int((ta_no_nonpos["ratio_class"] == k).sum())
                for k in ["primary_ratio_1", "alias_0.5", "alias_2.0", "other"]
            },
            "period_ratio_classes_after_sigma_cut": {
                k: bin_stats_for_sub(ta_after_sig[ta_after_sig["ratio_class"] == k])
                for k in ["primary_ratio_1", "alias_0.5", "alias_2.0", "other"]
            },
            "final_after_2a_primary_ratio_1": bin_stats_for_sub(ta_primary),
            "final_after_2a_primary_ratio_1_if_nonpos_kept": bin_stats_for_sub(ta_primary_incl_nonpos),
            "exploratory_final_by_solution_type": {
                st: {
                    "N_solutions": int(len(g)),
                    "N_unique_sources": int(g["source_id"].nunique()),
                }
                for st, g in ta_primary.groupby("solution_type")
            },
            "near_sigma_cut_within_3pct": {
                "excl_nonpos_mc_N_solutions": int(len(near_cut_3pct_excl)),
                "excl_nonpos_mc_N_unique_sources": int(near_cut_3pct_excl["source_id"].nunique()) if len(near_cut_3pct_excl) else 0,
                "excl_nonpos_mc_primary_ratio_1_solutions": int((near_cut_3pct_excl["ratio_class"] == "primary_ratio_1").sum()) if len(near_cut_3pct_excl) else 0,
                "incl_nonpos_mc_N_solutions": int(len(near_cut_3pct_all)),
            },
            "verdict_gate": "PROCEED_VERDICT_ELIGIBLE" if ta_primary["source_id"].nunique() >= 100 else ("PROCEED_DESCRIPTIVE_ONLY" if ta_primary["source_id"].nunique() >= 30 else "STOP_INCONCLUSIVE"),
        },
        "track_B": {
            "stage1_input": bin_stats_for_sub(tb_df),
            "sigma_cut_applied": False,
            "period_ratio_classes": {
                k: bin_stats_for_sub(tb_df[tb_df["ratio_class"] == k])
                for k in ["primary_ratio_1", "alias_0.5", "alias_2.0", "other"]
            },
            "final_after_2a_primary_ratio_1": bin_stats_for_sub(tb_df[tb_df["ratio_class"] == "primary_ratio_1"]),
            "verdict_gate": "PROCEED_VERDICT_ELIGIBLE" if tb_df[tb_df["ratio_class"] == "primary_ratio_1"]["source_id"].nunique() >= 100 else ("PROCEED_DESCRIPTIVE_ONLY" if tb_df[tb_df["ratio_class"] == "primary_ratio_1"]["source_id"].nunique() >= 30 else "STOP_INCONCLUSIVE"),
        },
    }

    with open(os.path.join(BASE_DIR, "stage2a_counts.json"), "w") as f:
        json.dump(stage2a, f, indent=2)
    with open(os.path.join(BASE_DIR, "stage2a_audit.json"), "w") as f:
        json.dump({
            "non_positive_mc_period_details": nonpos_mc_details,
            "near_sigma_cut_3pct_rows": near_cut_3pct_all.to_dict(orient="records"),
            "stage1_excluded_corr_reasons": ta_corr_excl,
        }, f, indent=2)

    print("=== STAGE 2A DONE ===")
    print(f"Track A input: {len(ta_df)} sol ({ta_df['source_id'].nunique()} src)")
    print(f"Track A non-positive MC period: {len(nonpos_mc_details)}")
    print(f"Track A final primary_ratio_1 (excl nonpos): {len(ta_primary)} sol ({ta_primary['source_id'].nunique()} src)")
    print(f"Track A final primary_ratio_1 (incl nonpos): {len(ta_primary_incl_nonpos)} sol ({ta_primary_incl_nonpos['source_id'].nunique()} src)")
    print(f"Track A within +-3% of sigma_tot=P_V/6: excl_nonpos={len(near_cut_3pct_excl)}, incl_nonpos={len(near_cut_3pct_all)}")
    print(f"Track B final primary_ratio_1: {len(tb_df[tb_df['ratio_class']=='primary_ratio_1'])} sol ({tb_df[tb_df['ratio_class']=='primary_ratio_1']['source_id'].nunique()} src)")


if __name__ == "__main__":
    main()
