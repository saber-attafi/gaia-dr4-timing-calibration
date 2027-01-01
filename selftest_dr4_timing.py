#!/usr/bin/env python3
"""
selftest_dr4_timing.py -- Section 5 closure self-test of PRE_REGISTRATION_dr4_timing_cal.txt (v2).
ZERO real data, ZERO network. Run:  python selftest_dr4_timing.py
Needs: numpy, astropy.  (--allow-fallback is for debugging only and makes the run UNOFFICIAL.)

What it tests: that the Monte Carlo propagation + conjunction-time code + z formula are statistically
self-consistent (z ~ N(0,1) for synthetic systems whose reported covariance is correct), and that the
TCB->BKJD conversion matches the analytic TCB-TDB relation. It does NOT test that the physical choice of
conjunction (true anomaly pi/2 - omega) is correct; that is checked by the real-data convention test.

Compared epoch (clarification, stated before any real run): T_Gaia is the Gaia conjunction of the cycle
nearest the Villanova bjd0; hence n = 0 in the pre-registered cycle-count rule and sigma_V = sigma(bjd0).
"""
import argparse, math, sys
import numpy as np

N_MC = 5000
N_SYS = 20000
SEED = 20261230
BKJD_OFFSET = 2454833.0
REF_JD_TCB = 2457936.875          # J2017.5 (TCB); the real run must read this from the live schema
LB, T0_JD, TDB0_S = 1.550519768e-8, 2443144.5003725, -6.55e-5

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=N_SYS)
ap.add_argument("--allow-fallback", action="store_true")
args = ap.parse_args()

OFFICIAL = True
try:
    from astropy.time import Time
    def tcb_rel_to_bkjd(dt_days):
        jd = REF_JD_TCB + np.asarray(dt_days, dtype=np.float64)
        return Time(jd, format="jd", scale="tcb").tdb.jd - BKJD_OFFSET
except ImportError:
    if not args.allow_fallback:
        sys.exit("astropy missing: install it (pip install astropy) for an OFFICIAL run.")
    OFFICIAL = False
    def tcb_rel_to_bkjd(dt_days):
        jd = REF_JD_TCB + np.asarray(dt_days, dtype=np.float64)
        tcb_minus_tdb_d = (LB * (jd - T0_JD) * 86400.0 + TDB0_S) / 86400.0
        return jd - tcb_minus_tdb_d - BKJD_OFFSET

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

# ---- 1. conversion check against the analytic TCB-TDB relation (tolerance 5 ms) ----
chk = []
for dt in (-3000.0, -1500.0, 0.0):
    jd = REF_JD_TCB + dt
    analytic = (LB * (jd - T0_JD) * 86400.0 + TDB0_S)          # TCB - TDB in seconds
    got_s = (jd - (float(tcb_rel_to_bkjd(dt)) + BKJD_OFFSET)) * 86400.0
    chk.append(abs(got_s - analytic))
conv_ok = max(chk) < 0.005
print("TCB->TDB check: max |difference| = %.2e s  (%s)" % (max(chk), "OK" if conv_ok else "FAIL"))

# ---- 2. synthetic systems ----
rng = np.random.default_rng(SEED)
def logu(lo, hi): return math.exp(rng.uniform(math.log(lo), math.log(hi)))
bins = [(2, 10), (10, 50), (50, 400)]
zs, Ps, kept, tot = [], [], 0, 0
for i in range(args.n):
    tot += 1
    P = logu(2.0, 400.0); e = rng.uniform(0.05, 0.7); w = rng.uniform(0, 360.0); tp = rng.uniform(-P / 2, P / 2)
    s = np.array([logu(1e-5, 3e-4) * P, logu(2e-3, 3e-2) * P, logu(3e-3, 3e-2), logu(0.5, 8.0)])  # P, tp, e, w
    A = rng.standard_normal((4, 4)); C = A @ A.T; d = np.sqrt(np.diag(C)); C = C / np.outer(d, d)
    C = 0.5 * np.eye(4) + 0.5 * C
    cov = np.outer(s, s) * C
    truth = np.array([P, tp, e, w])
    est = truth + rng.multivariate_normal(np.zeros(4), cov)
    est[2] = np.clip(est[2], 0.0, 0.9999)
    # Villanova-like reference at a random Kepler-epoch cycle of the TRUE orbit
    tc0_true = float(conj_time_rel(P, tp, e, w))
    k_true = int(round(rng.uniform(-3000, -1300) / P))
    sig0 = logu(1e-4, 3e-3)
    bjd0 = float(tcb_rel_to_bkjd(tc0_true + k_true * P)) + rng.normal(0, sig0)
    # analysis (same path as the real run): nominal Gaia conjunction of the cycle nearest bjd0
    tc0_est = float(conj_time_rel(est[0], est[1], est[2], est[3]))
    k = int(round(((bjd0 + BKJD_OFFSET - REF_JD_TCB) - tc0_est) / est[0]))  # bjd0 is TDB-BKJD: approx cycle only
    draws = rng.multivariate_normal(est, cov, size=N_MC)
    pd_, tpd, ed, wd = draws[:, 0], draws[:, 1], np.clip(draws[:, 2], 0.0, 0.9999), draws[:, 3]
    tmc = conj_time_rel(pd_, tpd, ed, wd) + k * pd_
    tmc_bkjd = tcb_rel_to_bkjd(tmc)
    tnom_bkjd = float(tcb_rel_to_bkjd(tc0_est + k * est[0]))
    sig_g = float(np.std(tmc_bkjd, ddof=1))
    sig_tot = math.sqrt(sig_g ** 2 + sig0 ** 2)
    if sig_tot > P / 6.0:
        continue
    kept += 1
    dT = tnom_bkjd - bjd0
    dT = (dT + P / 2) % P - P / 2
    zs.append(dT / sig_tot); Ps.append(P)

zs, Ps = np.array(zs), np.array(Ps)
def sz(z): return 1.4826 * np.median(np.abs(z - np.median(z)))
print("systems simulated: %d, kept after sigma_tot <= P/6: %d (%.1f%%)" % (tot, kept, 100.0 * kept / tot))
med, s_z = float(np.median(zs)), float(sz(zs))
print("ALL: median(z) = %+.4f, s_z = %.4f" % (med, s_z))
for lo, hi in bins:
    m = (Ps >= lo) & (Ps < hi)
    if m.sum() > 30:
        print("P in [%g,%g): N=%d median(z)=%+.4f s_z=%.4f" % (lo, hi, m.sum(), np.median(zs[m]), sz(zs[m])))
ok = conv_ok and (0.95 <= s_z <= 1.05) and (abs(med) <= 0.05) and kept >= 2000
print("OFFICIAL RUN: %s" % ("YES" if OFFICIAL else "NO (fallback conversion)"))
print("SELF-TEST RESULT: %s  (criteria: s_z in [0.95,1.05], |median|<=0.05, conversion OK, kept>=2000)" % ("PASS" if ok else "FAIL"))
