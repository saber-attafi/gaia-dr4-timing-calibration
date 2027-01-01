"""Simulation justifying the verdict rule of PRE_REGISTRATION_dr4_timing_cal.txt (v2).
Perfectly calibrated sample: z ~ N(0,1). Counts how often the v1 window rule fails and how often the
v2 bootstrap rules give each outcome. Also estimates power against a 1.5x underestimate of sigma."""
import numpy as np
rng = np.random.default_rng(7)
def mad_s(z): return 1.4826 * np.median(np.abs(z - np.median(z)))
for N in (30, 60, 100, 200, 400):
    T, ok_old, eq, over = 4000, 0, 0, 0
    for _ in range(T):
        z = rng.standard_normal(N)
        s, m = mad_s(z), np.median(z)
        ok_old += (0.8 <= s <= 1.25) and (abs(m) <= 0.2)
        bs = np.array([mad_s(rng.choice(z, N)) for _ in range(200)])
        lo, hi = np.percentile(bs, [2.5, 97.5])
        eq += (lo >= 0.8) and (hi <= 1.25)
        over += lo > 1.0
    print(N, "v1_pass=%.2f" % (ok_old / T), "v2_equivalence=%.2f" % (eq / T), "false_overoptimistic=%.3f" % (over / T))
for N in (30, 100, 200):
    T, det = 2000, 0
    for _ in range(T):
        z = 1.5 * rng.standard_normal(N)
        bs = np.array([mad_s(rng.choice(z, N)) for _ in range(200)])
        det += np.percentile(bs, 2.5) > 1.0
    print("power at true factor 1.5, N=%d: %.2f" % (N, det / T))
