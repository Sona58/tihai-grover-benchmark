"""Audit of the first manuscript's Tables 1, 2 and 4 against an exact recomputation.

What it checks
  1. K(d): marked count from the DP (exact) AND by brute-force enumeration -> they must agree.
  2. Whether K(d) matches the manuscript's 9*3^(d-3) (only meaningful for YOUR corpus matrix).
  3. Grover success probability  P(r) = sin^2((2r+1) asin sqrt(K/N))  at
        - the manuscript's iteration rule  r_m = round(pi/4 sqrt(N/K))
        - the success-maximising integer r_opt
     (reviewer 6 noticed that for d=4, r=3 beats r=4; with the manuscript's own proxy this is a tie).
  4. The manuscript's cost proxy (oracle calls x d) under both iteration counts vs the REPORTED
     backtracking means of the first manuscript.  (Those means are re-measured properly in script 03.)

Usage:  python 01_iteration_count_audit.py [--config config/predicate_user.json]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import (cfg_tag, load_cfg, count_valid, enumerate_valid, grover_P, grover_r_manuscript,
                       grover_r_opt, ensure_results, write_csv, banner, CONFIG)

# Values REPORTED in the first manuscript (Tables 1-4), kept only for the audit.
REPORTED_K = {3: 9, 4: 27, 5: 81, 6: 243, 7: 729, 8: 2187}
REPORTED_GROVER_CALLS = {4: 4, 5: 5, 6: 6, 7: 8, 8: 10}
REPORTED_GROVER_P = {4: 0.905, 5: 0.957, 6: 0.997, 7: 0.995, 8: 1.000}
REPORTED_BT_MEAN = {4: 12.0, 5: 12.3, 6: 16.6, 7: 16.3, 8: 17.8}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG / "predicate_user.json"))
    ap.add_argument("--dmin", type=int, default=3)
    ap.add_argument("--dmax", type=int, default=8)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    tag = cfg_tag(args.config)
    A, M, term = cfg["_A"], cfg["_M"], cfg["_terminal"]
    banner(f"Audit with config: {cfg['name']}  (M={M}, allowed pairs={int(A.sum())})")
    if "WARNING" in cfg:
        print("NOTE:", cfg["WARNING"])

    rows = []
    for d in range(args.dmin, args.dmax + 1):
        N = M ** d
        K_dp = count_valid(A, d, term)
        K_bf = enumerate_valid(A, d, term)
        if K_dp == 0:
            print(f"d={d}: K=0, skipped")
            continue
        r_m = grover_r_manuscript(N, K_dp)
        P_m = grover_P(r_m, N, K_dp)
        r_o, P_o = grover_r_opt(N, K_dp)
        row = {
            "d": d, "N": N, "K_dp": K_dp, "K_bruteforce": K_bf,
            "dp_equals_bruteforce": (K_bf is None) or (K_bf == K_dp),
            "K_reported_manuscript": REPORTED_K.get(d),
            "K_matches_manuscript": (REPORTED_K.get(d) == K_dp),
            "marked_fraction_pct": round(100 * K_dp / N, 3),
            "r_manuscript_rule": r_m, "P_at_r_manuscript": round(P_m, 4),
            "r_opt": r_o, "P_at_r_opt": round(P_o, 4),
            "proxy_cost_manuscript_rule(r*d)": r_m * d,
            "proxy_cost_r_opt(r*d)": r_o * d,
            "reported_backtracking_mean": REPORTED_BT_MEAN.get(d),
        }
        bt = REPORTED_BT_MEAN.get(d)
        if bt is not None:
            row["optimal_r_vs_reported_bt"] = ("GROVER WINS" if r_o * d < bt else
                                               "TIE" if abs(r_o * d - bt) < 1e-9 else "backtracking wins")
        rows.append(row)

    res = ensure_results()
    write_csv(res / f"01_audit__{tag}.csv", rows)

    print(f"{'d':>2} {'N':>7} {'K':>6} {'K_bf':>6} {'r_m':>3} {'P(r_m)':>7} {'r*':>3} {'P(r*)':>7} "
          f"{'r_m*d':>6} {'r*·d':>5} {'BTrep':>6}  verdict")
    for r in rows:
        print(f"{r['d']:>2} {r['N']:>7} {r['K_dp']:>6} {str(r['K_bruteforce']):>6} "
              f"{r['r_manuscript_rule']:>3} {r['P_at_r_manuscript']:>7} {r['r_opt']:>3} {r['P_at_r_opt']:>7} "
              f"{r['proxy_cost_manuscript_rule(r*d)']:>6} {r['proxy_cost_r_opt(r*d)']:>5} "
              f"{str(r['reported_backtracking_mean']):>6}  {r.get('optimal_r_vs_reported_bt', '')}")

    print("\nChecks:")
    print("  DP count == brute force for all d:", all(r["dp_equals_bruteforce"] for r in rows))
    print("  K(d) reproduces manuscript Table 1 :", all(r["K_matches_manuscript"] for r in rows if r["d"] in REPORTED_K))
    if not all(r["K_matches_manuscript"] for r in rows if r["d"] in REPORTED_K):
        print("  -> K differs from Table 1: your predicate config is not the one used in the first manuscript.")
        print("     Fill config/predicate_user_TEMPLATE.json from your original transition matrix and re-run.")
    print("\nwritten:", res / f"01_audit__{tag}.csv")


if __name__ == "__main__":
    main()
