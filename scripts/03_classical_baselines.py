"""Classical baselines for the Tihai content predicate, with explicit operation counters.

Predicate (see config):  s_d = terminal  AND  A[s_i, s_{i+1}] for all i<d.
UNIT OF COST = one elementary transition check (one lookup A[a,b]) or one terminal-symbol test.

Tasks (reviewer 2 asked us to separate them)
  T1  find ONE valid phrase
  T2  COUNT valid phrases (K)
  T3  draw a UNIFORM sample of valid phrases

Algorithms
  RS    random sampling with full predicate evaluation (d checks per candidate), expected N/K candidates
  BT0   chronological DFS, random symbol order per depth, terminal tested at the leaf (closest to manuscript 1)
  BTO   replicates the call counting of the original grover_test.py (first-position candidates counted, leaf terminal test not)
  BT1   same but the last position is restricted to the terminal symbol (forward checking)
  BTR   reverse DFS: build the phrase backward from the terminal symbol (strongest find-one baseline here)
  DP    backward feasibility table (transfer-matrix / dynamic programming) then greedy forward construction.
        Backward pass costs (d-1)*M^2 lookups (matrix form) or (d-1)*|E| (adjacency-list form).
        Counting (T2) uses the same pass; uniform sampling (T3) adds <= (d-1)*M lookups per sample.

Outputs (results/):  03_baselines_main.csv, 03_baselines_instances.csv, 03_fig_cost_vs_d.png
Usage:  python 03_classical_baselines.py --config config/predicate_user.json --orderings 2000 --seed 12345
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import (cfg_tag, load_cfg, count_valid, walk_counts, grover_r_opt, ensure_results, write_csv,
                       bootstrap_ci, spectral_radius, banner, CONFIG)
from tb_classical import (backtrack_once, backtrack_reverse, dp_find_one, dp_count_cost, dp_uniform_sample,
                          random_sampling_early_exit_cost)


# ----------------------------------------------------------------------------- experiments
def one_instance(A, terminal, d, orderings, seed):
    M = A.shape[0]
    N = M ** d
    K = count_valid(A, d, terminal)
    if K == 0:
        return None
    rng = np.random.default_rng(seed + 1000 * d)
    out = {"d": d, "M": M, "N": N, "K": K, "marked_fraction": K / N}
    for var in ("BT0", "BT1", "BTO"):
        vals = np.array([backtrack_once(A, d, terminal, rng, var) for _ in range(orderings)], dtype=float)
        lo, hi = bootstrap_ci(vals, seed=seed)
        out[f"{var}_mean"] = vals.mean()
        out[f"{var}_ci95_lo"] = lo
        out[f"{var}_ci95_hi"] = hi
        out[f"{var}_median"] = float(np.median(vals))
        out[f"{var}_p05"] = float(np.quantile(vals, 0.05))
        out[f"{var}_p95"] = float(np.quantile(vals, 0.95))
        out[f"{var}_max"] = float(vals.max())
        out[f"{var}_std"] = float(vals.std(ddof=1))
    out["BTO_DET_calls(original_script_literal)"] = backtrack_once(A, d, terminal, rng, "BTO_DET")
    vals = np.array([backtrack_reverse(A, d, terminal, rng) for _ in range(orderings)], dtype=float)
    lo, hi = bootstrap_ci(vals, seed=seed)
    out.update({"BTR_mean": vals.mean(), "BTR_ci95_lo": lo, "BTR_ci95_hi": hi, "BTR_median": float(np.median(vals)),
                "BTR_p05": float(np.quantile(vals, 0.05)), "BTR_p95": float(np.quantile(vals, 0.95)),
                "BTR_max": float(vals.max()), "BTR_std": float(vals.std(ddof=1))})
    _, dp_m, dp_a = dp_find_one(A, d, terminal)
    out["DP_find_one_checks_matrix"] = dp_m
    out["DP_find_one_checks_adjlist"] = dp_a
    out["DP_count_checks"] = dp_count_cost(A, d)
    out["DP_extra_per_uniform_sample"] = (d - 1) * M
    out["RS_expected_candidates"] = N / K
    out["RS_expected_checks_full_eval"] = N / K * d
    ee = random_sampling_early_exit_cost(A, d, terminal, rng)
    out["RS_checks_per_candidate_early_exit"] = ee
    out["RS_expected_checks_early_exit"] = N / K * ee
    r_opt, P_opt = grover_r_opt(N, K)
    out["Grover_r_opt"] = r_opt
    out["Grover_P_at_r_opt"] = P_opt
    out["Grover_proxy_cost_r*d"] = r_opt * d   # the manuscript-1 proxy; real gate-level costs are in script 04
    return out


def make_figure(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = [r["d"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(d, [r["RS_expected_checks_full_eval"] for r in rows], "s-", label="random sampling (full eval.)")
    ax.plot(d, [r["BT0_mean"] for r in rows], "o-", label="backtracking BT0 (mean, 95% CI)")
    ax.fill_between(d, [r["BT0_ci95_lo"] for r in rows], [r["BT0_ci95_hi"] for r in rows], alpha=0.25)
    ax.plot(d, [r["BTR_mean"] for r in rows], "v-", label="reverse DFS BTR (mean)")
    ax.plot(d, [r["DP_find_one_checks_adjlist"] for r in rows], "^-", label="DP table + construct (adj. list)")
    ax.plot(d, [r["Grover_proxy_cost_r*d"] for r in rows], "d--", label="Grover proxy r_opt x d (NOT gate-level)")
    ax.set_yscale("log")
    ax.set_xlabel("phrase length d")
    ax.set_ylabel("cost proxy (elementary transition checks)")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def random_instances(n_per_setting, seed, d_list, orderings):
    """Instance-to-instance variation (reviewer 2): random allowed-transition graphs, no self loops."""
    rng = np.random.default_rng(seed)
    rows = []
    for M in (5, 8):
        for dens in (0.4, 0.6):
            made = 0
            tries = 0
            while made < n_per_setting and tries < 50 * n_per_setting:
                tries += 1
                A = rng.random((M, M)) < dens
                np.fill_diagonal(A, False)
                term = 0
                if all(count_valid(A, d, term) > 0 for d in d_list):
                    made += 1
                    lam = spectral_radius(A)
                    for d in d_list:
                        r = one_instance(A, term, d, orderings, seed + made)
                        r.update({"instance_id": f"M{M}_dens{dens}_#{made}", "density": dens,
                                  "allowed_pairs": int(A.sum()), "spectral_radius": lam})
                        rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG / "predicate_user.json"))
    ap.add_argument("--dmin", type=int, default=3)
    ap.add_argument("--dmax", type=int, default=12)
    ap.add_argument("--orderings", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--instances", type=int, default=10, help="random instances per (M,density) setting; 0 = skip")
    ap.add_argument("--inst_orderings", type=int, default=300)
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_cfg(args.config)
    tag = cfg_tag(args.config)
    A, term, M = cfg["_A"], cfg["_terminal"], cfg["_M"]
    banner(f"Classical baselines | config={cfg['name']} | M={M} | seed={args.seed} | orderings={args.orderings}")
    lam = spectral_radius(A)
    print(f"spectral radius of the allowed-transition matrix: {lam:.4f}  (K(d) grows like lambda^d; N/K ~ (M/lambda)^d)")

    rows = []
    for d in range(args.dmin, args.dmax + 1):
        r = one_instance(A, term, d, args.orderings, args.seed)
        if r is None:
            print(f"d={d}: no valid phrase, skipped")
            continue
        r["config"] = cfg["name"]
        rows.append(r)
        print(f"d={d:>2} N={r['N']:>9} K={r['K']:>8} | RS={r['RS_expected_checks_full_eval']:>10.1f} "
              f"BT0={r['BT0_mean']:>6.1f} [{r['BT0_ci95_lo']:.1f},{r['BT0_ci95_hi']:.1f}] max={r['BT0_max']:.0f} "
              f"BTO={r['BTO_mean']:>5.1f} BTOdet={r['BTO_DET_calls(original_script_literal)']:>3} BT1={r['BT1_mean']:>5.1f} BTR={r['BTR_mean']:>5.1f} | DP(adj)={r['DP_find_one_checks_adjlist']:>4} DP(mat)={r['DP_find_one_checks_matrix']:>4} "
              f"| Grover proxy r*d={r['Grover_proxy_cost_r*d']}")
    res = ensure_results()
    write_csv(res / f"03_baselines_main__{tag}.csv", rows)
    make_figure(rows, res / f"03_fig_cost_vs_d__{tag}.png",
                f"{cfg['name']}  (cost proxy; error band = bootstrap 95% CI over {args.orderings} orderings)")

    if args.instances > 0:
        banner("Instance-to-instance variation on random transition graphs")
        irows = random_instances(args.instances, args.seed, [4, 6, 8], args.inst_orderings)
        write_csv(res / f"03_baselines_instances__{tag}.csv", irows)
        import pandas as pd
        df = pd.DataFrame(irows)
        g = df.groupby(["M", "density", "d"]).agg(
            n=("instance_id", "nunique"),
            K_median=("K", "median"),
            BT0_mean_median=("BT0_mean", "median"), BT0_mean_max=("BT0_mean", "max"),
            BTR_mean_median=("BTR_mean", "median"), BTR_mean_max=("BTR_mean", "max"),
            DP_adj_median=("DP_find_one_checks_adjlist", "median"),
            Grover_proxy_median=("Grover_proxy_cost_r*d", "median"),
            Grover_proxy_min=("Grover_proxy_cost_r*d", "min"))
        g["frac_instances_where_proxyGrover<BT0"] = df.assign(w=df["Grover_proxy_cost_r*d"] < df["BT0_mean"]) \
            .groupby(["M", "density", "d"])["w"].mean()
        g["frac_instances_where_proxyGrover<BTR"] = df.assign(w=df["Grover_proxy_cost_r*d"] < df["BTR_mean"]) \
            .groupby(["M", "density", "d"])["w"].mean()
        g["frac_instances_where_proxyGrover<DP"] = df.assign(w=df["Grover_proxy_cost_r*d"] < df["DP_find_one_checks_adjlist"]) \
            .groupby(["M", "density", "d"])["w"].mean()
        print(g.round(2).to_string())
        g.round(4).to_csv(res / f"03_baselines_instances_summary__{tag}.csv")

    print(f"\nDone in {time.time()-t0:.1f}s. Files in {res}")


if __name__ == "__main__":
    main()
