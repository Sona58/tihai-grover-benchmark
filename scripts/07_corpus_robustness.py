"""Does the conclusion depend on particular entries of the corpus?

Rebuilds the transition matrix with corpus/corpus.py after
   (a) removing each taal in turn (leave-one-taal-out),
   (b) removing the two taals whose theka length differs from the declared cycle length (Dhamar, Jhumra),
and for every variant re-derives the predicate (T <= 0 and no immediate repeat, ending on 'Dha'), the marked count K(d),
the success-optimal Grover iteration count, the gate-level Toffoli total (same model as script 04, K known, repeat until
success) and the cost of the strongest classical find-one method (reverse construction, mean over random orderings),
for d in {4, 8, 12}.  Output: results/07_corpus_robustness.csv

Usage:  python 07_corpus_robustness.py            (takes a few seconds; no randomness except the seeded orderings)
"""
import copy
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "corpus"))
from tb_common import count_valid, grover_r_opt, grover_P, ensure_results, write_csv, banner
from tb_classical import backtrack_reverse

import corpus  # corpus/corpus.py

spec = importlib.util.spec_from_file_location("g04", os.path.join(HERE, "04_grover_resource_model.py"))
g04 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(g04)

VOCAB = ["Dha", "Dhin", "Na", "Tin", "-"]
TERMINAL = VOCAB.index("Dha")
V_CX = 2  # CX per state-preparation block V (from script 04, M=5)


def predicate_for(taals):
    saved = corpus.canonical_theka_by_taal
    try:
        corpus.canonical_theka_by_taal = {k: v for k, v in saved.items() if k in taals}
        T, counts, total = corpus.build_transition_matrix(VOCAB)
    finally:
        corpus.canonical_theka_by_taal = saved
    A = (T <= 0)
    np.fill_diagonal(A, False)
    return A


def main():
    all_taals = list(corpus.canonical_theka_by_taal.keys())
    variants = {"all nine taals": all_taals}
    for t in all_taals:
        variants[f"without {t}"] = [x for x in all_taals if x != t]
    variants["without Dhamar and Jhumra"] = [x for x in all_taals if x not in ("Dhamar", "Jhumra")]
    base_A = predicate_for(all_taals)

    rows = []
    rng = np.random.default_rng(12345)
    banner("Corpus robustness of the predicate and of the Grover-vs-classical comparison")
    print(f"{'variant':<28}{'pairs':>6}{'minIn':>6}{'same as full?':>14} | " + " | ".join(
        f"d={d}: K, r*, Toff, BTR, 1/rho*" for d in (4, 8, 12)))
    for name, taals in variants.items():
        A = predicate_for(taals)
        M = A.shape[0]
        in_deg = A.sum(axis=0)
        row = {"variant": name, "allowed_pairs": int(A.sum()), "min_in_degree": int(in_deg.min()),
               "same_allowed_set_as_full_corpus": bool((A == base_A).all())}
        text = f"{name:<28}{int(A.sum()):>6}{int(in_deg.min()):>6}{str(row['same_allowed_set_as_full_corpus']):>14} | "
        parts = []
        for d in (4, 8, 12):
            K = count_valid(A, d, TERMINAL)
            if K == 0:
                row[f"K_d{d}"] = 0
                parts.append(f"d={d}: K=0")
                continue
            N = M ** d
            r, P = grover_r_opt(N, K)
            mc = g04.model_counts(d, A, V_CX)
            tof_total = mc["toffoli"] * r / P
            btr = float(np.mean([backtrack_reverse(A, d, TERMINAL, rng) for _ in range(300)]))
            row.update({f"K_d{d}": K, f"r_opt_d{d}": r, f"toffoli_total_d{d}": tof_total,
                        f"BTR_mean_d{d}": btr, f"breakeven_inv_rho_d{d}": tof_total / btr})
            parts.append(f"{K}, {r}, {tof_total:.0f}, {btr:.1f}, {tof_total / btr:.0f}")
        rows.append(row)
        print(text + " | ".join(parts))
    write_csv(ensure_results() / "07_corpus_robustness.csv", rows)
    print("\nwritten: results/07_corpus_robustness.csv")


if __name__ == "__main__":
    main()
