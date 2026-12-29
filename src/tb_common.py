"""Shared utilities for the Tihai/Chakradhar benchmark package.

Design rule: every number that appears in the manuscript must be produced by a script in
this package, from a config file, with a recorded seed.  Nothing is hard-coded except the
*reported* values of the old manuscript, which are kept only to audit them (script 01).
"""
import json
import math
import csv
import itertools
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CONFIG = ROOT / "config"


def ensure_results():
    RESULTS.mkdir(parents=True, exist_ok=True)
    return RESULTS


def load_cfg(path):
    """Load a predicate configuration.

    Predicate for a phrase s_1..s_d over M symbols:
      (i)  s_d == terminal symbol (the resolving stroke, e.g. Dha)
      (ii) for every i<d, the pair (s_i, s_{i+1}) is in `allowed_pairs`
    `allowed_pairs` is either explicit, or derived from `theka_sequences` (cyclic bigrams).
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    symbols = cfg["symbols"]
    M = len(symbols)
    idx = {s: i for i, s in enumerate(symbols)}
    A = np.zeros((M, M), dtype=bool)
    if cfg.get("allowed_pairs"):
        for a, b in cfg["allowed_pairs"]:
            A[idx[a], idx[b]] = True
    elif cfg.get("theka_sequences"):
        for seq in cfg["theka_sequences"]:
            n = len(seq)
            rng_ = range(n) if cfg.get("cyclic", True) else range(n - 1)
            for i in rng_:
                A[idx[seq[i]], idx[seq[(i + 1) % n]]] = True
    else:
        raise ValueError(f"{path}: need non-empty 'allowed_pairs' or 'theka_sequences'")
    if cfg.get("drop_self", False):
        np.fill_diagonal(A, False)
    cfg["_A"] = A
    cfg["_M"] = M
    cfg["_idx"] = idx
    cfg["_terminal"] = idx[cfg["terminal"]]
    cfg["_path"] = str(path)
    return cfg


def cfg_tag(path):
    """Filesystem-safe tag from the config's 'name' (keeps outputs of different configs apart)."""
    import re
    with open(path, 'r', encoding='utf-8') as f:
        name = json.load(f)['name']
    return re.sub(r'[^A-Za-z0-9]+', '_', name).strip('_')


def cfg_T(cfg):
    """Transition-cost matrix used for the QAOA transition term.  If the config carries the REAL corpus matrix
    ('T_matrix', exported by export_predicate_from_corpus.py) it is used; otherwise a stand-in (-1 observed, +0.1 unseen)."""
    if cfg.get("T_matrix"):
        return np.array(cfg["T_matrix"], dtype=float)
    return np.where(cfg["_A"], -1.0, 0.1)


def walk_counts(A, d, terminal):
    """counts[i][a] = number of valid completions of positions i..d-1 given s_i = a
    (0-indexed positions, last position must equal `terminal`).  Python ints (exact)."""
    M = A.shape[0]
    counts = [[0] * M for _ in range(d)]
    counts[d - 1][terminal] = 1
    for i in range(d - 2, -1, -1):
        for a in range(M):
            counts[i][a] = sum(counts[i + 1][b] for b in range(M) if A[a, b])
    return counts


def count_valid(A, d, terminal):
    return sum(walk_counts(A, d, terminal)[0])


def enumerate_valid(A, d, terminal, limit=3_000_000):
    """Brute-force enumeration over all M^d candidates (ONLY to cross-check the DP count)."""
    M = A.shape[0]
    if M ** d > limit:
        return None
    K = 0
    for seq in itertools.product(range(M), repeat=d):
        if seq[-1] != terminal:
            continue
        if all(A[seq[i], seq[i + 1]] for i in range(d - 1)):
            K += 1
    return K


def spectral_radius(A):
    ev = np.linalg.eigvals(A.astype(float))
    return float(np.max(np.abs(ev)))


def grover_theta(N, K):
    return math.asin(math.sqrt(K / N))


def grover_P(r, N, K):
    th = grover_theta(N, K)
    return math.sin((2 * r + 1) * th) ** 2


def grover_r_manuscript(N, K):
    """Iteration count used in the first manuscript: round(pi/4 * sqrt(N/K))."""
    return int(round(math.pi / 4 * math.sqrt(N / K)))


def grover_r_opt(N, K):
    """Integer r in the first period maximizing the success probability."""
    th = grover_theta(N, K)
    r_max = int(math.ceil(math.pi / (2 * th)))
    best_r, best_p = 0, grover_P(0, N, K)
    for r in range(1, r_max + 1):
        p = grover_P(r, N, K)
        if p > best_p + 1e-15:
            best_r, best_p = r, p
    return best_r, best_p


def grover_r_for_target(N, K, target):
    """Smallest r with P(r) >= target (None if the first peak never reaches it)."""
    th = grover_theta(N, K)
    r_max = int(math.ceil(math.pi / (2 * th)))
    for r in range(0, r_max + 1):
        if grover_P(r, N, K) >= target:
            return r
    return None


def bootstrap_ci(values, n_boot=2000, alpha=0.05, seed=0):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def write_csv(path, rows, fieldnames=None):
    rows = list(rows)
    if not rows:
        return
    if fieldnames is None:
        fieldnames = []
        for r in rows:
            for k in r:
                if k not in fieldnames:
                    fieldnames.append(k)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, restval='')
        w.writeheader()
        for r in rows:
            w.writerow(r)


def banner(msg):
    print("\n" + "=" * 78)
    print(msg)
    print("=" * 78)
