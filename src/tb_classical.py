"""Classical algorithms with explicit elementary-operation counters (shared by scripts 03 and 04)."""
import numpy as np
from tb_common import walk_counts

def backtrack_once(A, d, terminal, rng, variant):
    """Return number of elementary checks until the first valid phrase is found.
    BT0     : random symbol order per depth; every transition lookup counted; terminal test counted at the leaf
    BT1     : as BT0 but the last position only tries the terminal symbol
    BTO     : replicates the counting of the ORIGINAL grover_test.py: every call of valid_next is counted, INCLUDING
              first-position candidates, and the terminal test at the leaf is NOT counted; random order per depth
    BTO_DET : BTO with the fixed vocabulary order (what the original script literally does -> one number per d)
    """
    M = A.shape[0]
    if variant == "BTO_DET":
        orders = [np.arange(M) for _ in range(d)]
    else:
        orders = [rng.permutation(M) for _ in range(d)]
    count_first = variant in ("BTO", "BTO_DET")
    checks = 0

    def rec(i, prev):
        nonlocal checks
        cands = [terminal] if (variant == "BT1" and i == d - 1) else orders[i]
        for c in cands:
            if i > 0 or count_first:
                checks += 1
            if i > 0 and not A[prev, c]:
                continue
            if i == d - 1:
                if variant == "BT0":
                    checks += 1
                    if c != terminal:
                        continue
                elif variant in ("BTO", "BTO_DET"):
                    if c != terminal:
                        continue
                return True
            if rec(i + 1, c):
                return True
        return False

    ok = rec(0, -1)
    assert ok, "predicate has no solution"
    return checks


def backtrack_reverse(A, d, terminal, rng):
    """BTR: build the phrase BACKWARD from the fixed terminal symbol (random predecessor order per depth).
    Needs no search whenever every symbol on the path has a predecessor (reviewer 5: 'construct valid phrases
    directly'); still a complete DFS so it is correct on every instance.  Cost = elementary checks."""
    M = A.shape[0]
    orders = [rng.permutation(M) for _ in range(d)]
    checks = 0

    def rec(i, nxt):          # choose s_i given s_{i+1} = nxt
        nonlocal checks
        if i < 0:
            return True
        for c in orders[i]:
            checks += 1
            if A[c, nxt] and rec(i - 1, c):
                return True
        return False

    ok = rec(d - 2, terminal)
    assert ok, "predicate has no solution"
    return checks


def dp_find_one(A, d, terminal):
    """Backward feasibility + forward construction.  Returns (phrase, checks_matrix, checks_adjlist)."""
    M = A.shape[0]
    reach = np.zeros((d, M), dtype=bool)
    reach[d - 1, terminal] = True
    E = int(A.sum())
    back_matrix = 0
    for i in range(d - 2, -1, -1):
        for a in range(M):
            for b in range(M):
                back_matrix += 1
                if A[a, b] and reach[i + 1, b]:
                    reach[i, a] = True
    back_adj = (d - 1) * E
    starts = [a for a in range(M) if reach[0, a]]
    if not starts:
        return None, back_matrix, back_adj
    s = [starts[0]]
    fwd = 0
    for i in range(d - 1):
        for b in range(M):
            fwd += 1
            if A[s[-1], b] and reach[i + 1, b]:
                s.append(b)
                break
    return s, back_matrix + fwd, back_adj + fwd


def dp_count_cost(A, d):
    return (d - 1) * A.shape[0] ** 2


def dp_uniform_sample(A, d, terminal, rng, counts=None):
    """Exact uniform sampler.  Returns (phrase, lookups_per_sample)."""
    M = A.shape[0]
    counts = counts or walk_counts(A, d, terminal)
    w = np.array(counts[0], dtype=float)
    s = [int(rng.choice(M, p=w / w.sum()))]
    lookups = 0
    for i in range(d - 1):
        w = np.array([counts[i + 1][b] if A[s[-1], b] else 0 for b in range(M)], dtype=float)
        lookups += M
        s.append(int(rng.choice(M, p=w / w.sum())))
    return s, lookups


def random_sampling_early_exit_cost(A, d, terminal, rng, trials=20000):
    """Average checks per random candidate if the predicate is evaluated with early exit."""
    M = A.shape[0]
    tot = 0
    for _ in range(trials):
        seq = rng.integers(0, M, size=d)
        c = 0
        ok = True
        for i in range(d - 1):
            c += 1
            if not A[seq[i], seq[i + 1]]:
                ok = False
                break
        if ok:
            c += 1  # terminal test
        tot += c
    return tot / trials


