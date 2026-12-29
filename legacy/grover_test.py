import numpy as np
import itertools
from corpus import build_transition_matrix

vocab = ["Dha", "Dhin", "Na", "Tin", "-"]
M = len(vocab)
T, counts, total = build_transition_matrix(vocab)
idx = {b: i for i, b in enumerate(vocab)}


def is_valid_phrase_strict(bols, required_end_bol="Dha"):
    if bols[-1] != required_end_bol:
        return False
    for i in range(len(bols) - 1):
        if bols[i] == bols[i + 1]:
            return False
    for i in range(len(bols) - 1):
        if T[idx[bols[i]], idx[bols[i + 1]]] > 0:
            return False
    return True


def grover_exact(d, required_end_bol="Dha", verbose=True):
    combos = list(itertools.product(vocab, repeat=d))
    N = len(combos)
    marked_mask = np.array([is_valid_phrase_strict(c, required_end_bol) for c in combos])
    K = marked_mask.sum()
    if K == 0:
        return None

    # exact statevector over N basis states (real amplitudes suffice for Grover)
    psi = np.ones(N) / np.sqrt(N)
    n_iter = max(1, round((np.pi / 4) * np.sqrt(N / K)))

    def oracle(v):
        v = v.copy()
        v[marked_mask] *= -1
        return v

    def diffusion(v):
        mean = v.mean()
        return 2 * mean - v

    success_by_iter = []
    for it in range(n_iter):
        psi = oracle(psi)
        psi = diffusion(psi)
        p_success = (psi[marked_mask] ** 2).sum()
        success_by_iter.append(p_success)

    p_final = success_by_iter[-1]
    classical_expected_trials = N / K  # expected # random draws (with replacement) to hit a marked item
    grover_queries = n_iter  # each Grover iteration = 1 oracle call

    if verbose:
        print(f"d={d}: N={N} states, K={K} marked ({100*K/N:.2f}%)")
        print(f"  classical expected oracle calls (random sampling) ~ {classical_expected_trials:.1f}")
        print(f"  Grover oracle calls (iterations) = {grover_queries}, success prob = {p_final:.3f}")
        print(f"  ratio (classical/Grover) = {classical_expected_trials/grover_queries:.2f}x fewer oracle calls")
    return dict(N=N, K=K, classical_expected=classical_expected_trials,
                grover_queries=grover_queries, success_prob=p_final)


print("Grover vs classical random-sampling oracle-call count, Tihai phrase-content search:")
results = {}
for d in [4, 5, 6, 7, 8]:
    r = grover_exact(d)
    if r:
        results[d] = r


def backtracking_search(d, required_end_bol="Dha"):
    """Smart classical search exploiting the LOCAL structure of the predicate
    (each beat's validity depends only on the previous beat) via
    depth-first search with incremental pruning -- the honest classical
    comparison, not naive random sampling, since our predicate is not truly
    a black-box unstructured oracle."""
    calls = [0]

    def valid_next(prev, nxt):
        calls[0] += 1
        if prev is not None and prev == nxt:
            return False
        if prev is not None and T[idx[prev], idx[nxt]] > 0:
            return False
        return True

    def dfs(pos, prev, phrase):
        if pos == d:
            return phrase if phrase[-1] == required_end_bol else None
        for sym in vocab:
            if valid_next(prev, sym):
                result = dfs(pos + 1, sym, phrase + [sym])
                if result is not None:
                    return result
        return None

    solution = dfs(0, None, [])
    return solution, calls[0]


print()
print("Honest classical comparison: backtracking search (exploits local/Markov structure of the predicate):")
for d in [4, 5, 6, 7, 8]:
    sol, calls = backtracking_search(d)
    g = results.get(d)
    if g:
        print(f"d={d}: backtracking found a solution in {calls} predicate checks "
              f"vs Grover's {g['grover_queries']} oracle calls "
              f"({'backtracking wins' if calls < g['grover_queries'] else 'Grover wins'})")
