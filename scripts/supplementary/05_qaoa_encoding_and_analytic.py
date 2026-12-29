"""QAOA part: encoding growth vs simulation difficulty (answers reviewers 1, 2, 4, 5, 6).

Step 1  REPRODUCE Table 5 of the first manuscript (Pauli-term counts) from an explicit QUBO -> Ising construction.
        If these counts match (70, 105, 120, 180, 290, 330), the construction is the one the manuscript used.
Step 2  Compare matching encodings for k repeated segments:
          all_pairs : C(k,2) segment pairs      (first manuscript)
          chain     : k-1 links  (1-2, 2-3, ...)  -> enforces the same equalities (reviewers 1, 2, 6)
          star      : k-1 links to segment 1     -> same
        Interactions are ALWAYS two-body (ZZ) in every encoding: 'correlation order' is the number of linked segments,
        not the order of the Hamiltonian (reviewers 2, 6).
Step 3  Interaction-graph statistics: edges, max degree, a treewidth upper bound, and the p=1 MPS bond-dimension bound for
        three qubit orderings (segment-major = probably the first manuscript's, position-major, reverse Cuthill-McKee).
Step 4  EXACT p=1 QAOA energy by closed form (uniform |+> start, X mixer, e^{-i gamma C} then e^{-i beta sum X}); derived
        here and verified against full statevector simulation on random instances and on the real k=2,s=2 instance.
        Cost is polynomial in n, so 40-, 45-, 180- and 405-qubit instances are evaluated in milliseconds to seconds
        (cf. Ozaeta, van Dam, McMahon, arXiv:2012.03421).  This is the experiment that decides whether the
        'resource wall' claim of the first manuscript survives.
Step 5  (optional --quality) exact statevector p=1,2 optimisation on the 20-qubit k=2,s=2 instance: energy gap and
        probability of sampling a feasible phrase.

Usage:  python 05_qaoa_encoding_and_analytic.py --config config/predicate_user.json
"""
import argparse
import itertools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from tb_common import cfg_T, cfg_tag, load_cfg, ensure_results, write_csv, banner, CONFIG

LAM = {"unique": 10.0, "anchor": 5.0, "trans": 1.0, "match": 5.0}  # 10:5:1 as in the manuscript; match weight = anchor


# ---------------------------------------------------------------------------------- QUBO -> Ising
def qubit_index(k, s, M, a, i, j, order="segment_major"):
    if order == "segment_major":
        return (a * s + i) * M + j
    if order == "position_major":
        return (i * k + a) * M + j
    raise ValueError(order)


def match_links(k, enc):
    if enc == "all_pairs":
        return [(a, b) for a in range(k) for b in range(a + 1, k)]
    if enc == "chain":
        return [(a, a + 1) for a in range(k - 1)]
    if enc == "star":
        return [(0, a) for a in range(1, k)]
    raise ValueError(enc)


def build_ising(k, s, cfg, enc="all_pairs", include=("unique", "match", "sam", "khali", "trans"),
                order="segment_major"):
    """Return h (n,), J (n,n symmetric, zero diag), const.  Energy = const + sum h_i z_i + sum_{i<j} J_ij z_i z_j,
    z = +1 for x = 0 and -1 for x = 1 (x = (1 - z)/2)."""
    A, M = cfg["_A"], cfg["_M"]
    n = k * s * M
    lin = np.zeros(n)
    quad = {}
    const = 0.0

    def qi(a, i, j):
        return qubit_index(k, s, M, a, i, j, order)

    def add_quad(u, v, c):
        key = (min(u, v), max(u, v))
        quad[key] = quad.get(key, 0.0) + c

    T = cfg_T(cfg)  # real corpus matrix if exported, else stand-in (observed -1, unseen +0.1)
    if "unique" in include:
        for a in range(k):
            for i in range(s):
                const += LAM["unique"]
                for j in range(M):
                    lin[qi(a, i, j)] += -LAM["unique"]
                for j in range(M):
                    for l in range(j + 1, M):
                        add_quad(qi(a, i, j), qi(a, i, l), 2 * LAM["unique"])
    if "match" in include:
        for (a, b) in match_links(k, enc):
            for i in range(s):
                for j in range(M):
                    lin[qi(a, i, j)] += LAM["match"]
                    lin[qi(b, i, j)] += LAM["match"]
                    add_quad(qi(a, i, j), qi(b, i, j), -2 * LAM["match"])
    if "sam" in include:
        const += LAM["anchor"]
        lin[qi(0, 0, cfg["_idx"]["Dha"])] += -LAM["anchor"]
    if "khali" in include:
        kh = s // 2
        for name in ("Dha", "Dhin"):
            if name in cfg["_idx"]:
                lin[qi(0, kh, cfg["_idx"][name])] += LAM["anchor"]
    if "trans" in include:
        for a in range(k):
            for i in range(s - 1):
                for j in range(M):
                    for l in range(M):
                        add_quad(qi(a, i, j), qi(a, i + 1, l), LAM["trans"] * T[j, l])
    # x = (1 - z)/2
    h = np.zeros(n)
    J = np.zeros((n, n))
    for q in range(n):
        const += lin[q] / 2
        h[q] += -lin[q] / 2
    for (u, v), c in quad.items():
        const += c / 4
        h[u] += -c / 4
        h[v] += -c / 4
        J[u, v] += c / 4
        J[v, u] += c / 4
    return h, J, const


def pauli_count(h, J, tol=1e-12):
    nz = int((np.abs(h) > tol).sum())
    nzz = int((np.abs(np.triu(J, 1)) > tol).sum())
    return nz, nzz, nz + nzz


def qubo_energy_bits(x, k, s, cfg, enc, include, order="segment_major"):
    """Direct evaluation of the QUBO polynomial for a 0/1 vector x (used to validate the Ising conversion)."""
    A, M = cfg["_A"], cfg["_M"]
    T = cfg_T(cfg)

    def X(a, i, j):
        return x[qubit_index(k, s, M, a, i, j, order)]

    E = 0.0
    if "unique" in include:
        for a in range(k):
            for i in range(s):
                E += LAM["unique"] * (1 - sum(X(a, i, j) for j in range(M))) ** 2
    if "match" in include:
        for (a, b) in match_links(k, enc):
            for i in range(s):
                for j in range(M):
                    E += LAM["match"] * (X(a, i, j) - X(b, i, j)) ** 2
    if "sam" in include:
        E += LAM["anchor"] * (X(0, 0, cfg["_idx"]["Dha"]) - 1) ** 2
    if "khali" in include:
        kh = s // 2
        for name in ("Dha", "Dhin"):
            if name in cfg["_idx"]:
                E += LAM["anchor"] * X(0, kh, cfg["_idx"][name])
    if "trans" in include:
        for a in range(k):
            for i in range(s - 1):
                for j in range(M):
                    for l in range(M):
                        E += LAM["trans"] * T[j, l] * X(a, i, j) * X(a, i + 1, l)
    return E


def ising_energy_bits(x, h, J, const):
    z = 1 - 2 * np.asarray(x, dtype=float)
    return const + h @ z + 0.5 * z @ J @ z


# ---------------------------------------------------------------------------------- p=1 closed form
def qaoa_p1_energy(h, J, const, gamma, beta):
    """<C> after exp(-i beta sum X) exp(-i gamma C)|+>^n, C = const + sum h z + sum_{u<v} J z z.  Vectorised over edges."""
    n = len(h)
    c2 = np.cos(2 * gamma * J)                       # diag = cos(0) = 1
    prod_all = np.prod(c2, axis=1)
    Z = math.sin(2 * beta) * np.sin(2 * gamma * h) * prod_all
    E = const + float(h @ Z)
    U, V = np.nonzero(np.triu(J, 1))
    if len(U) == 0:
        return E
    Jv = J[U, V]
    ar = np.arange(len(U))

    def prod_excl(rows):                              # product over j != u, v of rows[e, j]
        R = rows.copy()
        R[ar, U] = 1.0
        R[ar, V] = 1.0
        return np.prod(R, axis=1)

    Pu = prod_excl(c2[U])
    Pv = prod_excl(c2[V])
    Pplus = prod_excl(np.cos(2 * gamma * (J[U] + J[V])))
    Pminus = prod_excl(np.cos(2 * gamma * (J[U] - J[V])))
    a = 2 * gamma * Jv
    zy = np.sin(a) * (np.cos(2 * gamma * h[V]) * Pv + np.cos(2 * gamma * h[U]) * Pu)
    yy = 0.5 * (Pminus * np.cos(2 * gamma * (h[U] - h[V])) - Pplus * np.cos(2 * gamma * (h[U] + h[V])))
    ZZ = 0.5 * math.sin(4 * beta) * zy + math.sin(2 * beta) ** 2 * yy
    return E + float(Jv @ ZZ)


# ---------------------------------------------------------------------------------- exact statevector (n <= ~22)
def all_energies(h, J, const):
    n = len(h)
    idx = np.arange(2 ** n, dtype=np.int64)
    E = np.full(2 ** n, const, dtype=float)
    zs = [1.0 - 2.0 * ((idx >> u) & 1) for u in range(n)]
    for u in range(n):
        if h[u] != 0:
            E += h[u] * zs[u]
    U, V = np.nonzero(np.triu(J, 1))
    for u, v in zip(U, V):
        E += J[u, v] * zs[u] * zs[v]
    return E


def statevector_qaoa(h, J, const, gammas, betas, E=None):
    n = len(h)
    E = all_energies(h, J, const) if E is None else E
    # global constant only adds a global phase to the cost layer: use E - const for the phase
    psi = np.full(2 ** n, 1.0 / math.sqrt(2 ** n), dtype=complex)
    for g, b in zip(gammas, betas):
        psi *= np.exp(-1j * g * (E - const))
        c, s_ = math.cos(b), math.sin(b)
        for u in range(n):
            p = psi.reshape(2 ** (n - u - 1), 2, 2 ** u)
            psi = (c * p - 1j * s_ * p[:, ::-1, :]).reshape(-1)
    prob = np.abs(psi) ** 2
    return float(prob @ E), prob, E


# ---------------------------------------------------------------------------------- graph statistics
def adjacency(J, tol=1e-12):
    return np.abs(J) > tol


def mps_bond_bound_log2(adj, perm):
    """For the one-layer cost unitary (product of 2-qubit diagonal gates) followed by a product of 1-qubit gates, the bond
    dimension across a cut is at most 2^min(|L_adj|,|R_adj|), where L_adj (R_adj) = qubits on the left (right) with at least
    one interaction crossing the cut.  Returns the maximum over cuts of min(|L_adj|,|R_adj|)."""
    n = len(perm)
    P = adj[np.ix_(perm, perm)]
    best = 0
    for c in range(1, n):
        l_adj = int(P[:c, c:].any(axis=1).sum())
        r_adj = int(P[:c, c:].any(axis=0).sum())
        best = max(best, min(l_adj, r_adj))
    return best


def orderings_for(k, s, M, adj):
    n = k * s * M
    seg = list(range(n))  # qubit_index with segment_major IS the identity on a segment-major build
    # build position-major permutation expressed in segment-major labels
    pos = sorted(range(n), key=lambda q: ((q // M) % s, (q // M) // s, q % M))
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import reverse_cuthill_mckee
    rcm = list(reverse_cuthill_mckee(csr_matrix(adj.astype(int)), symmetric_mode=True))
    return {"segment_major": seg, "position_major": pos, "rcm": rcm}


def treewidth_ub(adj):
    import networkx as nx
    from networkx.algorithms.approximation import treewidth_min_fill_in, treewidth_min_degree
    G = nx.from_numpy_array(adj.astype(int))
    tw1, _ = treewidth_min_degree(G)
    return int(tw1)


def best_p1(h, J, const, ng=60, nb=30):
    """Coarse grid then Nelder-Mead on the closed-form energy.  Returns (E, gamma, beta)."""
    from scipy.optimize import minimize
    best = (np.inf, 0, 0)
    for g in np.linspace(0.005, 0.6, ng):
        for b in np.linspace(0.02, math.pi / 2, nb):
            e = qaoa_p1_energy(h, J, const, g, b)
            if e < best[0]:
                best = (e, g, b)
    r = minimize(lambda x: qaoa_p1_energy(h, J, const, x[0], x[1]), [best[1], best[2]], method="Nelder-Mead",
                 options={"xatol": 1e-6, "fatol": 1e-9, "maxiter": 400})
    return (float(r.fun), float(r.x[0]), float(r.x[1])) if r.fun < best[0] else best


def feasible_optimum(k, s, cfg):
    """Minimum energy over FEASIBLE assignments (one-hot, identical segments, Sam anchor, Khali handled): an upper bound on
    the ground energy, equal to it when penalties are strong enough (checked by brute force on the small instance)."""
    A, M = cfg["_A"], cfg["_M"]
    T = cfg_T(cfg)
    dha = cfg["_idx"]["Dha"]
    res = [cfg["_idx"][nm] for nm in ("Dha", "Dhin") if nm in cfg["_idx"]]
    best = np.inf
    for seq in itertools.product(range(M), repeat=s):
        if seq[0] != dha:
            continue
        e = k * LAM["trans"] * sum(T[seq[i], seq[i + 1]] for i in range(s - 1))
        if seq[s // 2] in res:
            e += LAM["anchor"]
        best = min(best, e)
    return best


# ---------------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG / "predicate_user.json"))
    ap.add_argument("--quality", action="store_true", help="exact statevector p=1,2 optimisation on k=2,s=2 (20 qubits)")
    ap.add_argument("--quality_pmax", type=int, default=2)
    ap.add_argument("--max_n_graph_stats", type=int, default=200, help="skip treewidth heuristic above this many qubits")
    args = ap.parse_args()
    cfg = load_cfg(args.config)
    tag = cfg_tag(args.config)
    M = cfg["_M"]
    res = ensure_results()
    rng = np.random.default_rng(1)

    # ---- Step 1: reproduce Table 5
    banner("Step 1 - Pauli-term counts vs Table 5 of the first manuscript (all-pairs encoding)")
    TABLE5 = {("match", 2, 2): 70, ("match", 2, 3): 105, ("match", 3, 2): 120, ("match", 3, 3): 180,
              ("full", 2, 4): 290, ("full", 3, 3): 330}
    rows = []
    ok_all = True
    for (kind, k, s), expected in TABLE5.items():
        include = ("unique", "match") if kind == "match" else ("unique", "match", "sam", "khali", "trans")
        h, J, c = build_ising(k, s, cfg, "all_pairs", include)
        nz, nzz, tot = pauli_count(h, J)
        ok = tot == expected
        ok_all &= ok
        rows.append({"hamiltonian": kind, "k": k, "s": s, "qubits": k * s * M, "Z_terms": nz, "ZZ_terms": nzz,
                     "pauli_terms": tot, "table5_value": expected, "matches": ok})
        print(f"{kind:>5} k={k} s={s} qubits={k*s*M:>3}: Z={nz:>3} ZZ={nzz:>3} total={tot:>4}  (Table 5: {expected})  {'OK' if ok else 'MISMATCH'}")
    print("Reconstruction reproduces Table 5 exactly:", ok_all)
    write_csv(res / f"05_table5_reproduction__{tag}.csv", rows)

    # ---- validation of the Ising conversion
    banner("Validation 1 - QUBO polynomial vs Ising form on random bit strings")
    k, s = 2, 3
    inc = ("unique", "match", "sam", "khali", "trans")
    h, J, c = build_ising(k, s, cfg, "all_pairs", inc)
    errs = []
    for _ in range(200):
        x = rng.integers(0, 2, size=len(h))
        errs.append(abs(qubo_energy_bits(x, k, s, cfg, "all_pairs", inc) - ising_energy_bits(x, h, J, c)))
    print(f"max |E_QUBO - E_Ising| over 200 random states (k=2,s=3, n={len(h)}): {max(errs):.2e}")

    banner("Validation 2 - closed-form p=1 energy vs exact statevector (random dense Ising, n=8..12)")
    vrows = []
    for n in (6, 8, 10, 12):
        for trial in range(3):
            hh = rng.normal(size=n)
            JJ = np.triu(rng.normal(size=(n, n)), 1)
            JJ = JJ + JJ.T
            g, b = rng.uniform(0.05, 1.0), rng.uniform(0.05, 1.5)
            ex, _, _ = statevector_qaoa(hh, JJ, 0.3, [g], [b])
            an = qaoa_p1_energy(hh, JJ, 0.3, g, b)
            vrows.append({"case": f"random_n{n}", "abs_err": abs(ex - an)})
    print("max abs error random instances:", max(r["abs_err"] for r in vrows))

    h2, J2, c2 = build_ising(2, 2, cfg, "all_pairs", inc)
    E2 = all_energies(h2, J2, c2)
    for (g, b) in [(0.07, 0.4), (0.15, 0.9), (0.3, 0.25)]:
        ex, _, _ = statevector_qaoa(h2, J2, c2, [g], [b], E=E2)
        an = qaoa_p1_energy(h2, J2, c2, g, b)
        vrows.append({"case": f"k2s2_n{len(h2)}_g{g}_b{b}", "abs_err": abs(ex - an)})
        print(f"k=2,s=2 (n={len(h2)}) gamma={g} beta={b}: exact={ex:.10f} closed form={an:.10f} err={abs(ex-an):.1e}")
    write_csv(res / f"05_validation_closed_form__{tag}.csv", vrows)
    print("closed form validated:", max(r["abs_err"] for r in vrows) < 1e-8)
    print(f"k=2,s=2: min over all 2^{len(h2)} states = {E2.min():.4f} ; feasible optimum = {feasible_optimum(2, 2, cfg):.4f}")

    # ---- Step 2-4
    banner("Steps 2-4 - encodings, graph statistics, MPS bond bound, closed-form p=1 energy and its cost")
    grid = [(2, 4), (3, 3), (3, 4), (4, 4), (6, 4), (9, 4)]
    srows = []
    for (k, s) in grid:
        for enc in ("all_pairs", "chain", "star"):
            if k == 2 and enc != "all_pairs":
                continue  # identical for k=2
            h, J, c = build_ising(k, s, cfg, enc, inc)
            n = len(h)
            nz, nzz, tot = pauli_count(h, J)
            adj = adjacency(J)
            row = {"k": k, "s": s, "encoding": enc, "qubits": n, "pauli_terms": tot, "ZZ_terms": nzz,
                   "segment_links": len(match_links(k, enc)), "max_degree": int(adj.sum(axis=1).max()),
                   "max_interaction_order": 2}
            if n <= args.max_n_graph_stats:
                orders = orderings_for(k, s, M, adj)
                for nm, perm in orders.items():
                    row[f"log2_MPS_bond_bound_{nm}"] = mps_bond_bound_log2(adj, perm)
                t0 = time.time()
                row["treewidth_upper_bound_min_degree"] = treewidth_ub(adj)
            t0 = time.time()
            nrep = 5
            for _ in range(nrep):
                qaoa_p1_energy(h, J, c, 0.1, 0.4)
            row["seconds_per_closed_form_energy_eval"] = (time.time() - t0) / nrep
            t0 = time.time()
            Eb, gb, bb = best_p1(h, J, c, ng=30, nb=15)
            row["seconds_p1_optimisation"] = time.time() - t0
            Efeas = feasible_optimum(k, s, cfg)
            row["E_p1_optimised"] = Eb
            row["E_uniform_start(no QAOA)"] = c
            row["E_best_feasible"] = Efeas
            row["energy_gain_fraction_WITHIN_encoding_only"] = (c - Eb) / (c - Efeas)  # NOT comparable across encodings
            row["gamma*"], row["beta*"] = gb, bb
            srows.append(row)
            print(f"k={k} s={s} {enc:<9} n={n:>3} terms={tot:>5} links={row['segment_links']:>2} | "
                  f"log2 MPS bond bound seg/pos/rcm = {row.get('log2_MPS_bond_bound_segment_major','-')}/"
                  f"{row.get('log2_MPS_bond_bound_position_major','-')}/{row.get('log2_MPS_bond_bound_rcm','-')} "
                  f"tw<= {row.get('treewidth_upper_bound_min_degree','-')} | closed-form p=1 eval {row['seconds_per_closed_form_energy_eval']*1000:.1f} ms "
                  f"| within-encoding energy gain {row['energy_gain_fraction_WITHIN_encoding_only']:.3f}")
    write_csv(res / f"05_encodings_and_p1__{tag}.csv", srows)

    # ---- Step 5 optional
    if args.quality:
        banner("Step 5 - exact statevector QAOA quality on k=2,s=2 (20 qubits)")
        from scipy.optimize import minimize
        h, J, c = build_ising(2, 2, cfg, "all_pairs", inc)
        E = all_energies(h, J, c)
        Efeas = feasible_optimum(2, 2, cfg)
        # feasible = QUBO energy equals a feasible-assignment energy: test membership via zero penalty terms
        pen = ("unique", "match", "sam")
        hp, Jp, cp = build_ising(2, 2, cfg, "all_pairs", pen)
        Ep = all_energies(hp, Jp, cp)
        feasible_mask = np.abs(Ep) < 1e-9
        print(f"feasible states (one-hot, equal segments, Sam ok): {int(feasible_mask.sum())} of {len(E)}")
        qrows = []
        for p in range(1, args.quality_pmax + 1):
            best = None
            for trial in range(3 if p > 1 else 1):
                x0 = rng.uniform(0.02, 0.3, size=p).tolist() + rng.uniform(0.1, 1.2, size=p).tolist()
                f = lambda x: statevector_qaoa(h, J, c, x[:p], x[p:], E=E)[0]
                r = minimize(f, x0, method="COBYLA", options={"maxiter": 120, "rhobeg": 0.1})
                if best is None or r.fun < best.fun:
                    best = r
            e, prob, _ = statevector_qaoa(h, J, c, best.x[:p], best.x[p:], E=E)
            pf = float(prob[feasible_mask].sum())
            gs = float(prob[np.argmin(E) == np.arange(len(E))].sum())
            qrows.append({"p": p, "E_qaoa": e, "E_uniform": c, "E_ground": float(E.min()), "P_feasible": pf,
                          "P_ground_state": gs, "gain_fraction": (c - e) / (c - E.min())})
            print(f"p={p}: <C>={e:.3f} (uniform {c:.3f}, ground {E.min():.3f}) gain={qrows[-1]['gain_fraction']:.3f} "
                  f"P(feasible)={pf:.4f}  P(ground)={gs:.4f}")
        write_csv(res / f"05_quality_k2s2__{tag}.csv", qrows)
    print("\nWritten to", res)


if __name__ == "__main__":
    main()
