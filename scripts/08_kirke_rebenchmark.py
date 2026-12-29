"""Re-benchmark of the rule-based Grover composition setting of Kirke (2019, 'qgMuse'), and generalisation experiments.

Kirke's implemented rule (his Eq. 25) is a Boolean function of three variables per time step,
        r = (LI(t-1) XOR DC(t))' . LI(t-1)' . LI(t)'          (x2 = LI(t-1), x1 = DC(t), x0 = LI(t))
whose only solution is x0 = x1 = x2 = 0.  His scaling argument (Sect. 3) is that systems of 12 or 30 Boolean sub-rules need
2^12 or 2^30/2 unstructured-search iterations.  This script tests that argument, in five parts:

  A  qgMuse rule: gate-level circuit mirroring his Fig. 1, exact simulation, success probability vs the 77% (simulator) and
     52% (ibmqx4) he reports, gate counts, and the classical cost of the same rule.
  B  His Eq. (8) (12 inputs) under two readings of the operator precedence: solution density, expected random-sampling cost,
     Grover iterations.
  C  Random rule systems built in the grammar of Eq. (8):  term = (AND of 3 literals) XOR (OR of 2 literals);
        family D: OR of T=n/4 terms (as in Eq. 8);  family C1: AND of n terms;  family C2: AND of 1.5n terms.
     Exact solution counts by exhaustive evaluation (n <= --max_n), Grover oracle calls with the success-optimal iteration count,
     and a classical backtracking search with three-valued (Kleene) partial evaluation (one formula evaluation per node).
  D  Melody-level version of his registral-direction rule (window of three notes) on a white-note alphabet: exact K by dynamic
     programming (checked by brute force for small d), Grover oracle calls vs classical forward construction.
  E  Affine rules (conjunctions of XOR / literal constraints, which is what qgMuse's rule is): Gaussian elimination over GF(2).

Usage:  python 08_kirke_rebenchmark.py [--n_list 12,16,20,28,36] [--seed 12345]   (needs: pip install python-sat for the CDCL baseline)
Outputs: results/08_*.csv
"""
import argparse
import itertools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import grover_P, grover_r_opt, ensure_results, write_csv, banner

REPORTED_SIM_P = 0.77     # Kirke (2019): ~77% on the IBM simulator (4096 shots)
REPORTED_HW_P = 0.52      # Kirke (2019): ~52% on ibmqx4 hardware


# ------------------------------------------------------------------------------------------------------ Part A
def qgmuse_rule(x0, x1, x2):
    """x0 = LI(t), x1 = DC(t), x2 = LI(t-1)."""
    return int((1 ^ (x2 ^ x1)) & (1 ^ x2) & (1 ^ x0))


def part_a(res):
    banner("Part A - qgMuse rule (3 variables): N = 8")
    sols = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if qgmuse_rule(a, b, c)]
    N, K = 8, len(sols)
    print(f"solutions (x0,x1,x2): {sols}  ->  K = {K}")
    rows = []
    sim_ok = None
    try:
        from qiskit import QuantumCircuit, transpile
        from qiskit_aer import AerSimulator
        sim = AerSimulator(method="statevector")

        def circuit(r):
            qc = QuantumCircuit(3)
            qc.h([0, 1, 2])
            for _ in range(r):
                qc.cx(2, 1); qc.x(1); qc.x(0); qc.x(2)       # oracle, step (1): XNOR of q1,q2; NOT q0, NOT q2
                qc.ccz(2, 1, 0)                                # step (2)
                qc.x(2); qc.x(0); qc.x(1); qc.cx(2, 1)         # step (3): undo
                qc.h([0, 1, 2]); qc.x([0, 1, 2])               # diffusion
                qc.ccz(0, 1, 2)
                qc.x([0, 1, 2]); qc.h([0, 1, 2])
            return qc
        sim_ok = True
    except Exception as e:  # noqa
        print("Qiskit not available, skipping circuit simulation:", repr(e))
        sim_ok = False

    for r in (1, 2):
        P_an = grover_P(r, N, K)
        row = {"r": r, "N": N, "K": K, "P_analytic": P_an, "toffoli_equiv_per_iteration": 2, "cx_per_iteration": 2,
               "expected_toffoli_until_success": 2 * r / P_an}
        if sim_ok:
            qc = circuit(r)
            qc.save_statevector()
            sv = np.asarray(sim.run(transpile(qc, sim, optimization_level=0)).result().get_statevector())
            row["P_simulated_circuit"] = float(abs(sv[0]) ** 2)           # basis state |000>
            row["abs_err"] = abs(row["P_simulated_circuit"] - P_an)
        rows.append(row)
        print(f"r={r}: P analytic = {P_an:.5f}" + (f", P circuit = {row['P_simulated_circuit']:.5f} (err {row['abs_err']:.1e})" if sim_ok else "") +
              f" | expected Toffoli-equivalents until success = {row['expected_toffoli_until_success']:.2f}")
    print(f"Kirke reports ~{REPORTED_SIM_P:.0%} (simulator) and ~{REPORTED_HW_P:.0%} (ibmqx4) for one iteration; analytic r=1: {grover_P(1, N, K):.1%}")
    print("Classical cost of the same rule: 3 literal/XOR constraints (affine), i.e. 3 elementary operations, or 1 table lookup.")
    write_csv(res / "08_qgmuse_rule.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------------------ Part B
def eq8(sr, parse):
    s = lambda i: sr[i - 1]
    n_ = lambda i: 1 - sr[i - 1]
    A1 = s(1) & s(2) & n_(3)
    if parse == "AND_before_XOR":
        t1 = A1 ^ ((n_(2) | s(4)) & s(3))
    else:                                   # alternative reading: (A1 xor (not s2 or s4)) and s3
        t1 = (A1 ^ (n_(2) | s(4))) & s(3)
    t2 = (s(1) & n_(5) & s(6)) ^ (s(6) | s(8))
    t3 = (s(9) & n_(10) & s(11)) ^ (s(10) | s(12))
    return t1 | t2 | t3


def part_b(res):
    banner("Part B - Kirke's Eq. (8): 12 inputs, N = 4096 (sr7 does not occur in the equation)")
    rows = []
    for parse in ("AND_before_XOR", "XOR_before_AND"):
        K = sum(eq8(sr, parse) for sr in itertools.product((0, 1), repeat=12))
        N = 4096
        r, P = grover_r_opt(N, K)
        row = {"reading": parse, "N": N, "K": K, "marked_fraction": K / N, "expected_random_draws_N_over_K": N / K,
               "grover_r_opt": r, "grover_P": P, "grover_expected_oracle_calls": r / P,
               "kirke_worst_case_iterations": 4096}
        rows.append(row)
        print(f"{parse}: K = {K} of {N} ({K / N:.1%} marked); random sampling needs {N / K:.2f} draws on average; "
              f"Grover r_opt = {r} (P = {P:.3f}); Kirke's worst case: 4096")
    write_csv(res / "08_eq8.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------------------ Part C
def rand_term(rng, n):
    vs = rng.choice(n, size=5, replace=False)
    pol = rng.integers(0, 2, size=5)
    A = ("and", [("lit", int(vs[i]), int(pol[i])) for i in range(3)])
    B = ("or", [("lit", int(vs[3 + i]), int(pol[3 + i])) for i in range(2)])
    return ("xor", A, B)


def make_system(rng, n, family):
    if family == "D":
        return ("or", [rand_term(rng, n) for _ in range(max(1, n // 4))])
    T = n if family == "C1" else int(1.5 * n)
    return ("and", [rand_term(rng, n) for _ in range(T)])


def eval_vec(f, bits):
    k = f[0]
    if k == "lit":
        return bits[f[1]] if f[2] else (1 - bits[f[1]])
    if k == "and":
        out = eval_vec(f[1][0], bits)
        for g in f[1][1:]:
            out = out & eval_vec(g, bits)
        return out
    if k == "or":
        out = eval_vec(f[1][0], bits)
        for g in f[1][1:]:
            out = out | eval_vec(g, bits)
        return out
    return eval_vec(f[1], bits) ^ eval_vec(f[2], bits)


def count_solutions(f, n, chunk_bits=20):
    total = 0
    size = 1 << min(n, chunk_bits)
    for start in range(0, 1 << n, size):
        idx = np.arange(start, start + size, dtype=np.int64)
        bits = [((idx >> v) & 1).astype(np.uint8) for v in range(n)]
        total += int(eval_vec(f, bits).sum())
    return total


def kleene(f, a):
    k = f[0]
    if k == "lit":
        v = a[f[1]]
        return None if v is None else (v if f[2] else 1 - v)
    if k == "and":
        res_ = 1
        for g in f[1]:
            v = kleene(g, a)
            if v == 0:
                return 0
            if v is None:
                res_ = None
        return res_
    if k == "or":
        res_ = 0
        for g in f[1]:
            v = kleene(g, a)
            if v == 1:
                return 1
            if v is None:
                res_ = None
        return res_
    x, y = kleene(f[1], a), kleene(f[2], a)
    return None if (x is None or y is None) else x ^ y


def backtrack_nodes(f, n, rng):
    """Chronological backtracking with three-valued pruning; cost = number of formula evaluations."""
    order = [rng.permutation(2) for _ in range(n)]
    a = [None] * n
    cnt = 0

    def rec(i):
        nonlocal cnt
        cnt += 1
        v = kleene(f, a)
        if v == 0:
            return False
        if v == 1:
            return True
        if i == n:
            return False
        for val in order[i]:
            a[i] = int(val)
            if rec(i + 1):
                return True
        a[i] = None
        return False

    ok = rec(0)
    return cnt, ok


def toffoli_compute(f):
    """Toffoli gates to compute the formula output into an ancilla: a k-input AND/OR costs k-1, XOR costs only CX, literals are free."""
    k = f[0]
    if k == "lit":
        return 0
    if k == "xor":
        return toffoli_compute(f[1]) + toffoli_compute(f[2])
    return sum(toffoli_compute(g) for g in f[1]) + (len(f[1]) - 1)


def grover_toffoli_per_iteration(f, n):
    """Oracle = compute + uncompute the formula (phase flip on the output ancilla) + diffusion (MCZ on n qubits = 2n-5 Toffolis)."""
    return 2 * toffoli_compute(f) + max(0, 2 * (n - 1) - 3)


def tseitin(f, n):
    clauses = []
    nxt = [n]

    def new():
        nxt[0] += 1
        return nxt[0]

    def enc(g):
        k = g[0]
        if k == "lit":
            return (g[1] + 1) if g[2] else -(g[1] + 1)
        if k in ("and", "or"):
            ins = [enc(h) for h in g[1]]
            o = new()
            if k == "and":
                clauses.extend([[-o, i] for i in ins])
                clauses.append([o] + [-i for i in ins])
            else:
                clauses.append([-o] + ins)
                clauses.extend([[o, -i] for i in ins])
            return o
        a, b = enc(g[1]), enc(g[2])
        o = new()
        clauses.extend([[-o, a, b], [-o, -a, -b], [o, -a, b], [o, a, -b]])
        return o

    root = enc(f)
    clauses.append([root])
    return clauses, nxt[0]


def cdcl_first(clauses):
    from pysat.solvers import Glucose4
    s = Glucose4(bootstrap_with=clauses, use_timer=True)
    ok = s.solve()
    st = s.accum_stats()
    t = s.time()
    s.delete()
    return ok, st, t


def cdcl_count(clauses, n, cap):
    """Exact number of satisfying input assignments by enumeration with blocking clauses (None if above cap)."""
    from pysat.solvers import Glucose4
    s = Glucose4(bootstrap_with=clauses)
    cnt = 0
    while s.solve():
        m = s.get_model()
        cnt += 1
        if cnt > cap:
            s.delete()
            return None
        s.add_clause([-m[v - 1] for v in range(1, n + 1)])
    s.delete()
    return cnt


def part_c(res, n_list, seed, n_inst, n_orders, cap):
    banner("Part C - random rule systems in the grammar of Kirke's Eq. (8): Grover (gate level) vs backtracking and CDCL")
    try:
        import pysat  # noqa: F401
        have_sat = True
    except Exception:
        have_sat = False
        print("python-sat not installed: CDCL baseline skipped (pip install python-sat)")
    rng = np.random.default_rng(seed)
    rows = []
    for family in ("D", "C1", "C2"):
        for n in n_list:
            if family == "D" and n > 20:
                continue
            made = tries = skipped = 0
            ninst = n_inst
            t0 = time.time()
            while made < ninst and tries < 30 * ninst:
                tries += 1
                f = make_system(rng, n, family)
                clauses, nv = tseitin(f, n) if have_sat else (None, None)
                if n <= 20:
                    K = count_solutions(f, n)
                else:
                    if not have_sat or family == "D":
                        continue
                    K = cdcl_count(clauses, n, cap)
                    if K is None:
                        skipped += 1
                        if skipped > 3 * ninst:
                            break
                        continue
                if K == 0:
                    continue
                made += 1
                N = 1 << n
                r, P = grover_r_opt(N, K)
                tof_iter = grover_toffoli_per_iteration(f, n)
                row = {"family": family, "n": n, "terms": len(f[1]), "N": N, "K": K, "marked_fraction": K / N,
                       "random_draws_expected": N / K, "grover_r_opt": r, "grover_P": P,
                       "grover_oracle_calls": (r / P) if r > 0 else 1 / P,
                       "grover_toffoli_per_iteration": tof_iter,
                       "grover_toffolis_total": (tof_iter * r / P) if r > 0 else float("nan")}
                if n <= 20:
                    nodes = []
                    for _ in range(n_orders):
                        c, ok = backtrack_nodes(f, n, rng)
                        assert ok
                        nodes.append(c)
                    row["naive_backtracking_nodes_mean"] = float(np.mean(nodes))
                if have_sat:
                    ok, st, t = cdcl_first(clauses)
                    assert ok
                    row.update({"cdcl_decisions": st["decisions"], "cdcl_conflicts": st["conflicts"],
                                "cdcl_propagations": st["propagations"], "cdcl_ms": t * 1000})
                    if r > 0:
                        row["break_even_factor_toffolis_per_propagation"] = row["grover_toffolis_total"] / max(1, st["propagations"])
                rows.append(row)
            print(f"family {family:>2} n={n:>2}: {made} instances ({skipped} skipped: K above cap), {time.time() - t0:.1f}s")
    import pandas as pd
    df = pd.DataFrame(rows)
    write_csv(res / "08_random_rule_systems.csv", rows)
    agg = {"instances": ("K", "size"), "median_marked_fraction": ("marked_fraction", "median"),
           "median_random_draws": ("random_draws_expected", "median"),
           "median_grover_oracle_calls": ("grover_oracle_calls", "median"),
           "median_grover_toffolis": ("grover_toffolis_total", "median")}
    if "naive_backtracking_nodes_mean" in df:
        agg["median_naive_backtracking_nodes"] = ("naive_backtracking_nodes_mean", "median")
    if have_sat:
        agg.update({"median_cdcl_propagations": ("cdcl_propagations", "median"), "median_cdcl_conflicts": ("cdcl_conflicts", "median"),
                    "median_cdcl_ms": ("cdcl_ms", "median"),
                    "median_break_even_factor": ("break_even_factor_toffolis_per_propagation", "median"),
                    "min_break_even_factor": ("break_even_factor_toffolis_per_propagation", "min")})
    g = df.groupby(["family", "n"]).agg(**agg)
    pd.set_option("display.width", 280)
    pd.set_option("display.max_columns", 30)
    print(g.round(3).to_string())
    g.round(5).to_csv(res / "08_random_rule_systems_summary.csv")
    return g


# ------------------------------------------------------------------------------------------------------ Part D
def melody_ok(pm2, pm1, p):
    i1, i2 = pm1 - pm2, p - pm1
    LI1, LI2 = int(abs(i1) >= 3), int(abs(i2) >= 3)
    DC = int(i1 * i2 < 0)
    return int((1 ^ (LI1 ^ DC)) & (1 ^ LI1) & (1 ^ LI2))


def melody_count_dp(W, d):
    """Number of white-note melodies of length d (alphabet size W) with melody_ok at every t = 3..d."""
    if d == 1:
        return W
    if d == 2:
        return W * W
    cnt = {(a, b): 1 for a in range(W) for b in range(W)}
    for _ in range(3, d + 1):
        new = {}
        for (a, b), c in cnt.items():
            for p in range(W):
                if melody_ok(a, b, p):
                    new[(b, p)] = new.get((b, p), 0) + c
        cnt = new
    return sum(cnt.values())


def melody_count_bf(W, d):
    return sum(1 for m in itertools.product(range(W), repeat=d)
               if all(melody_ok(m[t - 2], m[t - 1], m[t]) for t in range(2, d)))


def melody_forward_checks(W, d, rng):
    """Classical forward construction: first two notes free, then try candidates in random order until the rule holds."""
    m = [int(rng.integers(0, W)), int(rng.integers(0, W))]
    checks = 0
    for _ in range(3, d + 1):
        for p in rng.permutation(W):
            checks += 1
            if melody_ok(m[-2], m[-1], int(p)):
                m.append(int(p))
                break
        else:
            return None
    return checks


def part_d(res, seed, W=15):
    banner(f"Part D - melody-level registral-direction rule (window of 3 notes), W = {W} white notes")
    rng = np.random.default_rng(seed)
    for d in (3, 4, 5):
        assert melody_count_dp(W, d) == melody_count_bf(W, d), d
    print("DP count == brute-force count for d = 3, 4, 5")
    rows = []
    for d in range(3, 13):
        N = W ** d
        K = melody_count_dp(W, d)
        r, P = grover_r_opt(N, K)
        ck = [melody_forward_checks(W, d, rng) for _ in range(2000)]
        ck = [c for c in ck if c is not None]
        rows.append({"d": d, "W": W, "N": N, "K": K, "marked_fraction": K / N, "grover_r_opt": r, "grover_P": P,
                     "grover_oracle_calls": r / P, "classical_forward_construction_checks_mean": float(np.mean(ck)),
                     "classical_dead_ends": 2000 - len(ck),
                     "dp_count_lookups": (d - 2) * W ** 3 if d >= 3 else 0})
        print(f"d={d:>2} N={N:.3e} K={K:.4e} marked={K / N:.2e} | Grover r*={r:>4} (calls {r / P:>7.1f}) | "
              f"forward construction {np.mean(ck):>6.1f} checks | DP count {rows[-1]['dp_count_lookups']} lookups")
    write_csv(res / "08_melody_dp.csv", rows)
    return rows


# ------------------------------------------------------------------------------------------------------ Part E
def gf2_eliminate(rows, rhs, n):
    """rows: list of int bitmasks (bit v = variable v); returns (rank, consistent, row_xor_count)."""
    rows, rhs = list(rows), list(rhs)
    r = 0
    xors = 0
    m = len(rows)
    for col in range(n):
        piv = None
        for i in range(r, m):
            if (rows[i] >> col) & 1:
                piv = i
                break
        if piv is None:
            continue
        rows[r], rows[piv] = rows[piv], rows[r]
        rhs[r], rhs[piv] = rhs[piv], rhs[r]
        for i in range(m):
            if i != r and (rows[i] >> col) & 1:
                rows[i] ^= rows[r]
                rhs[i] ^= rhs[r]
                xors += 1
        r += 1
    consistent = all(not (rows[i] == 0 and rhs[i] == 1) for i in range(r, m))
    return r, consistent, xors


def grover_float(rank):
    """N/K = 2^rank for an affine system.  Returns (r_opt, P) using floating point (rank up to a few hundred)."""
    th = math.asin(2.0 ** (-rank / 2))
    r = max(0, round(math.pi / (4 * th) - 0.5))
    return r, math.sin((2 * r + 1) * th) ** 2


def part_e(res, seed):
    banner("Part E - affine rule systems (XOR / literal constraints) solved by Gaussian elimination over GF(2)")
    rng = np.random.default_rng(seed)
    # qgMuse's own rule as an affine system:  x2 = 0 ; x1 xor x2 = 0 ; x0 = 0
    rank, ok, xors = gf2_eliminate([1 << 2, (1 << 1) | (1 << 2), 1 << 0], [0, 0, 0], 3)
    print(f"qgMuse rule as affine system: rank {rank}, consistent {ok}, K = 2^(3-{rank}) = {2 ** (3 - rank)}")
    # brute-force check of K = 2^(n-rank) on small random systems
    for n in (10, 14):
        rows = [sum(1 << int(v) for v in rng.choice(n, 3, replace=False)) for _ in range(n)]
        xs = rng.integers(0, 2, n)
        rhs = [int(sum(((row >> v) & 1) * xs[v] for v in range(n)) % 2) for row in rows]
        rk, cons, _ = gf2_eliminate(rows, rhs, n)
        idx = np.arange(1 << n)
        bits = [((idx >> v) & 1) for v in range(n)]
        sat = np.ones(1 << n, dtype=bool)
        for row, b in zip(rows, rhs):
            par = np.zeros(1 << n, dtype=np.int64)
            for v in range(n):
                if (row >> v) & 1:
                    par ^= bits[v]
            sat &= (par == b)
        assert cons and int(sat.sum()) == 2 ** (n - rk), (n, int(sat.sum()), 2 ** (n - rk))
    print("brute-force solution count equals 2^(n-rank) for n = 10, 14")
    out = []
    for n in (20, 40, 60, 80, 100, 150, 200):
        rows = [sum(1 << int(v) for v in rng.choice(n, 3, replace=False)) for _ in range(n)]
        xs = rng.integers(0, 2, n)
        rhs = [int(sum(((row >> v) & 1) * int(xs[v]) for v in range(n)) % 2) for row in rows]
        t0 = time.perf_counter()
        rk, cons, xors = gf2_eliminate(rows, rhs, n)
        dt = (time.perf_counter() - t0) * 1000
        r, P = grover_float(rk)
        out.append({"n": n, "equations": n, "rank": rk, "consistent": cons, "log2_K": n - rk,
                    "elimination_row_xors": xors, "elimination_ms": dt, "grover_r_opt": float(r), "grover_P": P})
        print(f"n={n:>3}: rank {rk:>3}, K = 2^{n - rk}, elimination {xors:>6} row-XORs ({dt:.2f} ms) | Grover needs r* = {r:.3e} iterations (P = {P:.3f})")
    write_csv(res / "08_affine.csv", out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_list", default="12,16,20,28,36", help="variable counts for Part C (exact K: exhaustive for n<=20, enumeration above)")
    ap.add_argument("--cap", type=int, default=5000, help="skip instances with more than this many solutions when n>20")
    ap.add_argument("--instances", type=int, default=15)
    ap.add_argument("--orders", type=int, default=20)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--skip_c", action="store_true")
    args = ap.parse_args()
    res = ensure_results()
    part_a(res)
    part_b(res)
    if not args.skip_c:
        part_c(res, [int(x) for x in args.n_list.split(',')], args.seed, args.instances, args.orders, args.cap)
    part_d(res, args.seed)
    part_e(res, args.seed)
    print("\nwritten to", res)


if __name__ == "__main__":
    main()
