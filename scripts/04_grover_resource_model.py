"""Gate-level Grover model for the Tihai content predicate (answers reviewers 2, 4, 5, 6).

Part A  Circuit.  Symbols are binary-coded with BITS=3 qubits each.  The search space is the UNIFORM superposition over
        the M valid codes (state preparation V per symbol), so N = M^d, not 8^d.
        Oracle   : (d-1) transition flags, each computed by multi-controlled X gates (one per allowed pair, or per
                   disallowed pair if that is cheaper), phase flip controlled on all flags AND on the terminal symbol,
                   then UNCOMPUTATION of the flags.
        Diffusion: V^dagger on every symbol, reflection about |0...0>, V on every symbol.
Part B  Correctness: for d in --verify_d the circuit is simulated exactly (Aer statevector) and the probability of
        measuring a valid phrase is compared with the analytic  sin^2((2r+1) asin sqrt(K/N)); ancillas must return to |0>.
Part C  Resources per Grover iteration: multi-controlled-X inventory, Toffoli count (V-chain, c-2 clean ancillas),
        CX count (Toffoli = 6 CX), T count (Toffoli = 7 T), qubit count; cross-check against a full Qiskit transpile
        (no-ancilla synthesis) for small d.  The closed-form model is checked against the built circuit for d<=8
        and then extended to larger d.
Part D  Iteration policies at a common success target: manuscript rule, argmax, P>=0.9/0.99, unknown-K search
        (Boyer-Brassard-Hoyer-Tapp), repetition until success, quantum-counting-free accounting.
Part E  Break-even analysis: rho* = (classical elementary checks) / (Grover Toffolis).  rho* < 1 means Grover loses even if a
        Toffoli gate costs the same as one classical table lookup.  Also the per-gate error rate needed for 50% overall success.

Usage:  python 04_grover_resource_model.py --config config/predicate_user.json --verify_d 3 4 5
"""
import argparse
import itertools
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from tb_common import (cfg_tag, load_cfg, count_valid, grover_P, grover_r_manuscript, grover_r_opt, grover_r_for_target,
                       grover_theta, ensure_results, write_csv, banner, CONFIG)
from tb_classical import backtrack_once, backtrack_reverse, dp_find_one

BITS = 3  # qubits per symbol (supports M <= 8)


# ------------------------------------------------------------------ circuit construction
def sym_q(i):
    return [BITS * i + t for t in range(BITS)]


def flag_q(d, i):
    return BITS * d + i


def disallowed_pairs(A):
    M = A.shape[0]
    return [(j, k) for j in range(M) for k in range(M) if not A[j, k]]


def allowed_pairs(A):
    M = A.shape[0]
    return [(j, k) for j in range(M) for k in range(M) if A[j, k]]


def pick_mode(A):
    """Use whichever of {allowed, disallowed} has fewer pairs (invalid codes never occur, see docstring)."""
    return ("complement", disallowed_pairs(A)) if len(disallowed_pairs(A)) < len(allowed_pairs(A)) \
        else ("direct", allowed_pairs(A))


def _x_on_zero_bits(qc, qubits, value):
    for t, q in enumerate(qubits):
        if not (value >> t) & 1:
            qc.x(q)


def compute_flags(qc, d, A):
    mode, pairs = pick_mode(A)
    for i in range(d - 1):
        f = flag_q(d, i)
        if mode == "complement":
            qc.x(f)
        for (j, k) in pairs:
            qa, qb = sym_q(i), sym_q(i + 1)
            _x_on_zero_bits(qc, qa, j)
            _x_on_zero_bits(qc, qb, k)
            qc.mcx(qa + qb, f)
            _x_on_zero_bits(qc, qa, j)
            _x_on_zero_bits(qc, qb, k)


def phase_flip(qc, d, terminal):
    last = sym_q(d - 1)
    flags = [flag_q(d, i) for i in range(d - 1)]
    _x_on_zero_bits(qc, last, terminal)
    qubits = flags + last
    tgt, ctrls = qubits[-1], qubits[:-1]
    qc.h(tgt)
    qc.mcx(ctrls, tgt)
    qc.h(tgt)
    _x_on_zero_bits(qc, last, terminal)


def oracle(qc, d, A, terminal):
    compute_flags(qc, d, A)
    phase_flip(qc, d, terminal)
    compute_flags(qc, d, A)  # uncomputation (self-inverse)


def apply_V(qc, qubits, M, inverse=False):
    """Uniform superposition over codes 0..M-1 on 3 qubits, built from plain gates (Ry, H, controlled-H).
    (Qiskit's StatePreparation.inverse() emits 'multiplexer' ops that crash some Aer versions.)
      M=5 : Ry on the MSB with P(1)=1/5, then H on the two low qubits controlled on MSB=0.
      M=8,4,2: Hadamards.      Other M: not supported (raise) - extend if your alphabet needs it."""
    q0, q1, q2 = qubits
    if M == 5:
        theta = 2 * math.asin(math.sqrt(1 / 5))
        if not inverse:
            qc.ry(theta, q2)
            qc.x(q2)
            qc.ch(q2, q0)
            qc.ch(q2, q1)
            qc.x(q2)
        else:
            qc.x(q2)
            qc.ch(q2, q1)
            qc.ch(q2, q0)
            qc.x(q2)
            qc.ry(-theta, q2)
    elif M in (2, 4, 8):
        for q in qubits[: int(math.log2(M))]:
            qc.h(q)
    else:
        raise NotImplementedError(f"state preparation for M={M} not implemented; use M in (2,4,5,8)")


def diffusion(qc, d, M):
    for i in range(d):
        apply_V(qc, sym_q(i), M, inverse=True)
    data = list(range(BITS * d))
    qc.x(data)
    qc.h(data[-1])
    qc.mcx(data[:-1], data[-1])
    qc.h(data[-1])
    qc.x(data)
    for i in range(d):
        apply_V(qc, sym_q(i), M)


def build_grover(d, A, terminal, r, include_state_prep=True):
    from qiskit import QuantumCircuit
    M = A.shape[0]
    qc = QuantumCircuit(BITS * d + (d - 1))
    if include_state_prep:
        for i in range(d):
            apply_V(qc, sym_q(i), M)
    for _ in range(r):
        oracle(qc, d, A, terminal)
        diffusion(qc, d, M)
    return qc


def build_one_iteration(d, A, terminal):
    return build_grover(d, A, terminal, 1, include_state_prep=False)


# ------------------------------------------------------------------ resource accounting
def tof_of_mcx(c):
    """Toffoli gates for a c-controlled X with a V-chain of c-2 clean (reusable) ancillas."""
    if c <= 1:
        return 0
    if c == 2:
        return 1
    return 2 * c - 3


def inventory(qc):
    """Count gates of an abstract circuit: multi-controlled-X by number of controls, plus 1-qubit/other."""
    inv = {}
    other_1q = 0
    other_multi = {}
    for ci in qc.data:
        op = ci.operation
        name = op.name
        nq = len(ci.qubits)
        if hasattr(op, "num_ctrl_qubits") and name.startswith(("mcx", "cx", "ccx", "c3x", "c4x")) or name in ("cx", "ccx"):
            c = getattr(op, "num_ctrl_qubits", nq - 1)
            inv[c] = inv.get(c, 0) + 1
        elif nq == 1:
            other_1q += 1
        else:
            other_multi[name] = other_multi.get(name, 0) + 1
    return inv, other_1q, other_multi


def model_counts(d, A, V_cx):
    """Closed-form per-iteration counts (same structure as the circuit above)."""
    mode, pairs = pick_mode(A)
    P = len(pairs)
    flags_mcx6 = (d - 1) * P            # per compute pass
    inv = {}
    for c, n in ((6, 2 * flags_mcx6), (d + 1, 1), (3 * d - 1, 1)):  # flags (compute+uncompute), phase flip, diffusion MCZ
        inv[c] = inv.get(c, 0) + n                                    # accumulate: control counts can coincide
    tof = sum(tof_of_mcx(c) * n for c, n in inv.items())
    nV = 2 * d                           # V^dagger and V on every symbol
    cx = 6 * tof + nV * V_cx
    t = 7 * tof
    qubits = BITS * d + (d - 1) + max(0, max(inv) - 2)
    return {"mcx_inventory": inv, "toffoli": tof, "cx": cx, "T": t, "total_qubits_with_ladder_ancillas": qubits,
            "pairs_used_per_flag": P, "flag_mode": mode}


def v_cx_count(M):
    from qiskit import QuantumCircuit, transpile
    qc = QuantumCircuit(BITS)
    apply_V(qc, [0, 1, 2], M)
    t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=1)
    return t.count_ops().get("cx", 0)


# ------------------------------------------------------------------ correctness check by exact simulation
def verify_by_simulation(d, A, terminal, r_list):
    from qiskit import transpile
    from qiskit_aer import AerSimulator
    M = A.shape[0]
    N = M ** d
    K = count_valid(A, d, terminal)
    valid = [s for s in itertools.product(range(M), repeat=d)
             if s[-1] == terminal and all(A[s[i], s[i + 1]] for i in range(d - 1))]
    assert len(valid) == K
    idxs = np.array([sum(v << (BITS * i) for i, v in enumerate(s)) for s in valid])
    sim = AerSimulator(method="statevector")
    out = []
    for r in r_list:
        qc = build_grover(d, A, terminal, r)
        qc.save_statevector()
        tqc = transpile(qc, sim, optimization_level=0)
        sv = np.asarray(sim.run(tqc).result().get_statevector())
        p = np.abs(sv) ** 2
        n_data = BITS * d
        p_anc_zero = p[: 2 ** n_data].sum()          # ancilla bits are the high bits
        p_valid = p[idxs].sum()
        out.append({"d": d, "r": r, "P_simulated": float(p_valid), "P_analytic": grover_P(r, N, K),
                    "abs_err": abs(float(p_valid) - grover_P(r, N, K)), "P_ancillas_all_zero": float(p_anc_zero),
                    "qubits_simulated": qc.num_qubits})
    return out


def transpiled_cx(d, A, terminal):
    """No-ancilla Qiskit synthesis of ONE iteration (cross-check; far more CX than the V-chain model)."""
    from qiskit import transpile
    qc = build_one_iteration(d, A, terminal)
    t = transpile(qc, basis_gates=["cx", "rz", "sx", "x"], optimization_level=0)
    ops = t.count_ops()
    return int(ops.get("cx", 0)), int(t.depth())


# ------------------------------------------------------------------ unknown-K search (BBHT)
def bbht_expected(N, K, trials=20000, seed=7, lam=6 / 5):
    rng = np.random.default_rng(seed)
    th = grover_theta(N, K)
    its, att = [], []
    for _ in range(trials):
        m, it, a = 1.0, 0, 0
        while True:
            j = int(rng.integers(0, max(1, math.ceil(m))))
            it += j
            a += 1
            if rng.random() < math.sin((2 * j + 1) * th) ** 2:
                break
            m = min(lam * m, math.sqrt(N))
        its.append(it)
        att.append(a)
    return float(np.mean(its)), float(np.mean(att))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG / "predicate_user.json"))
    ap.add_argument("--dmin", type=int, default=3)
    ap.add_argument("--dmax", type=int, default=12)
    ap.add_argument("--verify_d", type=int, nargs="*", default=[3, 4, 5])
    ap.add_argument("--transpile_d", type=int, nargs="*", default=[3, 4])
    ap.add_argument("--orderings", type=int, default=500)
    ap.add_argument("--seed", type=int, default=12345)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    tag = cfg_tag(args.config)
    A, M, term = cfg["_A"], cfg["_M"], cfg["_terminal"]
    res = ensure_results()
    banner(f"Grover resource model | config={cfg['name']} | M={M} | allowed pairs={int(A.sum())}")
    mode, pairs = pick_mode(A)
    print(f"flag construction mode: {mode} ({len(pairs)} six-control gates per flag per compute pass)")
    V_cx = v_cx_count(M)
    print(f"state-preparation block V (uniform over {M} codes): {V_cx} CX after transpile")

    # ---- Part B: exact simulation check
    banner("Part B - exact simulation of the gate-level circuit vs analytic success probability")
    ver_rows = []
    for d in args.verify_d:
        N, K = M ** d, count_valid(A, d, term)
        r_o, _ = grover_r_opt(N, K)
        t0 = time.time()
        rows = verify_by_simulation(d, A, term, sorted({1, r_o}))
        ver_rows += rows
        for r in rows:
            print(f"d={r['d']} r={r['r']} qubits={r['qubits_simulated']}: P_sim={r['P_simulated']:.6f} "
                  f"P_analytic={r['P_analytic']:.6f} err={r['abs_err']:.1e} ancillas->0: {r['P_ancillas_all_zero']:.6f} "
                  f"({time.time()-t0:.1f}s)")
    if ver_rows:
        write_csv(res / f"04_verify_circuit__{tag}.csv", ver_rows)
        print("all |P_sim - P_analytic| < 1e-9:", all(r["abs_err"] < 1e-9 for r in ver_rows),
              "| ancillas clean:", all(abs(r["P_ancillas_all_zero"] - 1) < 1e-9 for r in ver_rows))

    # ---- Part C/D/E main table
    banner("Parts C-E - resources, iteration policies, break-even")
    # classical reference costs (means over random orderings)
    rng = np.random.default_rng(args.seed)
    table = []
    for d in range(args.dmin, args.dmax + 1):
        N, K = M ** d, count_valid(A, d, term)
        if K == 0:
            continue
        mc = model_counts(d, A, V_cx)
        # agreement of the closed-form model with the actually built circuit
        if d <= 8:
            inv, _, _ = inventory(build_one_iteration(d, A, term))
            inv_model = {c: n for c, n in mc["mcx_inventory"].items()}
            # model merges equal control-counts; circuit inventory does the same
            tof_circ = sum(tof_of_mcx(c) * n for c, n in inv.items())
            assert tof_circ == mc["toffoli"], (d, tof_circ, mc["toffoli"], inv, inv_model)
        row = {"d": d, "N": N, "K": K, "flag_mode": mc["flag_mode"], "pairs_per_flag": mc["pairs_used_per_flag"]}
        r_m, r_o = grover_r_manuscript(N, K), grover_r_opt(N, K)[0]
        r90, r99 = grover_r_for_target(N, K, 0.9), grover_r_for_target(N, K, 0.99)
        row.update({"r_manuscript": r_m, "P_r_manuscript": grover_P(r_m, N, K),
                    "r_opt": r_o, "P_r_opt": grover_P(r_o, N, K), "r_P>=0.9": r90, "r_P>=0.99": r99})
        # expected iterations until success when K IS supplied (repeat attempts)
        row["E_iterations_K_known_repeat"] = r_o / grover_P(r_o, N, K)
        it_bbht, att_bbht = bbht_expected(N, K, trials=5000, seed=args.seed + d)
        row["E_iterations_K_unknown_BBHT"] = it_bbht
        row["E_attempts_K_unknown_BBHT"] = att_bbht
        row["toffoli_per_iteration"] = mc["toffoli"]
        row["cx_per_iteration_model"] = mc["cx"]
        row["T_per_iteration_model"] = mc["T"]
        row["qubits_with_ladder_ancillas"] = mc["total_qubits_with_ladder_ancillas"]
        # total Toffoli to success (K known, repeat until success) incl. one state preparation (negligible) and
        # one classical verification per attempt (d checks, expressed separately)
        tof_total_Kknown = mc["toffoli"] * row["E_iterations_K_known_repeat"]
        tof_total_Kunknown = mc["toffoli"] * it_bbht
        row["Toffoli_total_K_known"] = tof_total_Kknown
        row["Toffoli_total_K_unknown"] = tof_total_Kunknown
        # classical references
        bt0 = np.mean([backtrack_once(A, d, term, rng, "BT0") for _ in range(args.orderings)])
        btr = np.mean([backtrack_reverse(A, d, term, rng) for _ in range(args.orderings)])
        _, dp_adj = dp_find_one(A, d, term)[0], dp_find_one(A, d, term)[2]
        row.update({"classical_BT0_mean": bt0, "classical_BTR_mean": btr, "classical_DP_adjlist": dp_adj,
                    "classical_best_find_one": min(bt0, btr, dp_adj)})
        # break-even: classical elementary checks per Toffoli at which Grover ties
        row["rho_star_vs_BT0 (classical checks / Toffoli)"] = bt0 / tof_total_Kknown
        row["rho_star_vs_BTR"] = btr / tof_total_Kknown
        row["gate_cost_ratio_needed_for_Grover_to_tie_vs_BTR (1/rho*)"] = tof_total_Kknown / btr
        # fidelity budget: per-CX error for 50% overall success
        n_cx_total = mc["cx"] * row["E_iterations_K_known_repeat"]
        row["cx_total_K_known"] = n_cx_total
        row["max_cx_error_for_50pct_fidelity"] = 1 - 0.5 ** (1 / (mc["cx"] * r_o)) if r_o > 0 else float("nan")
        # asymptotics
        row["N_over_K"] = N / K
        row["sqrtNK"] = math.sqrt(N / K)
        table.append(row)
        print(f"d={d:>2} r_opt={r_o:>3} P={row['P_r_opt']:.3f} | Toffoli/iter={mc['toffoli']:>5} total(K known)={tof_total_Kknown:>9.0f} "
              f"BBHT iters={it_bbht:>6.1f} | classical: BT0={bt0:>5.1f} BTR={btr:>5.1f} DP={dp_adj:>4} | "
              f"rho*(BTR)={row['rho_star_vs_BTR']:.4f} | max CX err={row['max_cx_error_for_50pct_fidelity']:.2e}")
    write_csv(res / f"04_grover_resources__{tag}.csv", table)

    # ---- Part C cross-check with a full Qiskit transpile
    banner("Cross-check: full Qiskit transpile (no-ancilla MCX synthesis) vs V-chain Toffoli model")
    xrows = []
    for d in args.transpile_d:
        t0 = time.time()
        cx, depth = transpiled_cx(d, A, term)
        mc = model_counts(d, A, V_cx)
        xrows.append({"d": d, "cx_transpiled_no_ancilla": cx, "depth_transpiled": depth,
                      "cx_model_vchain(6*Toffoli+V)": mc["cx"], "toffoli_model": mc["toffoli"]})
        print(f"d={d}: transpiled CX/iteration = {cx} (depth {depth}) | model with ancilla ladder = {mc['cx']} "
              f"({mc['toffoli']} Toffoli)  [{time.time()-t0:.1f}s]")
    write_csv(res / f"04_transpile_crosscheck__{tag}.csv", xrows)

    # ---- sensitivity table: total quantum cost under different quantum/classical cost ratios
    banner("Sensitivity: Grover total cost (classical-check equivalents) if one Toffoli costs c classical checks")
    sens = []
    for row in table:
        for c in (0.01, 0.1, 1, 10, 100, 1000):
            q = row["Toffoli_total_K_known"] * c
            sens.append({"d": row["d"], "classical_cost_per_Toffoli": c, "Grover_cost_in_classical_checks": q,
                         "best_classical_find_one": row["classical_best_find_one"],
                         "Grover_wins": q < row["classical_best_find_one"]})
    write_csv(res / f"04_sensitivity__{tag}.csv", sens)
    import pandas as pd
    piv = pd.DataFrame(sens).pivot(index="d", columns="classical_cost_per_Toffoli", values="Grover_wins")
    print(piv.to_string())
    print("\nWritten to", res)

    # ---- figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = [r["d"] for r in table]
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(d, [r["classical_BT0_mean"] for r in table], "o-", label="backtracking BT0")
    ax.plot(d, [r["classical_BTR_mean"] for r in table], "v-", label="reverse DFS BTR")
    ax.plot(d, [r["classical_DP_adjlist"] for r in table], "^-", label="DP table + construct")
    ax.plot(d, [r["Toffoli_total_K_known"] for r in table], "d--", label="Grover (Toffolis, K known, repeat to success)")
    ax.plot(d, [r["Toffoli_total_K_unknown"] for r in table], "x--", label="Grover (Toffolis, K unknown, BBHT)")
    ax.set_yscale("log")
    ax.set_xlabel("phrase length d")
    ax.set_ylabel("cost (classical checks | Toffoli gates)")
    ax.set_title(f"{cfg['name']}: classical checks vs Grover Toffoli count (1 Toffoli = 1 check)", fontsize=8)
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(res / f"04_fig_grover_vs_classical__{tag}.png", dpi=200)


if __name__ == "__main__":
    main()
