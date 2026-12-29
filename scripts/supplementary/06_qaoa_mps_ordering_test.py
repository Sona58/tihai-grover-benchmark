"""Empirical MPS test: does qubit ordering decide whether a p=1 QAOA energy evaluation 'times out'?

For one (k, s) instance this script builds the p=1 QAOA circuit
      |+>^n  ->  prod exp(-i gamma J_uv Z_u Z_v) prod exp(-i gamma h_u Z_u)  ->  prod exp(-i beta X_u)
and evaluates <C> with Qiskit Aer's matrix-product-state simulator, once per qubit ordering, each in a SEPARATE PROCESS
with a wall-clock limit.  The result is compared with the closed-form value of script 05.

  segment_major  : qubit = (segment, position, symbol)   -> long-range ZZ links between segments (probably the old layout)
  position_major : qubit = (position, segment, symbol)   -> interactions are short-ranged along the 1-D chain
  rcm            : reverse Cuthill-McKee ordering of the interaction graph

Usage:  python 06_qaoa_mps_ordering_test.py --k 2 --s 4 --timeout 300
        python 06_qaoa_mps_ordering_test.py --k 2 --s 2 --timeout 60     (fast self-test, n = 20)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from tb_common import cfg_tag, load_cfg, ensure_results, write_csv, banner, CONFIG


def load_q05():
    import importlib.util
    spec = importlib.util.spec_from_file_location("q05", os.path.join(os.path.dirname(__file__),
                                                  "05_qaoa_encoding_and_analytic.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def worker(args):
    from qiskit import QuantumCircuit, transpile
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer import AerSimulator
    q05 = load_q05()
    cfg = load_cfg(args.config)
    inc = ("unique", "match", "sam", "khali", "trans")
    h, J, const = q05.build_ising(args.k, args.s, cfg, args.enc, inc)   # segment-major labels
    n = len(h)
    orders = q05.orderings_for(args.k, args.s, cfg["_M"], q05.adjacency(J))
    perm = orders[args.ordering]          # perm[pos] = logical qubit placed at physical position pos
    pos_of = {q: p for p, q in enumerate(perm)}
    g, b = args.gamma, args.beta
    qc = QuantumCircuit(n)
    qc.h(range(n))
    U, V = np.nonzero(np.triu(J, 1))
    for u, v in zip(U, V):
        qc.rzz(2 * g * J[u, v], pos_of[u], pos_of[v])
    for u in range(n):
        if h[u] != 0:
            qc.rz(2 * g * h[u], pos_of[u])
    qc.rx(2 * b, range(n))
    # observable C - const as SparsePauliOp (little-endian strings: qubit 0 is the rightmost character)
    terms = []
    for u in range(n):
        if h[u] != 0:
            st = ["I"] * n
            st[n - 1 - pos_of[u]] = "Z"
            terms.append(("".join(st), h[u]))
    for u, v in zip(U, V):
        st = ["I"] * n
        st[n - 1 - pos_of[u]] = "Z"
        st[n - 1 - pos_of[v]] = "Z"
        terms.append(("".join(st), J[u, v]))
    obs = SparsePauliOp.from_list(terms)
    qc.save_expectation_value(obs, list(range(n)))
    sim = AerSimulator(method="matrix_product_state")
    t0 = time.time()
    tqc = transpile(qc, sim, optimization_level=0)
    r = sim.run(tqc).result()
    ev = float(r.data(0)["expectation_value"]) + const
    out = {"ordering": args.ordering, "n": n, "seconds": time.time() - t0, "energy_mps": ev,
           "energy_closed_form": q05.qaoa_p1_energy(h, J, const, g, b)}
    print("RESULT_JSON " + json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(CONFIG / "predicate_user.json"))
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--s", type=int, default=4)
    ap.add_argument("--enc", default="all_pairs")
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--beta", type=float, default=0.4)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--orderings", nargs="*", default=["position_major", "rcm", "segment_major"])
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--ordering", default="position_major")
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return

    res = ensure_results()
    banner(f"Aer MPS, p=1 energy, k={args.k} s={args.s} enc={args.enc}, timeout {args.timeout}s per ordering")
    rows = []
    for o in args.orderings:
        cmd = [sys.executable, os.path.abspath(__file__), "--worker", "--config", args.config, "--k", str(args.k),
               "--s", str(args.s), "--enc", args.enc, "--gamma", str(args.gamma), "--beta", str(args.beta),
               "--ordering", o]
        t0 = time.time()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT_JSON")]
            if line:
                d = json.loads(line[0][len("RESULT_JSON "):])
                d["status"] = "completed"
                d["abs_diff_vs_closed_form"] = abs(d["energy_mps"] - d["energy_closed_form"])
            else:
                d = {"ordering": o, "status": "error", "stderr_tail": p.stderr[-300:]}
        except subprocess.TimeoutExpired:
            d = {"ordering": o, "status": f"TIMEOUT after {args.timeout}s", "seconds": time.time() - t0}
        d.update({"k": args.k, "s": args.s, "encoding": args.enc})
        rows.append(d)
        print(d)
    write_csv(res / f"06_mps_ordering_k{args.k}_s{args.s}_{args.enc}__{cfg_tag(args.config)}.csv", rows)


if __name__ == "__main__":
    main()
