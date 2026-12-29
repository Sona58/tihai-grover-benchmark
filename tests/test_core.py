"""Fast invariant tests (a few seconds).  Run with:  pytest -q

They check the facts the paper rests on, independently of the stored results:
predicate counts, Grover iteration rules, the placement criterion, the gate-level circuit against the analytic success
probability, the closed-form resource model against the built circuit, and the Section 6 helpers.
Tests that need Qiskit or PySAT are skipped when those packages are not installed.
"""
import importlib.util
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from tb_common import (count_valid, enumerate_valid, grover_P, grover_r_manuscript, grover_r_opt, load_cfg)  # noqa: E402
from tb_classical import backtrack_reverse  # noqa: E402


def load_script(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CFG = load_cfg(ROOT / "config" / "predicate_user.json")
A, TERM = CFG["_A"], CFG["_terminal"]


# ------------------------------------------------------------------------------------------ predicate
def test_predicate_structure_and_counts():
    assert int(A.sum()) == 15
    assert (A.sum(axis=0) == 3).all(), "every symbol must have exactly three allowed predecessors"
    for d in range(3, 9):
        assert count_valid(A, d, TERM) == 3 ** (d - 1)
    for d in range(3, 6):
        assert enumerate_valid(A, d, TERM) == 3 ** (d - 1)


def test_reverse_construction_cost_is_1p5_per_position():
    rng = np.random.default_rng(1)
    for d in (4, 8):
        mean = np.mean([backtrack_reverse(A, d, TERM, rng) for _ in range(3000)])
        assert abs(mean - 1.5 * (d - 1)) < 0.2


# ------------------------------------------------------------------------------------------ Grover rules
def test_rounded_rule_is_not_success_optimal_at_d4():
    N, K = 5 ** 4, 3 ** 3
    assert grover_r_manuscript(N, K) == 4
    assert grover_r_opt(N, K)[0] == 3
    assert grover_P(4, N, K) == pytest.approx(0.905, abs=1e-3)
    assert grover_P(3, N, K) == pytest.approx(0.989, abs=1e-3)


# ------------------------------------------------------------------------------------------ placement
def test_placement_criterion_matches_simulation():
    m = load_script("p02", "scripts/02_placement_congruence.py")
    for taal, C in m.TAALS.items():
        for k in (3, 9):
            for conv in m.CONV:
                for p in range(C):
                    sim = len(m.brute_solutions(p, 0, k, C, conv)) > 0
                    assert sim == m.closed_form_solvable(p, k, C, conv), (taal, k, conv, p)


# ------------------------------------------------------------------------------------------ circuit
def test_grover_circuit_matches_analytic_probability():
    pytest.importorskip("qiskit_aer")
    g = load_script("g04", "scripts/04_grover_resource_model.py")
    rows = g.verify_by_simulation(3, A, TERM, [1, 2])
    for r in rows:
        assert r["abs_err"] < 1e-9
        assert r["P_ancillas_all_zero"] == pytest.approx(1.0, abs=1e-9)


def test_closed_form_resource_model_matches_built_circuit():
    pytest.importorskip("qiskit")
    g = load_script("g04b", "scripts/04_grover_resource_model.py")
    for d in (3, 4, 5):
        inv, _, _ = g.inventory(g.build_one_iteration(d, A, TERM))
        tof = sum(g.tof_of_mcx(c) * n for c, n in inv.items())
        assert tof == g.model_counts(d, A, 2)["toffoli"] == 188 * d - 186


# ------------------------------------------------------------------------------------------ Section 6 helpers
def test_qgmuse_rule_has_a_single_solution_and_is_affine():
    k = load_script("k08", "scripts/08_kirke_rebenchmark.py")
    sols = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1) if k.qgmuse_rule(a, b, c)]
    assert sols == [(0, 0, 0)]
    rank, ok, _ = k.gf2_eliminate([1 << 2, (1 << 1) | (1 << 2), 1 << 0], [0, 0, 0], 3)
    assert rank == 3 and ok


def test_kirke_eq8_solution_counts():
    k = load_script("k08b", "scripts/08_kirke_rebenchmark.py")
    counts = {p: sum(k.eq8(sr, p) for sr in itertools.product((0, 1), repeat=12))
              for p in ("AND_before_XOR", "XOR_before_AND")}
    assert counts == {"AND_before_XOR": 3920, "XOR_before_AND": 3856}


def test_melody_dp_matches_brute_force():
    k = load_script("k08c", "scripts/08_kirke_rebenchmark.py")
    for d in (3, 4):
        assert k.melody_count_dp(15, d) == k.melody_count_bf(15, d)


def test_affine_solution_count_is_two_to_n_minus_rank():
    k = load_script("k08d", "scripts/08_kirke_rebenchmark.py")
    rng = np.random.default_rng(3)
    n = 10
    rows = [sum(1 << int(v) for v in rng.choice(n, 3, replace=False)) for _ in range(n)]
    xs = rng.integers(0, 2, n)
    rhs = [int(sum(((r >> v) & 1) * int(xs[v]) for v in range(n)) % 2) for r in rows]
    rank, ok, _ = k.gf2_eliminate(rows, rhs, n)
    idx = np.arange(1 << n)
    sat = np.ones(1 << n, dtype=bool)
    for r, b in zip(rows, rhs):
        par = np.zeros(1 << n, dtype=np.int64)
        for v in range(n):
            if (r >> v) & 1:
                par ^= (idx >> v) & 1
        sat &= (par == b)
    assert ok and int(sat.sum()) == 2 ** (n - rank)


def test_tseitin_cdcl_enumeration_matches_exhaustive_count():
    pytest.importorskip("pysat")
    k = load_script("k08e", "scripts/08_kirke_rebenchmark.py")
    rng = np.random.default_rng(7)
    for fam in ("D", "C1", "C2"):
        f = k.make_system(rng, 12, fam)
        clauses, _ = k.tseitin(f, 12)
        assert k.count_solutions(f, 12) == k.cdcl_count(clauses, 12, 10 ** 6)
