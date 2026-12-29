# Results guide

All frozen files are in `results_paper/` (see `PROVENANCE.md` there). File names carry a tag derived from the predicate
configuration: **`USER_original_rule`** = corpus-observed transitions with no immediate repeat (`config/predicate_user.json`);
**`USER_allow_self`** = corpus-observed repeats allowed (`config/predicate_user_allow_self.json`).

## Tihai predicate (scripts 00-04, 07)

| File | Script | Contents |
|---|---|---|
| `00_corpus_audit.csv` | exporter | Declared beats vs theka entries, adjacent repeats, bols outside the five-symbol vocabulary |
| `01_audit__*.csv` | 01 | N, K (DP and brute force), Grover success at the rounded textbook rule (`r_manuscript_rule`, `P_at_r_manuscript`) and at the success-optimal count (`r_opt`, `P_at_r_opt`). The `reported_*` columns hold values from an earlier internal draft and are kept for audit only |
| `02_placement_all.csv`, `02_placement_summary.csv` | 02 | Solvability of the placement congruence per taal, k in {3, 9}, convention (`E_ends_on_sam`, `B_completes_at_boundary`) and start beat; blocked start beats for a gapless Tihai |
| `03_baselines_main__*.csv` | 03 | Per phrase length d: N, K, random sampling, BT0/BT1/BTO forward backtracking, BTR reverse construction (mean, 95% bootstrap CI, max), DP costs, Grover proxy |
| `03_baselines_instances__*.csv`, `..._summary__*.csv` | 03 | 40 random transition graphs: per-instance and aggregated costs |
| `04_grover_resources__*.csv` | 04 | Per d: success-optimal r, Toffoli/CX/T per iteration, qubits, expected iterations (K known and BBHT), total Toffolis, classical references, break-even ratio, error budget |
| `04_verify_circuit__*.csv` | 04 | Exact simulation of the compiled circuit vs analytic success probability; ancilla cleanliness |
| `04_transpile_crosscheck__*.csv` | 04 | Full Qiskit compilation (ancilla-free) vs the Toffoli-ladder model |
| `04_sensitivity__*.csv` | 04 | Grover cost if one Toffoli costs 0.01 ... 1000 classical checks |
| `env_report.json` | 00 | Hardware and package versions of the run |
| `sandbox_linux/07_corpus_robustness.csv` | 07 | Leave-one-taal-out variants: allowed pairs, K(d), r, Toffolis, reverse-construction cost, break-even factors for d = 4, 8, 12 |

Derived quantities: the **break-even factor** is beta_d = (expected Grover Toffoli gates) / (mean checks of reverse construction);
it is computed from `04_grover_resources__*.csv` (`Toffoli_total_K_known`) and `03_baselines_main__*.csv` (`BTR_mean`).

## Rule-based composition (script 08; `sandbox_linux/`)

| File | Contents |
|---|---|
| `08_qgmuse_rule.csv` | The three-variable qgMuse rule: analytic and simulated success probability for 1 and 2 iterations; gate counts |
| `08_eq8.csv` | The 12-input Boolean equation under two operator-precedence readings: solution count, density, Grover optimum |
| `08_random_rule_systems.csv`, `..._summary.csv` | Random rule systems (families D, C1, C2): exact K, Grover oracle calls and Toffolis, naive backtracking nodes, CDCL decisions/conflicts/propagations/time, break-even factor |
| `08_melody_dp.csv` | Melody-level registral-direction rule on 15 white notes: exact K by DP, Grover oracle calls, classical forward-construction checks |
| `08_affine.csv` | Random affine systems over GF(2): rank, Gaussian-elimination cost, Grover iterations |
| `08_console_log.txt` | Console output of the run (includes the count of instances skipped because K > cap) |

## Supplementary (`results_supplementary/`)

Outputs of `scripts/supplementary/05_*.py` (closed-form p=1 QAOA energy, Pauli-term counts, small-instance quality). Not used in the article.

## Integrity

`MANIFEST.csv` lists the SHA-256 of every frozen file. After replacing any file, run `python scripts/make_manifest.py`.
