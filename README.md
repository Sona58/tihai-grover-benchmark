# tihai-grover-benchmark

Code, configuration and frozen results for a gate-level benchmark of **Grover search against structure-exploiting classical
algorithms** on rule-based music generation: choosing the bols of a Hindustani **Tihai** phrase, and re-examining the Boolean
composition rules of an earlier published Grover scheme (Kirke, 2019).

<!-- [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.XXXXXXX.svg)](https://doi.org/10.5281/zenodo.XXXXXXX) -->
<!-- [![tests](https://github.com/Sona58/tihai-grover-benchmark/actions/workflows/tests.yml/badge.svg)](https://github.com/Sona58/tihai-grover-benchmark/actions) -->

## What this repository shows

- The Tihai content predicate (end on the stroke *Dha*, use only corpus-observed bol-to-bol successions) is a walk in a five-vertex
  directed graph. The number of valid phrases of length *d* is exactly 3^(d-1). Reverse construction finds one with 1.5 checks per
  beat; dynamic programming counts and uniformly samples all of them in polynomial time.
- A fully specified Grover circuit (reversible oracle with uncomputation, diffusion, state preparation) is verified by exact
  simulation against the analytic success probability. It needs 791 Toffoli gates at *d* = 3 and 60,051 at *d* = 12, against 3.0 and
  16.5 classical checks. A quantum gate would have to be 263 to 3,637 times cheaper than a classical check for Grover to break even.
- Bounded-memory (regular) rules and affine (XOR) rules are solved classically in polynomial time whatever the solution density.
  For rule systems of the kind proposed for Grover-based composition, a conflict-driven SAT solver beats gate-level Grover by a factor
  that grows with the number of inputs; a naive backtracking baseline would have flattered Grover.

The results are negative by design. See `docs/RESULTS_GUIDE.md` for what every result file contains.

## Repository layout

```
corpus/                  corpus.py: nine canonical thekas and the transition-cost matrix (single source of the predicate)
config/                  predicate_user*.json: predicate exported from corpus/corpus.py (committed; regenerable)
src/                     shared code: predicate, Grover helpers, classical algorithms with operation counters
scripts/                 numbered experiment scripts 00-08 + exporter + manifest tool
scripts/supplementary/   QAOA closed-form scripts (not used in the article)
tests/                   pytest suite (a few seconds)
results_paper/           FROZEN results behind the article (authors' Windows run; Linux run for scripts 07-08) + PROVENANCE.md
results_supplementary/   frozen outputs of the supplementary scripts
results/, logs/          where new runs write (git-ignored)
docs/                    results guide, release checklist
legacy/                  earlier exploratory scripts (provenance only)
MANIFEST.csv             SHA-256 of every frozen result, configuration and corpus file
```

## Quick start

Python 3.11 or newer.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # exact versions of the authors' run: requirements-lock.txt
pytest -q                            # invariants the paper relies on (a few seconds)
bash run_all.sh                      # Windows: run_all.bat   (roughly 10-30 minutes, depending on the machine)
```

New outputs go to `results/` and `logs/`; `results_bundle.zip` collects them. To compare with the frozen results:

```bash
python - <<'EOF'
import pandas as pd
a = pd.read_csv("results/03_baselines_main__USER_original_rule.csv")
b = pd.read_csv("results_paper/authors_windows11/03_baselines_main__USER_original_rule.csv")
print(a.equals(b))
EOF
```

Expected agreement: solution counts, Grover iteration counts and gate counts, and all seeded classical costs are identical across
platforms; wall-clock timing columns differ; floating-point quantities may differ by about 1e-13; the solver columns of script 08
(`cdcl_*`) can differ with the PySAT/Glucose version.

## Scripts

| Script | Purpose |
|---|---|
| `scripts/export_predicate_from_corpus.py` | Imports `corpus/corpus.py`, writes `config/predicate_user*.json`, audits the corpus, recomputes K(d) by brute force |
| `scripts/00_env_report.py` | Hardware and package versions |
| `scripts/01_iteration_count_audit.py` | K(d) by DP and brute force; Grover success under the rounded textbook iteration rule versus the success-optimal one |
| `scripts/02_placement_congruence.py` | Beat-by-beat check of the Tihai placement congruence for nine taals under two boundary conventions |
| `scripts/03_classical_baselines.py` | Random sampling, forward backtracking, reverse construction, dynamic programming; bootstrap CIs; random-instance variation |
| `scripts/04_grover_resource_model.py` | Gate-level Grover circuit, exact-simulation check, Toffoli/CX/T counts, unknown-K search, break-even and error budget |
| `scripts/07_corpus_robustness.py` | Leave-one-taal-out rebuild of the predicate and of the comparison |
| `scripts/08_kirke_rebenchmark.py` | qgMuse rule, a 12-input Boolean equation, random rule systems vs a CDCL solver, melody-level rule, affine systems |
| `scripts/make_manifest.py` | Regenerates `MANIFEST.csv` |
| `scripts/supplementary/` | QAOA closed-form energy and MPS timing (not used in the article) |

## Data and known issues

The predicate comes from a small hand-built corpus of nine theka notations (`corpus/corpus.py`). Two entries are inconsistent with
their declared cycle lengths (Dhamar: 12 entries for 14 beats; Jhumra: 16 entries for 14 beats); several thekas contain adjacent
repeated bols although the baseline rule forbids repeats; the bol notation has not been verified against a published source. The
qualitative conclusions were tested against these issues (scripts 03 with `predicate_user_allow_self.json`, and 07), but the exact
count 3^(d-1) holds only for the full corpus. Details: `corpus/README.md`.

`results_paper/sandbox_linux/` holds the outputs of scripts 07 and 08 from a Linux container; see `results_paper/PROVENANCE.md`.

## Citation

Please cite the article (see `CITATION.cff`) and, for the code and data, the Zenodo record of the release you use.

## License

MIT (see `LICENSE`). The corpus notation in `corpus/corpus.py` is part of the repository under the same license.
