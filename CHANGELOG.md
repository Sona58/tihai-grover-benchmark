# Changelog

## [1.0.0] - 2026-12-29
First public release, accompanying the article (see CITATION.cff).

- Tihai content predicate exported from `corpus/corpus.py`; exhaustive check of the placement congruence.
- Classical baselines (random sampling, forward backtracking, reverse construction, dynamic programming) with bootstrap CIs.
- Gate-level Grover circuit (oracle with uncomputation, diffusion, state preparation), exact-simulation check, resource counts, break-even and error-budget analysis.
- Corpus leave-one-taal-out robustness (script 07).
- Re-benchmark of rule-based Grover composition: qgMuse rule, a 12-input Boolean equation, random rule systems against a CDCL solver, melody-level rule, affine systems (script 08).
- Frozen results used in the article in `results_paper/`, with SHA-256 manifest.
- Supplementary QAOA scripts (closed-form p=1 energy) in `scripts/supplementary/`; not used in the article.
