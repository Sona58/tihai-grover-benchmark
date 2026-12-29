# Provenance of the frozen results

These files are the outputs used for the tables and figures of the associated article. They are committed so that every
number in the article can be traced to a file, and so that a fresh run can be compared against them.

| Folder | Produced by | Environment |
|---|---|---|
| `authors_windows11/` and `logs/` | scripts 00-04 (`run_all.bat`) | Windows 11 (10.0.26300), Intel64 Family 6 Model 142, 8 logical cores, 7.8 GB RAM, Python 3.15.2, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, Matplotlib 3.11.2, NetworkX 3.7, Qiskit 2.6.3, Qiskit Aer 0.18.4 (see `authors_windows11/env_report.json`) |
| `sandbox_linux/` | scripts 07 and 08 | Linux container, Ubuntu 24.04.5, Python 3.12.3, NumPy 2.5.4, pandas 3.0.6, SciPy 1.18.1, Qiskit 2.6.3, Qiskit Aer 0.18.4, python-sat 1.9.dev27 |

Scripts 07 and 08 were first run in the Linux container; **replace `sandbox_linux/` with your own run before the release** (see
`docs/RELEASE_CHECKLIST.md`). The deterministic columns (solution counts, Grover iteration counts and costs, melody and affine tables)
were verified to be identical across the two platforms; wall-clock timings differ, and the CDCL columns may differ slightly with the
solver version.

Verified reproducibility: re-running scripts 03, 04 and 08 from this repository layout on Linux reproduced the Windows results
(03, 04) and the Linux results (08) exactly, apart from wall-clock timings and floating-point noise below 1e-13.

Not included: the result of an optional MPS timing test (script 06) that was run with a placeholder configuration that is not
part of this repository, and is not used in the article.

Checksums: see `../MANIFEST.csv` (regenerate with `python scripts/make_manifest.py`).
