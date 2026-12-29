# Supplementary scripts (not used in the article)

| Script | Purpose |
|---|---|
| `05_qaoa_encoding_and_analytic.py` | Reconstructs the QUBO/Ising Hamiltonian of a segment-matching formulation, compares all-pairs, chain and star encodings, and evaluates the single-layer (p=1) QAOA energy in closed form (validated against exact statevector simulation, error about 1e-13). Cost is polynomial in the number of qubits. |
| `06_qaoa_mps_ordering_test.py` | Times Qiskit Aer's matrix-product-state simulator on the same circuit under three qubit orderings (each run in a separate process with a time limit). |

Run from the repository root, for example `python scripts/supplementary/05_qaoa_encoding_and_analytic.py --quality --quality_pmax 1`.
Frozen outputs of script 05 are in `results_supplementary/`. Script 06 is a timing experiment and is machine dependent.
