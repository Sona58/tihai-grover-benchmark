#!/usr/bin/env bash
# Full pipeline (Linux/macOS).  Every step writes its console output to logs/ and its results to results/.
# Windows users: run_all.bat does the same.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs results
U=config/predicate_user.json
S=config/predicate_user_allow_self.json
PY=${PYTHON:-python3}

echo "[1/11] Export predicate from corpus/corpus.py";       $PY scripts/export_predicate_from_corpus.py --name USER > logs/00_export.log 2>&1
grep "reproduces Table 1" logs/00_export.log || true
echo "[2/11] Environment report";                          $PY scripts/00_env_report.py > logs/00_env.log 2>&1
echo "[3/11] Iteration-count audit";                       $PY scripts/01_iteration_count_audit.py --config $U > logs/01_audit.log 2>&1
echo "[4/11] Tihai placement congruence";                  $PY scripts/02_placement_congruence.py > logs/02_placement.log 2>&1
echo "[5/11] Classical baselines (original rule)";         $PY scripts/03_classical_baselines.py --config $U --orderings 2000 --instances 10 --inst_orderings 300 > logs/03_baselines_user.log 2>&1
echo "[6/11] Classical baselines (repeats allowed)";       $PY scripts/03_classical_baselines.py --config $S --orderings 2000 --instances 0 --dmax 10 > logs/03_baselines_allow_self.log 2>&1
echo "[7/11] Gate-level Grover model (original rule)";     $PY scripts/04_grover_resource_model.py --config $U --verify_d 3 4 5 --transpile_d 3 4 --orderings 500 > logs/04_grover.log 2>&1
echo "[8/11] Gate-level Grover model (repeats allowed)";   $PY scripts/04_grover_resource_model.py --config $S --verify_d 3 4 --transpile_d 3 --dmax 10 --orderings 500 > logs/04_grover_allow_self.log 2>&1
echo "[9/11] Corpus robustness (leave-one-taal-out)";      $PY scripts/07_corpus_robustness.py > logs/07_robustness.log 2>&1
echo "[10/11] Rule-based Grover composition (Section 6; several minutes)"
$PY scripts/08_kirke_rebenchmark.py --n_list 12,16,20,28,36 --instances 15 --orders 20 --cap 5000 > logs/08_kirke.log 2>&1
echo "[11/11] Bundle results";                             $PY scripts/collect_results.py
echo "Done. Compare results/ with results_paper/ (see docs/RESULTS_GUIDE.md)."
