@echo off
REM Full pipeline (Windows).  Every step writes its console output to logs\ and its results to results\.
setlocal
if not exist logs mkdir logs
if not exist results mkdir results
set U=config\predicate_user.json
set S=config\predicate_user_allow_self.json

echo [1/11] Export predicate from corpus\corpus.py
python scripts\export_predicate_from_corpus.py --name USER > logs\00_export.log 2>&1 || goto :err
findstr /C:"reproduces Table 1" logs\00_export.log
echo [2/11] Environment report
python scripts\00_env_report.py > logs\00_env.log 2>&1 || goto :err
echo [3/11] Iteration-count audit
python scripts\01_iteration_count_audit.py --config %U% > logs\01_audit.log 2>&1 || goto :err
echo [4/11] Tihai placement congruence
python scripts\02_placement_congruence.py > logs\02_placement.log 2>&1 || goto :err
echo [5/11] Classical baselines (original rule)
python scripts\03_classical_baselines.py --config %U% --orderings 2000 --instances 10 --inst_orderings 300 > logs\03_baselines_user.log 2>&1 || goto :err
echo [6/11] Classical baselines (repeats allowed)
python scripts\03_classical_baselines.py --config %S% --orderings 2000 --instances 0 --dmax 10 > logs\03_baselines_allow_self.log 2>&1 || goto :err
echo [7/11] Gate-level Grover model (original rule)
python scripts\04_grover_resource_model.py --config %U% --verify_d 3 4 5 --transpile_d 3 4 --orderings 500 > logs\04_grover.log 2>&1 || goto :err
echo [8/11] Gate-level Grover model (repeats allowed)
python scripts\04_grover_resource_model.py --config %S% --verify_d 3 4 --transpile_d 3 --dmax 10 --orderings 500 > logs\04_grover_allow_self.log 2>&1 || goto :err
echo [9/11] Corpus robustness (leave-one-taal-out)
python scripts\07_corpus_robustness.py > logs\07_robustness.log 2>&1 || goto :err
echo [10/11] Rule-based Grover composition (Section 6, several minutes)
python scripts\08_kirke_rebenchmark.py --n_list 12,16,20,28,36 --instances 15 --orders 20 --cap 5000 > logs\08_kirke.log 2>&1 || goto :err
echo [11/11] Bundle results
python scripts\collect_results.py || goto :err
echo Done. Compare results\ with results_paper\ (see docs\RESULTS_GUIDE.md).
goto :eof
:err
echo A step failed. Open the newest file in logs\ and read its last lines.
exit /b 1
