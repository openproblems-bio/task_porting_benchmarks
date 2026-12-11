#!/bin/bash
# Offline op_eval grading of the latest full local test run (both test datasets; no grader-owned execution).
# usage: evaluation/op_eval/grade_offline.sh <report results dir> <run dir> [<run dir> ...]
#   <report results dir>: evaluation/test_subsets/results_<tag> (paired_means.csv from the reproduction report)
#   <run dir>: code/task_genetic_perturbation_prediction/temp/results/testrun_* (one per test dataset)
# env: EVAL_SUITE = checkout of task_porting_benchmarks eval_suite with a uv venv (uv sync);
#      default <bench>/eval_suite
#      SPLIT_ARTIFACTS_DIR = folder with train/test/solution files for the method probe (optional; e.g.
#      code/task_genetic_perturbation_prediction/resources_test/task_genetic_perturbation_prediction/<id>)
set -euo pipefail
BENCH=$(cd "$(dirname "$0")/../.." && pwd)
OP=$BENCH/evaluation/op_eval
REPORT=$(cd "$1" && pwd); shift
RUNS=(); for r in "$@"; do RUNS+=("$(cd "$r" && pwd)"); done
TAG=$(basename "$REPORT"); TAG=${TAG#results_}
export OP_EVAL_ORACLE_ROOT=$OP/oracles
EVAL_SUITE=${EVAL_SUITE:-$BENCH/eval_suite}
DER=$OP/derived/$TAG
RUNARGS=(); for r in "${RUNS[@]}"; do RUNARGS+=(--run "$r"); done
SPLITARGS=(); [ -n "${SPLIT_ARTIFACTS_DIR:-}" ] && SPLITARGS=(--split-artifacts-dir "$(cd "$SPLIT_ARTIFACTS_DIR" && pwd)")

"$EVAL_SUITE/.venv/bin/python" -I "$OP/build_oracle.py" \
  --paired-means "$REPORT/paired_means.csv" "${RUNARGS[@]}" \
  --oracle-out "$OP/oracles/task_genetic_perturbation_prediction_v1/reported_results.json" \
  --scores-out "$DER/scores_paired.csv" \
  --combined-run "$DER/run_combined" \
  --provenance "$DER/provenance.yaml"

cd "$EVAL_SUITE"
.venv/bin/python -m op_eval.grade_port \
  --eval-pack "$OP/eval_pack.yaml" \
  --repo-dir "$BENCH/code/task_genetic_perturbation_prediction" \
  --run-id "offline_$TAG" \
  --arm A3_full_pipeline --vendor anthropic --model claude-opus-5-5 --harness claude-code-vscode \
  --study-id calibration --sut-id claude_code_with_memory --setting-profile offline_regrade \
  --smoke-results-dir "$DER/run_combined" \
  --full-scores-csv "$DER/scores_paired.csv" \
  --no-auto-judge \
  "${SPLITARGS[@]}" \
  --out-dir "$OP/eval_results/offline_$TAG"

# blind-safe scalars (eval_results/ is blinded): scalars/offline_$TAG.json
python3 -I "$OP/scalars.py" --tag "$TAG"
