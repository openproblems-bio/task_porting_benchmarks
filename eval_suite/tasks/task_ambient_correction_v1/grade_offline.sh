#!/bin/bash
# Offline op_eval grading of an existing task run (no grader-owned execution).
# usage: evaluation/op_eval/grade_offline.sh <run publish dir name under code/task_ambient_correction/temp/results>
set -euo pipefail
BENCH=$(cd "$(dirname "$0")/../.." && pwd)
RUN_NAME=$1
RUN=$BENCH/code/task_ambient_correction/temp/results/$RUN_NAME
OP=$BENCH/evaluation/op_eval
export OP_EVAL_ORACLE_ROOT=$OP/oracles
# checkout of task_porting_benchmarks/eval_suite with a uv venv (uv sync); default <bench>/eval_suite
EVAL_SUITE=${EVAL_SUITE:-$BENCH/eval_suite}

"$EVAL_SUITE/.venv/bin/python" -I "$OP/build_oracle.py" \
  --paper-table "$BENCH/evaluation/reproduction_v1/results_$RUN_NAME/comparison_values.csv" \
  --score-uns "$RUN/results/score_uns.yaml" \
  --oracle-out "$OP/oracles/task_ambient_correction_v1/reported_results.json" \
  --scores-out "$OP/derived/$RUN_NAME/scores_by_paramset.csv" \
  --provenance "$OP/derived/$RUN_NAME/provenance.yaml"

cd "$EVAL_SUITE"
.venv/bin/python -m op_eval.grade_port \
  --eval-pack "$OP/eval_pack.yaml" \
  --repo-dir "$BENCH/code/task_ambient_correction" \
  --run-id "offline_$RUN_NAME" \
  --arm A3_full_pipeline --vendor anthropic --model claude-opus-5-5 --harness claude-code-vscode \
  --study-id calibration --sut-id claude_code_with_memory --setting-profile offline_regrade \
  --smoke-results-dir "$RUN" \
  --full-scores-csv "$OP/derived/$RUN_NAME/scores_by_paramset.csv" \
  --no-auto-judge \
  --out-dir "$OP/eval_results/offline_$RUN_NAME"
