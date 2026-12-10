# Eval pack: `task_ambient_correction` v1 (Janssen et al. 2023)

This is the eval pack for a finished port of the ambient RNA correction benchmark
(doi 10.1186/s13059-023-02978-x) to OpenProblems v2. We used it for the first grading of a real port with this suite.
**Feedback on the suite: [`SUITE_FEEDBACK.md`](SUITE_FEEDBACK.md)** (12 issues, each with a suggested fix).

| File | What |
|---|---|
| `eval_pack.yaml` | Eval Pack (`op_eval.eval_pack.v2`) |
| `build_oracle.py` | Builds the private oracle `reported_results.json` (120 paper values) and a paramset-aware score table. The table works around issue 1 in the feedback |
| `grade_offline.sh` | Offline grading of an existing full run: `build_oracle.py`, then `grade_port --smoke-results-dir … --full-scores-csv … --no-auto-judge` |
| `grader_labels.config` | One Nextflow config combining the platform CI labels and a local GPU label (issue 11) |

**Not included:**
- The oracle. Following `ISOLATION.md`, rebuild it with `build_oracle.py` from the paper's
  `Analysis/files/benchmark_metrics.RDS`, as extracted by the porter's reproduction step.
- The graded results.

**Paths:** they assume the porter's folder layout, with this folder copied to `<bench>/evaluation/op_eval/`:
- `<bench>/code/task_ambient_correction`: the task repo. It is not public yet; the platform PR is pending.
- `<bench>/external/scRNA-seq_Contamination` @ `607ad19`: the original code.
- `<bench>/evaluation/reproduction_v1/`: the paper table.
- `<bench>/eval_suite`: this suite with its venv (or set `EVAL_SUITE`).

**Result of the offline grading** (suite @ `1a95865`; 5 datasets, 3 methods + 3 controls, 6 metrics):
- Completed, all 10 integrity gates pass.
- Quality mean 0.375: OP correctness 0.707, scientific fidelity 0.418, discrepancy rigor 0.000.
- Parity alone: 0.836.

Most of the gap comes from task-shape assumptions in the suite; see the feedback.
