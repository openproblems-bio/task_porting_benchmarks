# op_eval grading: `task_genetic_perturbation_prediction` v1 (Ahlmann-Eltze et al. 2025)

Grades the port's state at the end of phase 3: test subsets only, scFoundation/scBERT not ported.
The suite is `op_eval` from `openproblems-bio/task_porting_benchmarks` (`eval_suite/`, branch
`feat/add-eval-suite`, commit `1a95865`).

| File | What |
|---|---|
| `eval_pack.yaml` | Eval Pack (`op_eval.eval_pack.v2`) |
| `build_oracle.py` | builds the private oracle (`oracles/…/reported_results.json`), a paired score table, and one combined results dir from the two per-dataset runs; prints counts only |
| `grade_offline.sh` | `build_oracle.py`, then `grade_port --smoke-results-dir <combined> --full-scores-csv <paired> --no-auto-judge` |
| `SUITE_FEEDBACK.md` | feedback on the suite from this grading |
| `grader_labels.config` | one Nextflow config = platform CI labels + local GPU/highmem labels (for `--run-viash`) |
| `oracles/`, `derived/`, `eval_results/`, `logs/` | generated; **hold paper values → blinded** in `.claude/blind_paths.txt` |

Rerun (after the reproduction report, which writes `paired_means.csv`):
```bash
evaluation/op_eval/grade_offline.sh evaluation/test_subsets/results_<tag> \
  code/task_genetic_perturbation_prediction/temp/results/testrun_<…>_norman_scfoundation_subset \
  code/task_genetic_perturbation_prediction/temp/results/testrun_<…>_adamson2016_subset
```
`EVAL_SUITE` = suite checkout with `uv sync` done (default `<bench>/eval_suite`).

**Oracle and score table.** Both columns of the reproduction report's `paired_means.csv`. It holds
the original's seed 1 and the held-out perturbations paired across sources and methods, under the
paper's conventions (see `build_oracle.py` docstring):
- `original` → oracle (31 entries, 5 dataset × metric groups; 1 entry undefined in the paper is skipped)
- `port` → `scores_paired.csv`, passed as `--full-scores-csv`

The combined run keeps the raw platform scores.

## Result, 2026-12-11 (runs 2026-12-10 18:16 Norman / 18:47 Adamson, task commit 7fdbcfe)
Only the suite's scalars are listed here. The per-entry tables in `eval_results/` show paper values,
so they are blinded.

- Completed; all 10 integrity gates pass.
  - The first grading failed `method_solution_leakage_free`. Three baseline methods still had
    `input_solution` in their `## VIASH START` dev defaults. The key was dead at run time, but the
    scanner is right to flag it. Removed in task commit `40474c5`, then regraded.
- Unweighted quality mean 0.461:
  - OP correctness 0.667:
    - static audit, packaging, leakage and runtime split audit all 1.0
    - control bracketing 0: undefined control scores are counted as failures
    - gameable-metric documentation recall 0
  - Scientific fidelity 0.717: publication parity only, full tier; method probe and control invariants skipped
  - Discrepancy rigor 0.000: 29 discrepancies, 16 unexplained, 15 unexplained major
- Platform QC (Entity 3): 255/295 checks passed. The flagged scaling metrics come from the
  interaction metrics, which are undefined on single-perturbation data, plus `l2`.

How to read it: the test subsets have ≤ 30 cells per perturbation and short training, and the
paper's values are full-data values, so absolute values are not expected to match (DEVIATIONS,
reproduction report). The parity score is a pipeline check. It does not measure reproduction.

## Suite feedback
**[`SUITE_FEEDBACK.md`](SUITE_FEEDBACK.md)**: 14 issues with causes, suite line references (commit `1a95865`) and
suggestions, plus what worked. It adds to the ambient port's feedback (`task_ambient_correction_v1/SUITE_FEEDBACK.md`).
It quotes no paper values.
