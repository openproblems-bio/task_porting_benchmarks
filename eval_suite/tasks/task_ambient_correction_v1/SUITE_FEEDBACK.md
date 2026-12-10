# Feedback on `eval_suite` (op_eval 0.2.0)

Suite version: `openproblems-bio/task_porting_benchmarks`, branch `feat/add-eval-suite`, commit `1a95865`.
Line numbers below refer to that commit.

## Context

We graded one finished port, `task_ambient_correction` (ambient RNA correction, Janssen et al. 2023),
in offline mode against an existing full Nextflow run. The run covers 5 datasets, 3 methods + 3 controls
and 6 metrics. The private oracle holds 120 paper values.

Command: `grade_port --smoke-results-dir <run> --full-scores-csv <csv> --no-auto-judge`. Not run: `--run-viash`,
the LLM judge, telemetry.

Result: completed, all 10 integrity gates pass, quality mean 0.375 (OP correctness 0.707,
scientific fidelity 0.418, discrepancy rigor 0.000). Parity alone was 0.836.

Most of the gap between those numbers comes from the suite assuming a task shape that this task doesn't
have: a train/test split, one result per method, methods that return every input cell, and a positive
control that is optimal on every metric. The task is unusual but valid on the platform. Below, each issue
gives what happened, where in the code, and a suggestion.

## Summary

| # | Area | Issue | Effect on this run |
|---|---|---|---|
| 1 | Parity | `paramset_name` ignored; paramsets of one method are averaged | Wrong comparison unless worked around |
| 2 | Schemas | Eval pack accepts any `root_cause_category`; discrepancy log rejects non-enum values | Crash after ~9 min |
| 3 | Runtime split audit | Requires dataset and solution to have the same cells, even with `disjoint_train_test: false` | OP correctness −1/7 |
| 4 | Control bracketing | Assumes positive control is optimal on every metric; undefined control scores can't be declared | OP correctness −1/7 |
| 5 | Static audit | `file_train.yaml` / `file_test.yaml` required for every task | OP correctness −0.05 on a sub-score |
| 6 | Method probe | Picks the wrong input file, expects output cells = input cells, perturbation can break valid methods, no GPU/timeout config | Probe 0/3 → scientific fidelity halved |
| 7 | Discrepancy rigor | One systematic, documented offset becomes 20 "unexplained majors"; score floors at 0 | Rigor 0.000 |
| 8 | Discrepancy attribution | Baseline/control methods labelled "method implementation drift"; "isolated" with 1 passing sibling | Misleading root causes |
| 9 | Known env deviations | Only listed as info rows; never used to explain matching discrepancies | No effect on scores |
| 10 | Parity tolerance | Absolute floor 0.05 regardless of metric scale | Value pass rate depends on metric units |
| 11 | Execution | Only one `ci_config` file can be passed to the grader's Nextflow run | Needed a wrapper config |
| 12 | Misc | Offline tier labelled `static_only`; ISOLATION.md cites a missing module; no per-stage timing or probe skip | Confusing |

## Details

### 1. Paramsets are averaged in parity (high)

`parity_evaluator.py:205-221` builds score rows from `dataset_id`, `normalization_id` and `method_id` only.
`_aggregate_op_rows` (`:236`) then buckets by `(dataset, metric, method)`.

Our DecontX runs with two paramsets (`resDefault_emptyFalse`, `resDefault_emptyTrue`), which the paper
reports as two methods. Without a workaround, the two are averaged into one `decontx` entry. Their
standard deviation (two different configurations, not seeds) also feeds `tol = max(0.05, 2*sd)`, which
loosens the tolerance.

Workaround we used: a derived CSV with `method_id = decontx_<paramset>`, passed as `--full-scores-csv`.

Suggestion: include `paramset_name` in the row key, e.g. `method_id/paramset_name` when it is set. Allow
`method_id_aliases` to map on that combined id. Only pool seeds/replicates, never different paramsets.

### 2. `root_cause_category` schema mismatch (bug)

`eval_pack.schema.json:365` allows any string for `known_environment_deviations[].root_cause_category`.
`discrepancy_monitor.py:586-597` copies it into the discrepancy log, whose schema
(`discrepancy_log.schema.json:47`) only allows the enum. A pack with `"environment"` passes loading and
crashes at the very end of grading: `ValueError: Discrepancy log failed schema validation`, after ~9 min.

Suggestion: use the same enum in the eval pack schema, so the error shows at load time.

### 3. Runtime split audit assumes dataset ≙ solution cells (medium)

`op_correctness.py:1154-1155` fails the audit when `dataset.obs_names != solution.obs_names`. This happens
even when the pack says `split_unit_column: null` and `disjoint_train_test: false`.

In this task the dataset is all 26,500 droplets (methods need empty droplets). The solution holds the
1,500 cells with ground truth, by design. The failed audit costs 1 of 7 OP-correctness components.

Suggestion: skip the dataset/solution cell-identity check when the pack declares no split. Or make the
expected relation configurable (equal / subset / independent).

### 4. Control bracketing (medium)

a) **Positive control assumed optimal on every metric.** Our positive control gives the true
contamination estimate. On the marker-gene metrics, real methods that over-correct score better than it:
nuc2 `expression_fraction` (lower is better): CellBender 0.002, positive control 0.396, negative control
0.491. The check fails as `method_outside_control_brackets`. That is a property of the benchmark, not a
porting error, but it is counted in OP correctness, i.e. against the port.

Suggestion: report bracketing under Entity 3 (benchmark health) only. Or allow per-metric
`bracketing_exempt_metrics` / `positive_control_not_optimal` in the pack.

b) **Undefined control scores can't be declared.** `port_verifier.py:975-981` honours
`allowed_undefined_scores` only when the method is not a positive or negative control. Our negative
control has no corrected matrix, so its marker-gene and kNN scores are undefined by design. They are
listed in the pack but still counted as `non_finite_score` failures.

Suggestion: honour declared pairs for controls too (record them, don't fail).

### 5. Required API files (low)

`op_correctness.py:45-55` requires `file_train.yaml` and `file_test.yaml` for every task. Tasks without a
split (input/solution layout) lose points: "Missing src/api/ contracts".

Suggestion: derive the required file list from the component APIs actually present (`comp_method.yaml`
arguments), or from the pack.

### 6. Method sanity probe (high, scientific fidelity drops from 0.836 to 0.418)

All three methods failed for reasons unrelated to the port:

- **Wrong input file.** `reference_oracle.py:1154-1156` looks for `dataset.anndata.zarr` before
  `input.anndata.zarr`. The method is then run on the common dataset instead of its declared input. The
  method's `--input` argument (`file_input.yaml`) should decide which file is used.
- **Output cells = input cells assumed.** DecontX returns only the called cells (`is_cell`), not all
  droplets, so it fails with "Output obs_names/var_names mismatch against probe input". The prediction
  API (`file_prediction.yaml`) defines what the output must contain; check against that instead.
- **Perturbation can make valid methods crash.** SoupX ran on the original input but failed on the
  perturbed copy: `autoEstCont` → `quantile(...)`: "missing values and NaN's not allowed".
  `_perturb_existing_anndata` (`reference_oracle.py:90-118`) does three things to integer layers:
  - densifies them (`toarray()`)
  - shuffles the rows, so counts no longer match `obs` (here `is_cell` and the cluster labels)
  - adds 0–2 to every entry, so every empty droplet gets counts in every gene

  For a droplet-level task that is no longer valid input. Suggestions:
  - keep sparsity: perturb only non-zero entries, or subsample counts
  - shuffle `obs` together with the rows, or don't shuffle at all
  - count a crash on the perturbed copy as "sensitive to the input" rather than a fail
- **No GPU / fixed timeout.** CellBender timed out after the fixed 240 s (`reference_oracle.py:1102`). The
  probe calls `target/executable/...` directly, without the GPU option that our Nextflow config adds.
  Suggestion: make the timeout and extra docker run options configurable in the pack, and/or let a method
  be marked `probe: skip` with a reason.

With 0/3 the probe makes up half of the scientific-fidelity score. A probe that can't run a method should
report `inconclusive` and be left out of the mean, rather than count as `failed`.

### 7. Discrepancy rigor floors at zero (high)

`discrepancy_monitor.py:897-899`: `rigor = 0.5*accounting_rate + 0.5*attributed_rate − 0.15*unexplained_major`.
Five unexplained majors are enough for 0. Our run: base 0.60, 25 unexplained majors, score 0.000.

20 of the 25 are one systematic, documented effect. The port rebuilt the kNN reference (the original had
stale genes and cells), so `knn_overlap` is ~+15–30 points higher for every method on every dataset.
`DEVIATIONS.md` (A14) says absolute values aren't comparable, only rankings. The suite reports one row per
dataset × method, all as `UNEXPLAINED`.

Also, `unexplained_major` (`:613-618`) counts a row when it is `UNEXPLAINED` **or** undocumented. Even a
documented row stays an unexplained major, so documenting a deviation can't change the score.

Suggestions:
- Collapse a shared offset on one metric across all methods/datasets into one discrepancy (e.g.
  `METRIC_IMPLEMENTATION_DRIFT` when the shift has the same sign across methods and ranks are kept).
- Let a matching DEVIATIONS entry move a row out of "unexplained".
- Scale the penalty by the number of compared entries, not a fixed 0.15 per row.

Related: DEVIATIONS matching (`:633-661`) looks for the exact `method_id` / `metric_id` in the file text.
Derived ids like `decontx_resDefault_emptyFalse` never match, so rows end up undocumented. Matching on
the base method id or a declared alias would fix it.

### 8. Root-cause labels (low)

- `detect_isolated_method_drift` (`discrepancy_monitor.py:440-465`) tags `no_correction` (the untouched
  raw counts) as `METHOD_IMPLEMENTATION_DRIFT`. A baseline with no method code can only differ through
  data or metric. If a control/baseline drifts, attribute to metric/dataset instead.
- "Isolated" is used when 4 of 5 methods fail and 1 passes (e.g. rep1 `lfc`). It should require that most
  siblings pass.

### 9. Known environment deviations don't explain anything (low)

`discrepancy_monitor.py:586-597` adds each entry as one `info` row and uses only `affected_metrics[0]`.
They are never matched against parity discrepancies. Our CellBender GPU/torch deviation, declared with all
affected metrics, leaves the CellBender rows unchanged. Suggestion: add `affected_methods` and use both
lists to attribute matching discrepancies.

### 10. Absolute tolerance floor (low)

`parity_evaluator.py:337`: `abs_tol_floor = 0.05` for every metric. That is strict for a 0–100 metric
(`knn_overlap`) and very loose for a 0–0.05 one (`expression_fraction`). Suggestion: a per-metric floor
in the pack, or a relative floor (e.g. 5% of the paper's range for that metric).

### 11. One Nextflow config only (low)

`op_correctness.py:2207` passes a single `ci_config` with `-c`. Tasks that need a local GPU label next to
`labels_ci.config` need a wrapper file. Absolute paths work only because `repo_dir / "/abs"` resolves to
`/abs`. Suggestion: accept a list (`ci_configs`) and document absolute paths.

### 12. Smaller points

- Offline grading reports `Execution Tier: static_only` (`op_correctness.py:2300`) although real results
  were graded. Something like `offline_results` would be clearer.
- `ISOLATION.md` references `op_eval/runner/adapters.py`, which is not in the package.
- Offline grading of this task took ~9 min, most likely the method probe. Densifying a
  26,500 × 32,285 integer matrix per layer is ~6.8 GB each, plus one 240 s timeout and the method runs.
  We didn't time the stages. A `--skip-method-probe` flag and per-stage wall times in
  `eval_result.json` would help.

## What worked well

- One CLI, schema-validated outputs, readable `eval_summary.md`. Every scalar has its formula in
  `eval_result.json`, which made all of the above traceable.
- Splitting integrity gates from quality scores, and the judge from the deterministic scores.
- Reading the platform's own `report/quality_control.json`. It found a real point for us: two
  paramsets of one method give more results than the platform QC expects.
- The oracle isolation checks: separate oracle root, `realpath` checks, a forbidden-segment scan.
