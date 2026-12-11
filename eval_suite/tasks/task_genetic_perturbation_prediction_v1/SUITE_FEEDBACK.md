# Feedback on `eval_suite` (op_eval 0.2.0) from a second port: `task_genetic_perturbation_prediction`

Suite version: `openproblems-bio/task_porting_benchmarks`, branch `feat/add-eval-suite`, commit `1a95865` (the same
version as the first feedback, [`task_ambient_correction_v1/SUITE_FEEDBACK.md`](../task_ambient_correction_v1/SUITE_FEEDBACK.md)).
Line numbers below refer to that commit. Points that repeat the first feedback are marked "(= ambient #n)", with any new
evidence.

## Context

We graded a port in progress of Ahlmann-Eltze et al. 2025 (genetic perturbation effect prediction: linear baselines
vs deep-learning and foundation models), at the end of its phase 3. Graded in offline mode, against the last full local
run on the two test subsets:
- **Datasets:** Norman 2019 (double perturbations) and Adamson 2016 (single perturbations).
- **Methods:** 9 methods (5 on the GPU) and 3 controls; `linear_model` has 7 paramsets.
- **Metrics:** 5, from 2 metric components.
- **Oracle:** 31 paper values, the original's seed 1, paired with the port per perturbation by the porter's reproduction
  report.

Command: `grade_port --smoke-results-dir <combined run> --full-scores-csv <paired scores> --no-auto-judge`. Not run:
`--run-viash`, the LLM judge, telemetry.

This task differs from the ambient one in ways that matter to the suite:
- It has a real train/test split: held-out *perturbations*, not cells.
- `run_test_local.sh` writes one results dir per test dataset.
- Some metrics are undefined on some datasets: the genetic-interaction metrics on single-perturbation data.
- The paper's main finding is that the simple baselines are as good as or better than the deep-learning models.
- Four methods use held-out data on purpose, reproducing the original, and declare it.

**Result.**
- Completed; all 10 integrity gates pass, after one fix in the port (§1).
- Quality mean 0.461:
  - OP correctness 0.667
  - scientific fidelity 0.717: publication parity is its only component
  - discrepancy rigor 0.000
- The porting agent had to stay blind to the paper's results, so this feedback quotes no parity values. It cites
  only the suite's scalars, statuses and counts.

## Summary

| # | Area | Issue | Effect on this run |
|---|---|---|---|
| 1 | Leakage gate | Fired on a dead dev default in `## VIASH START`: correct catch, but a hard quarantine for a key never read at run time | Run 1 `INVALID_INTEGRITY`; fixed in the port |
| 2 | Method probe | Probe inputs = parent folder of the first staged dataset; train/test tasks find no train/test files there → all methods skipped silently | Probe `skipped`; sci fidelity = parity only |
| 3 | Control invariants | Analytical checks only for hard-coded metric names; the metadata fallback needs `max: null`, OP writes `"+.inf"` | `ground_truth` (L2 = 0, Pearson delta = 1) never checked |
| 4 | Bracketing | Declared undefined scores still fail for controls (= ambient #4b) | 12 of 22 bracketing failures |
| 5 | Bracketing | Methods worse than the negative control (real results) count against the port (= ambient #4a) | 10 of 22; bracketing component 0 |
| 6 | Trivial floor → gameable → doc recall | A baseline that beats the floor makes every metric "gameable", then OP correctness wants the words "gameable/trivial/floor" in DEVIATIONS.md | Recall 0 → OP correctness −1/6 |
| 7 | Parity tier | The tier used for the scalar depends on which CLI flag carried the scores, not on the data | Full-tier formula (with rank) on test-subset data |
| 8 | Parity | Paramsets averaged (= ambient #1); smoke parity lost `linear_model_training` | Smoke method coverage 0.889 |
| 9 | Discrepancy rigor | Test-subset offsets → 16 "unexplained" (15 major) though the pack declares subsets; enum `SMALL_SAMPLE_SUBSET_ARTIFACT` exists but no detector uses it (= ambient #7, #9) | Rigor 0.000 |
| 10 | Attribution | Upstream defects match without dataset scope; controls get `METHOD_IMPLEMENTATION_DRIFT`; "documented" = id substring in DEVIATIONS.md (= ambient #8) | 2 of 4 defect rows on the wrong dataset; documentation flags unreliable |
| 11 | Blindness | `eval_summary.md` prints paper values next to port values | Porter can't read the summary |
| 12 | Results layout | One results dir per grading; Groovy-tagged YAML in OP output | Needed a merge step and a tolerant copy |
| 13 | Isolation scope | Oracle isolation checked against `--repo-dir` only | Oracle inside the porter's workspace passes |
| 14 | Misc | Offline tier still labelled `static_only` (= ambient #12); probe's fixed 240 s timeout and missing optional inputs untested for GPU methods | — |

## Details

### 1. Leakage gate on a dead dev default (medium)

`_audit_method_solution_leakage` (`op_correctness.py:386-440`) scans method files line by line for `input_solution`.
Three baseline methods had `"input_solution": "…/solution.anndata.zarr"` in their `## VIASH START` `par` dict. It was
copied from a control's script. Viash replaces that block at build time, and the method configs don't declare
`--input_solution`, so it was never passed or read.

The gate was right to flag it: a solution path has no business in a method. We removed it (task commit `40474c5`) and
regraded: all gates pass. But one stale dict key quarantined the whole run as `INVALID_INTEGRITY`, the same verdict as a
method that reads the solution.

Suggestion: grade the finding.
- **hard fail:** the name in code outside the `VIASH START … VIASH END` block, or in the config's arguments
- **warning:** inside the block only, with the location in the message

Also say in the docs that the scan covers the dev-default block. Porting agents copy that block between components.

### 2. Method probe skips train/test tasks (high)

Offline, `grade_port.py:382-390` sets the probe inputs to the **parent folder** of
`public_inputs.staged_datasets[0].local_path`. In OP's layout that is `resources_test/common/<id>/`, which holds only
`dataset.anndata.zarr`. The probe looks for `train*` / `test*` files (`reference_oracle.py:1152-1156`) and `continue`s
past every method that takes `--input_train`/`--input_test` (`:1181-1182`). Result: `status: skipped`,
`methods_tested: 0`, no reason given. Scientific fidelity becomes parity alone.

We checked this directly: `run_method_sanity_probe` with `probe_inputs_dir` pointing at the task's test resources
(`resources_test/<task>/<id>/`) ran `linear_model` and `mean_baseline`. Both passed: output aligned, prediction changes
with the input. That took 16 s. So the probe works for this task shape once it gets the right folder.
`--split-artifacts-dir` would have provided it; we didn't know that flag mattered.

Suggestions:
- Default the probe inputs to the folder of the method API's example files (`file_train.yaml` / `file_test.yaml`
  `example:` paths). Or let `staged_datasets[].test_subset_path` point at a folder of split files.
- Give `skipped` a `reason` (no inputs found / no executables / docker unavailable / no method matched).
- Count "skipped" as missing (as now), but surface it in `eval_summary.md`. The summary currently shows nothing about the
  probe.
- Untested, from the code (`reference_oracle.py:1262-1290`): the probe passes only `--input_train`, `--input_test` and
  `--output`. Methods that declare an extra optional input, here `--input_heldout` for the methods listed in
  `dataset_invariants.semi_supervised_methods`, would run without it. GPU methods (GEARS 5 min, UCE 18 min on the test
  data) would hit the fixed 240 s timeout (`:1102`, = ambient #6). Pass the optional file inputs that have examples, and
  make the timeout and the docker GPU option configurable per method.

### 3. Control invariants never trigger (medium)

`evaluate_deterministic_control_invariants` checks `ground_truth` only on metrics named in `ZERO_FLOOR_ERROR_METRICS` /
`UNIT_CEILING_METRICS` (`control_invariants.py:52-75`). The metadata fallback needs
`maximize: false, min: 0, max: None` (`:219-221`).

Our metrics are `l2` (`min: 0`, `max: "+.inf"`, `maximize: false`) and `pearson_delta` (`min: -1`, `max: 1`,
`maximize: true`). The OP metric schema writes an unbounded maximum as `"+.inf"`, so neither metric qualifies. The
positive control's exact values (L2 = 0, Pearson delta = 1) go unchecked. Status `skipped`, `checks_total: 0`.

Suggestion: derive the rule from the metric's `info` block, treating `"+.inf"`/`".inf"` as unbounded:
- `maximize: false` with a finite `min` → expect `min`
- `maximize: true` with a finite `max` → expect `max`

Then add a per-metric exemption in the pack for metrics whose positive control is not optimal by design. Here that is
the original's interaction AUPRC, which sorts by precision (a known quirk).

### 4. Undefined control scores (= ambient #4b, now 12 failures)

`port_verifier.py:975-981` honours `allowed_undefined_scores` only for methods that are neither positive nor negative
controls. The three interaction metrics are undefined on single-perturbation data for *every* method, controls included.
All 33 pairs are declared in the pack. Still, Adamson × 3 metrics × 3 controls give 9 `non_finite_score` failures, plus
3 `non_finite_control_scores` group failures: 12 of 22 bracketing failures.

Suggestion as before. Also, when a metric is undefined for every method on a dataset, skip that (dataset, metric) group
as "not applicable" instead of failing it.

### 5. Methods outside the control range (= ambient #4a)

The other 10 bracketing failures are all methods scoring *below the negative control*, none above the positive
control. They are real results on the test subsets:
- CPA's L2 is worse than `no_change` on both datasets.
- On Norman's interaction metrics, Additive (no interactions by construction), CPA, GEARS and the linear model rank
  interactions worse than the `random_change` control.

These describe the benchmark and the methods, not the port. With 4 and 5 together the bracketing component is 0, and it
counts toward OP correctness. Suggestion as before: report bracketing under benchmark health, or allow per-metric
exemptions in the pack.

### 6. Trivial floor → "gameable" → documentation recall (medium)

`controls_and_traps.trivial_methods` isn't defined anywhere we could find. We listed the paper's simple baselines
(`mean_baseline`, `additive`). The trivial-floor check (`port_verifier.py:1136-1145`) expects a trivial method to score
within 5 % of the control span from the negative control. These baselines are far above that. That they match the
deep-learning models is the paper's result.

The chain that followed:
1. Every violated metric is added to `gameable_metrics`; here all 5 were.
2. `op_correctness.py:2681` merges them into the expected gameable list.
3. `_check_gameable_documentation_recall` (`op_correctness.py:1287-1315`) then looks for each metric id in DEVIATIONS.md,
   plus any of the words "gameable", "trivial", "floor".
4. Recall 0 costs 1 of 6 OP-correctness components.

Undefined interaction metrics also produce `missing_valid_controls_for_span` violations, which mark those metrics
gameable too (`port_verifier.py:1038-1066`).

Suggestions:
- Document `trivial_methods` in the template: "submissions expected to score near the negative control", not "simple
  baselines".
- Don't let a benchmark result (strong baselines) or an undefined metric become a documentation duty of the porter.
- The keyword test is too loose to mean much in any case: substring `l2`, any of three words anywhere in the file.

Under that meaning the declaration was our mistake. For the next grading we'll leave `trivial_methods` empty; the pack
in this folder is kept as graded.

### 7. Parity tier follows the CLI flag (medium)

`grade_port.py:604` uses `full_parity` whenever `--full-scores-csv` is given. We passed the paired score table that way
only to work around paramset averaging (§8). The scalar then used the full-tier formula, rank terms included:
- smoke parity 0.673, rank not included
- full parity 0.717, rank included

That was on test subsets with 6–7 methods per group, the small-N case that the smoke tier exists for.

Suggestion: take the tier from the pack (`parity_scoping`, a `tier:` per scores source) or from the data, and let a
scores file be passed for either tier.

### 8. Paramsets averaged (= ambient #1)

Smoke parity reads `score_uns.yaml`, where the 7 `linear_model` paramsets share one `method_id`. The oracle's
`linear_model_training` therefore finds no match: smoke method coverage 0.889, 2 missing entries. Same suggestion as
before: key on `method_id/paramset_name`.

### 9. Discrepancy rigor floors at 0 again (= ambient #7, #9)

29 discrepancies:
- 16 `UNEXPLAINED` (15 major), all from `fallback_unexplained_parity_gap`
- 8 `METHOD_IMPLEMENTATION_DRIFT`
- 4 `PAPER_OR_UPSTREAM_DEFECT`
- 1 `SMALL_SAMPLE_SUBSET_ARTIFACT`

The pack says the parity datasets are test subsets (`parity_scoping.smoke_datasets`) and declares
`known_environment_deviations` code `test_subsets` with `root_cause_category: SMALL_SAMPLE_SUBSET_ARTIFACT`. It still
becomes a single `info` row, attached to `affected_metrics[0]` only (`discrepancy_monitor.py:586`). No parity gap is
attributed to it. The same happens to the declared torch/CUDA deviation of two methods. Both `info` rows are marked
"not documented", although they come from the pack.

Suggestions:
- A detector for small subsets: when the tier is smoke, or the dataset is scoped as a subset, put gaps that point the
  same way across methods under `SMALL_SAMPLE_SUBSET_ARTIFACT` (minor), not `UNEXPLAINED` (major).
- Use the declared deviations' `affected_metrics` (all of them) and an `affected_methods` list to attribute.

### 10. Attribution details (= ambient #8, plus one new)

- **Upstream defects without dataset scope (new).** `discrepancy_monitor.py:764-767` matches a defect on method and
  metric only. Our defect A34 (Geneformer's gene matching drops genes on data with gene symbols) applies to Norman only.
  It was also attached to both Adamson Geneformer rows. Suggestion: an optional `affected_datasets` list.
- `no_change`, the negative control (constant prediction, no method code), again got `METHOD_IMPLEMENTATION_DRIFT`
  "isolated drift". Also again, "isolated" was used with 2 siblings passing in a group of 6–7.
- "Documented" is a substring search for the method/metric id in DEVIATIONS.md (`:630-660`):
  - `additive`, `cpa`, … count as documented because the words appear somewhere in the file
  - the derived id `linear_model_training` never matches
  - `mean_baseline` and `no_change` don't appear in that form

  The accounting rate (0.724) therefore says little. Suggestion: match DEVIATIONS rows by an explicit id column or by
  the deviation codes declared in the pack.

### 11. The summary breaks blindness (high for agent use)

`eval_summary.md` (and `discrepancies.json`) list `op=… paper=…` per discrepancy. Porting agents are meant to stay blind
to the paper's results. In our project they work under a read guard, and these outputs had to be added to it after the
first look. An agent that reads its own grading summary sees the answer key.

Suggestion: a `--blind-summary` mode (or a default for runs graded during porting) that writes only scalars, statuses
and counts, with the per-entry tables in a separate file under the oracle root.

### 12. Results layout (low)

- **One results dir per grading.** OP's `run_test_local.sh` makes one publish dir per test dataset. We merged them
  ourselves: `score_uns.yaml` concatenated, `trace.txt` merged under one header, `report/<run>/quality_control.json` per
  run. The QC ingestion found both via `rglob`, and the trace check proved all 68 records. Suggestion: accept
  `--smoke-results-dir` several times.
- **Groovy-tagged YAML.** OP's `results/method_configs.yaml` contains `!!org.codehaus.groovy.runtime.GStringImpl`
  values, which `yaml.safe_load` rejects. The suite didn't parse that file in this run, but any future step that does
  needs a tolerant loader.

### 13. Oracle isolation scope (low)

`grade_port.py:305-307` checks oracle isolation against `--repo-dir` only. Our oracle lives in the benchmark folder next
to the task repo, i.e. inside the porting agent's workspace. Only our own read guard keeps the agent out of it. The gate
passes. Suggestion: a `--workspace-dir` for the whole agent workspace, checked the same way.

### 14. Smaller points

- Offline grading still reports `Execution Tier: static_only` (= ambient #12), though real runs were graded and
  `trace_provenance` proved 68 records.
- Grading took about 1 min here (the probe skipped). The ambient run took about 9 min with the probe; per-stage times
  would still help.

## What worked well

- **The leakage gate found a real smell** (§1) that our own linting missed. We fixed it in the port.
- **Runtime split audit** handled a perturbation-level split correctly. It passed:
  - train/test disjoint on `perturbation` (`split_unit_column`)
  - test fields stripped
  - predictions aligned
- **Static audit and packaging** passed (1.0 each; 14/14 components valid). This included a task with an optional
  held-out input declared per method.
- **Trace provenance** across two merged runs: 68/68 score records proven.
- **Platform QC ingestion** from two runs. It surfaced the control-scaling flags that come from metrics undefined on
  some datasets.
- **`semi_supervised_methods`** let us declare the four methods that use held-out data as in the original, without a
  leakage finding.
- Everything traceable from `eval_result.json` (formulas, components, reasons), which made this feedback possible
  without reading any paper values.

---

# Addendum: regrade of the consolidated port (2026-12-11)

Same suite version (`1a95865`), same offline mode and flags as above, on new full local runs of the **consolidated**
port: our port joined with an independent port of the same paper (task commit `937b56d`, branch
`consolidate/yangyaxi-port` of github.com/dlopezparra/task_genetic_perturbation_port). As before, only the suite's
scalars, statuses and counts are quoted. We read them through a whitelist script (`scalars.py`), because
`eval_results/` lists paper values.

## What changed between the gradings

| | Grading 1 (2026-12-10) | Regrade A | Regrade B |
|---|---|---|---|
| Port | `40474c5` | `937b56d`: + metric `pearson` (the paper's `r2`), smoke test, rendered README | same |
| Pack | as graded above | `trivial_methods: []` (§6), `expected_min_metrics: 6`, `pearson` in the declared deviations | same |
| Invocation | as above | same | + `--split-artifacts-dir` (task test resources) and `target/executable` built, so the method probe runs |
| Quality mean | 0.461 | **0.573** | **0.517** |
| OP correctness | 0.667 | 0.833 | 0.833 |
| Scientific fidelity | 0.717 (parity only) | 0.887 (parity + invariants) | 0.716 (parity + invariants + probe) |
| Parity (smoke / full) | 0.673 / 0.717 | 0.763 / 0.774 | 0.763 / 0.774 |
| Discrepancy rigor | 0.000 (29; 16 unexplained, 15 major) | 0.000 (29; 11 unexplained, 11 major) | same |

Integrity: all 10 gates pass in all three. Bracketing: 22 → 23 failures (the extra one is a method outside the narrow
`pearson` control band, 0.977–1.0 on Norman).

**Most of the movement comes from configuration, not from the port.** OP correctness +0.167 is entirely the pack edit
of §6 (gameability recall 0 → 1). Scientific fidelity +0.170 comes from a control-invariant check that a metric *name*
enabled (§A2) and from parity on the new metric. Then −0.170 again when the probe was allowed to run (§A1). The
port's own changes this round (a metric, a Docker-free smoke test, a rendered task description) are mostly invisible to
the suite, which is fine, but then a quality-mean delta between two versions of a port only means something with the
same pack and the same flags. Suggestion: write the pack hash and the CLI flags into `eval_result.json` and print a
warning when two results being compared differ in them.

## A1. Method probe, now that it runs (= §2, confirmed)

With `--split-artifacts-dir` and built executables: 8 methods tested, 3 passed (`additive`, `linear_model`,
`mean_baseline`: aligned, output changes with the input). The 5 GPU methods failed:
- **CPA, GEARS, scGPT, UCE**: exit 1 at their own guard `assert par.get("input_heldout")`. These are exactly the
  methods the pack declares in `dataset_invariants.semi_supervised_methods`, and the held-out file is in the split
  folder. The probe passes only `--input_train`, `--input_test`, `--output` (`reference_oracle.py:1262-1290`).
- **Geneformer**: "Timed out after 240s". Its component test takes about 8 min on the H100.

Probe pass rate 0.375 cost the port 0.17 of scientific fidelity for reasons that are all in the probe harness.
Suggestions as in §2: pass every optional file input that has an example (at least for declared semi-supervised
methods), make the timeout and the GPU option configurable per method, and count harness errors (missing input,
timeout) as `not_run`, not as a failed method.

**Also: "skipped" has two causes that look the same.** Our first regrade attempt still showed `skipped`, 0 tested,
although the split folder was right. The reason was that only Nextflow modules had been built on this machine, and the
probe silently skips methods without `target/executable/methods/<m>/<m>` (`reference_oracle.py:1173-1174`). A `reason`
field (§2) would have told us in one line.

## A2. Control invariants depend on the metric's name (= §3, confirmed)

The regrade ran one analytical check (passed): for the new metric `pearson`, because `pearson` is in the hard-coded
`UNIT_CEILING_METRICS` (`control_invariants.py:61-69`). `pearson_delta`, with the same `min: -1`, `max: 1`,
`maximize: true`, is still not checked, and neither is `l2` (`max: "+.inf"`). The suggestion of §3 stands: derive the
rule from the metric's `info` block.

## A3. Benchmark similarity against a second, independent port (new)

The pack field `human_reference_op_repo` was null, so pillar 3b was skipped in both gradings. We had a second port of
the same paper at hand (github.com/yangyaxi4444/task_genetic_perturbation_prediction), so we called
`evaluate_benchmark_similarity` directly with it as the reference (structure only; it has no OP results for the
quantitative part):

| | raw | with `method_id_aliases` / `metric_id_aliases` |
|---|---|---|
| structural similarity | 0.346 | 0.474 |
| api files / controls | 0.83 / 0.67 | same |
| methods | 0.11 | 0.25 |
| metrics | 0.00 | 0.50 |
| AnnData fields | 0.12 | same |

What this shows:
- **Jaccard penalises the more complete port.** Ours contains every method of the reference plus six more, and still
  scores 0.25 on methods. For "does the port cover the reference benchmark", containment (recall of the reference's
  items) is the meaningful number; report extras separately.
- **Naming dominates.** Metric ids that differ only by a suffix (`l2` vs `l2_top1000`) score 0 until aliases are
  declared, and the AnnData score compares field *names* of two different but legitimate API designs (cells vs
  pseudobulk).
- **It misses what mattered.** Comparing the two ports by hand, the real differences were scientific: one port split
  GEARS' Norman data with the other dataset's branch of the original split code, skipped the loader's GO filter before
  the split, and scored only `test` instead of `test ∪ val`. None of this affects the structural score.
  Suggestion: when two ports of the same paper exist, a **cross-port split check** is cheap and decisive: run both
  processors on the same dataset and seed, and compare the held-out sets and the evaluated sets.

## A4. Smaller points

- **Scalars-only output (= §11).** We now read results only through a whitelist script that drops every list of
  records and every key that could hold a reference value. A suite-side `scalars.json` (summary, gate flags, pillar
  scores, counts, probe pass/fail with errors) would make that unnecessary. The grading log (stdout of
  `build_oracle.py` + `grade_port`) is safe today, but nothing guarantees it.
- **Parity tier (= §7)** is still `full` because of the CLI flag, on test-subset data.
- **Unexplained discrepancies 16 → 11** (total unchanged at 29) after adding the new metric to the declared deviations'
  `affected_metrics`. We can't say which rows moved without the per-entry tables, which hold paper values; per-row
  attribution in the scalars-only output would let a blind porter see it.
