---
name: data-and-ground-truth-checks
description: Ground-truth design rules and the scripted pre-run dataset check for benchmark ports - what to settle about the ground truth at the start, invariants to test, how to build small test data (download or simulate), and how to keep the check small, fast and meaningful.
---

# Data and ground truth

The ground truth (GT) is where a port most often goes silently wrong. "Is the GT solved?" is a
**necessary check at the start of a port** and again after every dataset rebuild.

## 1. Settle the design first (before loaders or `file_*.yaml`)
- What is the GT: per-unit scalar, label, matrix, graph? Where does it live? Is there a
  **matrix-level GT**? If yes, it is the positive control's output and the GT for matrix-based
  metrics; it replaces approximations and makes controls comparable.
- GT only ever goes to the solution format, never to the method input. Declare GT slots only in
  the dataset + solution formats; the processor's format-based subsetting
  (`subset_h5ad_by_format`) then enforces it physically.
- Labels that coincide with the GT mask (e.g. a group label that defines which units have GT)
  must never reach the methods either.
- **Name by meaning**: a GT mask is `has_ground_truth`, not a role name like `is_ref` (role names
  collide with other "reference" concepts, e.g. reference graphs).

## 2. Invariants (test them with a script)
- GT mask ⊆ the units that reach the solution.
- GT values defined exactly on the mask (NaN / zero rows elsewhere), within their valid range.
- GT only on units that also carry the annotations metrics combine it with; otherwise switch the
  mask off there (decide with the user).
- Matrix GT: same shape as the raw matrix, integer if counts, `0 ≤ GT ≤ raw` where that holds,
  non-zero rows exactly on the mask.
- Derived references (reference graphs, marker lists, reference cells/genes) inside the data:
  their units reach the solution, their features exist in `var`. Feature names from an older
  annotation silently drop out of `%in%` matches; report counts.
- **Unit definitions** (e.g. which units count as cells) unchanged vs the original/previous build.
  A rebuild that redefines them shifts every downstream set without any error.
- Annotations that methods need (e.g. clusters) exist on every unit methods process.

## 3. Test data
- Order: matching dataset in OP's LaminDB → small public download → simulation. Simulated is fine
  for development if it has every field the methods and metrics read and a GT with the right
  structure; document the generator and seed.
- Subsample with a fixed seed, keeping every unit a metric needs (reference units) plus a sample of
  the rest. Watch for subsampling that distorts what methods read (e.g. rank/abundance curves):
  sample across the whole distribution. Scores on test data validate the pipeline only.
- If someone else builds datasets for you, write them a standalone spec (slots, types, meanings,
  recipes, invariants) with a checker script, and run the checker on what comes back.
- **Splits must be the original's.** Use the same source file as the paper's figures (not a
  similar public version), apply every filter the original applies *before* splitting (often
  hidden in a library loader, e.g. a `load()` that drops items missing from a reference), keep
  the raw item names the split code sorts or hashes, and port the seeding exactly. Verify with a
  script that runs the original split code on the same input and compares held-out sets and
  labels (exit 1 on any difference). *Why:* a different held-out set makes every per-item
  comparison with the paper impossible, without any error.
- Run that verification on the **real source file**, not only on synthetic data: synthetic data
  has nothing the loader would drop and fits whichever branch you wrote. If the original's split
  code branches per dataset, port every branch and select it by dataset. Take the **evaluated
  set** from the analysis code (e.g. `filter(train != "train")` = test ∪ val), not from the name
  of a split. *Why:* an independent port of the same paper checked its split on synthetic data
  only; on real data it used another dataset's branch, skipped the loader's filter and scored
  only `test` (half of the evaluated items). Nothing raised an error.

## 4. The pre-run dataset check (small and meaningful; `scripts/checklib.py`)
- One PASS/WARN/FAIL line per check, **grouped by the component that would break** (processor,
  split/leakage, methods, each metric, report); exit code 1 on any FAIL.
- Read metadata lazily (obs/var/uns, matrix dtype/shape/indptr); never load or compare full
  matrices unless a rule needs it. Must finish in seconds. *Why:* a per-unit comparison of a
  multi-million-row dataset against a previous build once hung for hours and blocked a run.
- Structure only: print names, counts, dtypes, PASS/FAIL; never GT values or scores.
- Run it with unbuffered output (`python -u`) inside a component image; gate later steps on its
  exit code.
- Then run the processor (it validates against the API schema) before any full run.
- Build the task's check on `scripts/checklib.py` (`Checker.group/check/info/done`): it prints
  the PASS/WARN/FAIL lines and the exit code in the format above.
- Ground truth that needs a statistical fit (e.g. locfdr thresholds): compute it once in the
  processor, store the derived labels + parameters in the solution, and check their structure
  (shapes, NaN pattern, thresholds' signs, a plausible positive fraction as WARN).

## 5. Control separation after a run (`scripts/check_controls.py <repo> <results_dir>`)
Reads `score_uns.yaml` of a finished run; control type from the control's summary
("positive"/"negative"), direction from `info.metrics[].maximize`. Per dataset × metric:
- FAIL: a control is null while methods have values; positive not better than every negative.
- WARN: relative gap < 0.1; all values null (metric not applicable to that dataset).
- Info: methods outside the control range.
- A metric dominated by structure all items share (e.g. Pearson on raw expression, where no
  change already scores ~0.98) gives a tiny control gap (WARN). Keep it if the original reports
  it, label it "reference only" in its description, and note that OP's control scaling magnifies
  its small raw differences.
A FAIL is first a question about the metric: cross-check the metric against the original code on
the same inputs. If the port matches the original, the quirk is the original's: keep it in
automatic mode (⚠, `faithful`), raise it at the check-in.
