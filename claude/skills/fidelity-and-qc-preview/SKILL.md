---
name: fidelity-and-qc-preview
description: Compare original and ported split assignments, check item-level agreement, and preview two-control scaling before a full benchmark run.
---

# Check fidelity before a full run

Use this when a port runs successfully but might evaluate different items or
produce scores that cannot be scaled. Run the commands from this directory.
Both scripts use only the Python 3 standard library.

## 1. Compare assignments without revealing results

Replay the original split code on the same input version and seeds, respecting
its filter order, sorting, random number generator and protocol branch. Export
one assignment per dataset, seed and item from each implementation. Use the
same canonical IDs and split names on both sides. Include validation and
held-out items, even when scoring uses only test items. If comparing folds,
include the fold in the dataset key.

    dataset,seed,item,split
    toy,1,a,train
    toy,1,b,test
    toy,1,c,val

    python scripts/compare_splits.py original.csv port.csv > differences.csv

Exit 0 means identical assignments, 1 means differences, 2 indicates an input
error. A blank side in the diff means missing membership. Equal set sizes can
hide swaps. If IDs differ, first compare eligibility filters, then check branch
selection and whether validation items entered the test set. Check the actual
scored IDs as well as the planned split.

## 2. Compare scores only after the blind implementation is frozen

Keep published rankings and per-item scores away from a blind porting agent.
A separate evaluator can do the following steps. Record the port commit and
data release. Join on dataset, seed, method and item. Report coverage on both
sides, unmatched keys and absolute errors alongside correlation. Expect exact
agreement only for matched inputs and deterministic computations within a
declared tolerance. For different releases, report descriptive agreement on
the overlap and avoid claiming replication from a high correlation alone.

## 3. Preview scaling

Provide one aggregated score per dataset, seed, metric and method, including
two controls. Use the original aggregation rule. Do not silently average
duplicates or fill undefined controls. Include a blank score for a missing
candidate so it is counted. Entirely absent rows cannot be detected.

    dataset,seed,metric,method,score
    toy,1,correlation,negative,0.98
    toy,1,correlation,positive,1
    toy,1,correlation,method_A,0.97
    toy,1,delta,negative,
    toy,1,delta,positive,1
    toy,1,delta,method_A,0.7

    python scripts/project_qc.py scores.csv --negative negative --positive positive --span correlation=2 > preview.csv

The first candidate scales to approximately -0.5. The second is unscalable.
Report **1 outside / 1 scored, 1 unscalable**. The script divides the score
minus the negative control by the positive minus the negative control, so it
also works for losses. Verify that the positive control is actually better.
Equal or unavailable controls and nonfinite scores never count as passes.

Optional repeated --span arguments give the full width of a metric's known
range. A nonzero control gap under 5% of this width raises a diagnostic flag,
not a rejection. Omit the span for unbounded metrics. Inspect raw scores
before interpreting large differences in scaled values.

This preview does not read run artifacts or replace the post-run check in
`data-and-ground-truth-checks`. Run that check once the port has actual results.

    python -m unittest discover -s scripts
