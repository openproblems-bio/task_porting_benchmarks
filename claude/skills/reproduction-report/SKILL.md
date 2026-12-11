---
name: reproduction-report
description: How to build a script-rendered, traceable HTML report that compares a port's benchmark results with the original publication (side-by-side figures on identical axes, the authors' own figures, agreement tables with a stated verdict rule, run and route checks, provenance), so it can be handed to the user or another agent. Load when asked to compare results with the paper, to report on a full benchmark run, or to hand over a results write-up.
---

# Reproduction report

A report that says how well a port reproduces the original benchmark. It is **rendered by
scripts from the result files**; nobody types or edits a value. Rerun it after every new run.

## Preconditions (check before starting)
- **The user asked for it.** Comparing with the paper's results is a separate, explicit step:
  porting is done blind to results. If `.claude/blind_paths.txt` guards the original's result
  files, ask the user to lift the entries you need; never edit the guard yourself.
  *Why:* known outcomes bias porting choices (e.g. tuning a metric until a ranking matches).
- **Blind the outputs before producing them.** Every output that holds original values (paired
  tables, original-value CSVs, side-by-side figures, the HTML report, and any grader's oracle /
  results / summary, e.g. op_eval's `eval_summary.md` and `discrepancies.json`, which print paper
  values next to port values) goes into `.claude/blind_paths.txt` as globs *before* the first
  run; read only code-produced scalars (scores, counts, pass/fail) via a script. *Why:* a
  grader's markdown summary showed paper values the agent then could not unsee.
- **Divergence sources are catalogued first** (DEVIATIONS.md, written before any comparison):
  nondeterministic steps, original-code quirks kept for faithfulness, leakage, data versions.
  The report links to them; it does not discover them after the fact.
- **The run is final and committed.** All datasets, 0 failed tasks (or failures listed), task
  repo committed: the provenance records the commit and the number of uncommitted files.

## Rules (each with a why)
1. **Every number and every number-dependent sentence comes from the script.** Key points,
   verdicts, counts, "X of Y" statements: computed. Hand-written text is value-free context only
   (what was compared, definitions, known deviations, limitations). *Why:* the report stays
   true when the run changes, and every value is traceable.
2. **Never edit outputs; rerun the pipeline.** The output folder is deleted and rebuilt
   (`rm -rf results_<run>`), so stale figures cannot survive.
3. **Self-contained HTML, figures as PNG only** (base64-embedded; no PDF). *Why:* one file to
   hand over; opens anywhere.
4. **Outside the task repo** (e.g. `evaluation/<name>/`): it reads the original's results,
   which must never enter the task.
5. **Traceable rows.** Every port score row carries its `source_run` and `metric_run_id`;
   `provenance.yaml` lists runs, sha256 of each `score_uns.yaml` and of the original's results
   file, task-repo commit + uncommitted count, original-repo commit, image ids.
6. **Compare like with like.** Recompute derived quantities exactly as the original's figure
   code does (baseline deltas, scalings, filters, default parameter sets, which groups were
   excluded). Read the original figure scripts for this, and copy their colours and orders.
7. **Side by side on identical axes.** Each original figure becomes a pair *original | port*,
   both drawn by the same code with the same axis ranges; panels the port did not compute are
   shown empty and labelled (e.g. "not run (metric parked)"), not dropped. Next to that, show the
   **authors' own rendered figures** (extracted by script) beside the port's version.
8. **A verdict needs a stated rule.** Thresholds are report parameters printed in the report
   (default in `report_lib.RULE`: strong r ≥ 0.95 and effect-direction agreement ≥ 90 %;
   moderate r ≥ 0.8). A weak verdict sends the reader to the divergence catalogue; it is not
   called a porting error, and the port is never tuned to match.
9. **Prefer directions and rankings over exact values** where the original has heuristic or
   stochastic steps: report effect-direction agreement vs the baseline and within-group rankings
   (same order, same best) next to correlations.
10. **Say what could not be reproduced and why** (data not published, metric parked, qualitative
    panels such as embeddings) in a Limitations section.

## Pipeline (one `run.sh`, default = the latest finished run)
| Step | Script | Output |
|---|---|---|
| provenance | `run.sh` itself (git, sha256sum, docker image ids) | `provenance.yaml` |
| collect port scores (+ per-item predictions via the trace hashes → `work/<hash>*/`, if a figure needs them) | project script | `ours_scores.csv`, ... |
| original values: the table behind the figures in the original repo (RDS/CSV), else supplementary tables; **never** values read off a figure | project script | `original_scores.csv` |
| pair + agreement tables | `scripts/compare_values.py` | `comparison_{values,ranking,summary}.csv` |
| figures: port data with the original code; side-by-side pairs; overlay; scatter | project plot script (R/ggplot if the original used it) | `figures/*.png` |
| authors' rendered figures | `scripts/extract_html_figures.py` (list mode first) | `figures/original_*.png`, `original_figures.yaml` |
| route check (when only orchestration changed) | `scripts/route_check.py` | `route_check.csv` |
| render | project `make_report.py` using `scripts/report_lib.py` | `reproduction_report.html` |

Map ids to the original's vocabulary in **one** dictionary in the collect step (methods,
parameter sets, metrics); everything downstream uses the original's names.
Keep method lists data-driven: figure filters, provenance image lists and prose take the
methods from the figure definitions / id map / the run's `method_configs.yaml`, never from a
hand-written list. After methods are added, check the outputs for unmapped ids (they appear
raw, e.g. `method:paramset`) and the match counts per figure. *Why:* hard-coded lists went
stale silently (new methods missing from figures, text still saying "not ported").

## Report sections, in this order
1. Title, generation time, source folder; "all numbers are computed from the files under Provenance".
2. **Key points** (computed): pairs compared, metrics per verdict, effect-direction agreement,
   same-best count, run size + failures, route-check result.
3. Verdict rule (from `report_lib.rule_text()`).
4. What was compared (value-free): source of the original values, default settings, id mapping,
   delta definition, groups per figure.
5. Agreement per metric (coloured by verdict); collapsible: per-group rankings, all paired values.
6. Figures side by side (original values | port values, same code and axes).
7. The authors' original figures next to the port's version.
8. Overlay (both sources on one axis, shapes by source) and per-metric scatter with identity line.
9. Known sources of divergence (links to DEVIATIONS ids; no values).
10. Limitations.
11. Benchmark run (`report_lib.trace_summary`): tasks by status, failures, launches, wall clock,
    slowest processes.
12. Route check (if run).
13. Port scores without an original counterpart (controls, extra datasets) — collapsible.
14. Provenance table.

## Plotting gotchas (ggplot2)
- **Identical axes for a pair:** add `geom_blank(data = <both sources>, aes(x, y), inherit.aes = FALSE)`
  to each side's plot; free facet scales then expand to the union. Fix `set.seed()` before jitter.
- **`coord_flip()` + `facet_wrap(scales = "free_x")`** frees the displayed horizontal (value)
  axis. Check one rendered PNG before trusting a scale setting.
- **Empty panels for missing metrics:** facet factor with all levels + `drop = FALSE`, plus a
  `geom_text` label placed inside the union range.
- Half-width side-by-side images: legends at the bottom in two rows, 2×2 facets instead of 1×4,
  smaller axis text on reversed/crowded axes. Look at every PNG (Read tool) before rendering the report.
- **Pin the plotting packages to the original's lockfile** (renv.lock / environment file) and call the
  authors' plotting code unchanged (geoms, axis limits, theme, colours). Seen: `ggforce::facet_row` and
  `legendry::guide_axis_nested` fail with ggplot2 4 (`object 'decor' not found`); GitHub-only helpers
  (e.g. `ungeviz`, needs `strapgod`) install via `remotes::install_github(ref = <RemoteSha>)`.
- Use the original figure's fixed axes for both sides of a pair; draw values outside at the limit (as the
  original does) and compute means from the raw values. Drop methods/figures without a counterpart
  when the user prefers readable pairs over labelled empty panels.
- Correlation plots of matched items (one facet per method, identity line, equal axes, r/rho/n
  computed in the plot code) make per-item agreement readable.
- Quick R plotting image: `FROM openproblems/base_r:1` + `install.packages(...)` from
  `https://p3m.dev/cran/__linux__/noble/latest` (binaries; ~1 min).

## Running it unattended after a long benchmark run
- Start the waiter **detached** (`setsid nohup bash wait_then_report.sh > log 2>&1 &`): background
  jobs of the agent session can be killed (seen: exit 144) while the run continues.
- The wrapper of the benchmark run should write its exit code (e.g. `EXIT <rc>` + `end <time>`);
  the waiter gates on that and on `results/score_uns.yaml` existing, not on progress output.
- Don't edit a script while a background job will execute it; finish edits first.

## Handing the report over
- Start the hand-over message with one line naming the audience ("Written for: ...").
- Give the path to the HTML, the command that regenerates it, and what is not covered.
- Record in the port's notes and memory where the report lives and which run it is built from.
