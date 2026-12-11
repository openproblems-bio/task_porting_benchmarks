---
name: op-port-workflow
description: Phased workflow for porting a published benchmark to OpenProblems v2 - intake, test data, one-method-one-metric slice, scale-up, report - with interactive or automatic decision mode, loop-mode rules, notes layout, decision/deviation logs, check-in reports and the usage log. Load at the start of every session in a porting project.
---

# Porting workflow (OpenProblems v2)

Lessons from earlier ports, written as rules. Each has a *why*. Where a rule is enforced by a
script, the script is named; the text stays as the fallback and explains how to read its output.

## Tools (paths relative to the project root)
| Script | Does | Read its output |
|---|---|---|
| `.claude/skills/op-port-workflow/scripts/new_port.sh <dir> [--mode automatic] [--task task_x]` | notes skeleton, `notes/MODE`, memory link, `.claude/blind_paths.txt`; with `--task`: template copy, `git init`, `common/` submodule, `DEVIATIONS.md` skeleton | "created …"/"linked …"; WARN if a memory folder already has files |
| `.claude/skills/op-port-workflow/scripts/decisions.py mode\|add\|checkin\|resolve` | decision log, mode switch, check-in list | `checkin` prints the markdown to paste into the check-in |
| `.claude/skills/op-port-workflow/scripts/usage_from_transcript.py` | token totals per session | one line per session for `usage_log.md` |
| `.claude/skills/op-platform-reference/scripts/check_machine.sh [repo] [--gpu]` | machine checklist | report only FAIL lines |
| `.claude/skills/op-platform-reference/scripts/lint_task.py <repo>` | config rules (workflow lists, variants, labels, normalization filter, …) | FAIL = will break or silently skip; WARN = check by hand |
| `.claude/skills/op-platform-reference/scripts/build_components.sh <repo>` | builds all images, fails on docker errors viash hides | exit code; log path printed |
| `.claude/skills/data-and-ground-truth-checks/scripts/check_controls.py <repo> <results_dir>` | control separation per dataset × metric | FAIL = metric/control broken; WARN = small gap or metric not applicable |
| `.claude/hooks/blind_guard.py` (PreToolUse hook, `.claude/settings.json`) | denies reads of result paths in `.claude/blind_paths.txt` | a denied call says why; narrow the path, never work around it |
If a script is missing or fails for reasons unrelated to the port, follow the rule text by hand.

## Decision mode: interactive or automatic
Set in `notes/MODE` (`decisions.py mode automatic`); the user starts a project in automatic mode
with "automatic mode" (or `new_port.sh --mode automatic`). Default: interactive.

- **Interactive**: ask the user (one intake round, then QUESTIONS.md for blockers); decide only
  reversible local things yourself, logged "to review".
- **Automatic**: do not ask; decide by this order and keep going:
  1. **Match the original benchmark** (code at the pinned commit, then the paper's Methods), even
     when it is not ideal: quirks, leaks, bugs, odd formulas, unpinned versions → reproduce them,
     mark ⚠ in DEVIATIONS.md, `decisions.py add --kind faithful` with the better alternative.
  2. If the original cannot run as is in OP (missing input, platform rule, impossible version):
     the nearest feasible behaviour, `--kind forced`.
  3. If neither original nor OP decides it: the smallest reversible choice, `--kind local`.
  Each auto decision gets `--question "<what you would have asked>"` when one would have been asked.
  *Why:* the user wants a faithful port first and reviews the trade-offs in one batch.
- **Never decided automatically, in either mode** (write to QUESTIONS.md as blocker, continue elsewhere):
  outward-facing actions (push, PR, issue, org repo, registry/LaminDB upload); logins, accounts,
  licence or terms acceptance, contacting authors; reading results; deleting anything outside
  the project; compute beyond the test data (full datasets, multi-day training).
- **Check-in** (when the user returns, the loop ends, a phase ends, or at phase 4): run
  `decisions.py checkin` and put its output in the reply / REPORT.md under "Possible decisions to
  make", above anything else; then the blockers. After the user answers: `decisions.py resolve D<n>`
  for kept decisions, change and re-log the others (`--kind user`).

## Notes layout (create in phase 0: `new_port.sh`)

```
notes/
  MODE             interactive | automatic
  STATUS.md        mode, current phase, last step done, next 3 steps, blockers (the loop's state)
  DECISIONS.md     every decision: what, why, alternatives, who (user / Claude, to review)
  QUESTIONS.md     open questions for the user; mark when answered and move to DECISIONS
  SPEC.md          what the original does, from its code, cross-checked with the paper (+ discrepancies)
  REPORT.md        phase-4 report
  usage_log.md     sessions, tokens, compute (below)
  memory/          Claude's memory for this project
<task repo>/DEVIATIONS.md   port vs original / vs OP conventions / local environment
```
*Why:* a loop resumes from files, not from conversation context. One place per kind of fact.

## Phase 0 — intake
- First ask the user whether someone else is porting (or has ported) the same paper, and search
  (`gh search repos "<paper keyword>" task_`). If yes, see "Parallel ports" below before building.
- Load `paper-intake`; interactive: ask all questions in **one** round; automatic: answer them
  with the automatic defaults there. Record everything in `DECISIONS.md` (`decisions.py add`).
- Fill `.claude/blind_paths.txt` with the original repo's result/figure/source-data folders right
  after cloning it (the hook only blocks what is listed).
- Read code first, paper second: exact behaviour comes from the original code at a pinned commit
  (workflow files + scripts), cross-checked with the paper's Methods. Write `SPEC.md` with a
  *discrepancies* section (parameter grids, formulas, subsets, missing inputs, leaks).
  *Why:* papers abbreviate; code is what produced the numbers.
- Versions: if the user wants both the original and an updated benchmark, name them v1
  (faithful) and v2 (later), design v1's API so v2 only adds fields.
- Controls and metrics gap analysis now, not later (see `op-platform-reference` → Controls):
  each metric needs a positive and a negative control that both give a value and are far apart.
  Fill gaps from existing OP tasks' controls/metrics first. Flag metrics that need an external
  trained model/reference, are expensive per run, or use unpublished inputs; let the user park them.
  *Why:* incomparable controls flood the report QC and are expensive to fix after everything runs.

## Phase 1 — test data first
- Load `data-and-ground-truth-checks`. Settle the ground truth design before writing loaders.
- Source order: (1) a matching dataset already in OP's LaminDB instance; (2) a public dataset
  you can download; (3) a simulated dataset with the same fields (acceptable for development;
  say so in its description). Keep it small (minutes per component).
- Script every step from the source to the file (`scripts/create_resources/…`), header lists
  every decision. Nothing by hand. *Why:* data must be re-creatable on the platform.
- Run the dataset check (exit code 0) before any component reads the data (build it on
  `data-and-ground-truth-checks/scripts/checklib.py`).

## Phase 2 — vertical slice
Template repo → `src/api` files → processor → controls (1 negative, 1 positive) → **one method,
one metric** → `viash test` each → `lint_task.py` → `build_components.sh` → local Nextflow run
(`run_test_local.sh`) → `check_controls.py` on its results. Only then scale.
*Why:* integration bugs (formats, normalization filters, JSON NaN, image tags) show up once per
pipeline, not once per method; finding them on one method is cheapest.

## Phase 3 — scale up
- Add methods one by one, simplest container first; each: config, script, `viash test`, add to
  `run_benchmark/main.nf` methods list **and** `dependencies:`.
- Then metrics, then rerun the local workflow. Run every metric on every control first
  (`check_controls.py`). Cross-check each ported metric against the original code on the same
  inputs (run the original's snippet, compare to ~1e-12); *why:* it exposes original quirks
  (e.g. an AUPRC sorted by precision) that a positive control alone would blame on the port.
- After every method/metric added: `lint_task.py` (workflow lists, dependencies, variants).
- GPU methods: check from inside the container that torch has kernels for the GPU
  (`torch.cuda.get_arch_list()`); an old torch can return wrong values silently.
- Divergence log in DEVIATIONS.md: nondeterminism (approximate kNN, randomized PCA,
  Louvain/Leiden, stochastic training, unseeded sampling, version drift), original quirks kept,
  leaks, paper-vs-code mismatches. Seed what you can and record seeds.
- A method that used held-out data in the original (validation on evaluated perturbations,
  test labels as classes, …): reproduce it through an extra optional input that the workflow
  passes only to components flagged in `info` (e.g. `info.uses_heldout_cells: true`), ⚠ in
  DEVIATIONS. *Why:* faithful, yet every other method stays leak-free and the leak is visible.
- A method the original ran only on some datasets still runs on every dataset in OP: log it
  (DEVIATIONS A) and drop the extra results when comparing with the paper.
- Original bugs that change what a method sees (e.g. an id mapping that drops most genes): keep
  them (`faithful`, ⚠), report the size of the effect on the test data (counts), and offer the
  fix as a variant question at the check-in.
- After every method added: rerun the local workflow and `check_controls.py`, then commit; note
  build/test/run times in the usage log (they size the full run).

## Phase 4 — report and stop
`notes/REPORT.md`: first "Possible decisions to make" (`decisions.py checkin`), then per
component status (runs / test passes / untested / parked + why), the deviations, open questions,
what the full run will need (datasets, hardware, time estimates), usage totals. Add a memory entry
pointing to it. Stop; full data and full runs come later with the user.
Later, after a full run and only when the user asks: compare with the paper's results in a
script-rendered HTML report (skill `reproduction-report`); `REPORT.md` stays the port's status report.

## Moving to another machine (hand-over)
- One table per dataset in the notes: source (URL, record, sha256), local path and size, the
  script that re-creates it, what must be copied because it can't be re-created.
- Pack: notes (incl. `memory/`), the task repo as a git bundle (+ uncommitted diff), evaluation
  scripts, `.claude/`, small result files the reports need (`score_uns.yaml`, `trace.txt`,
  `report/`). Leave out what scripts re-create: downloads, test resources whose creation script
  re-downloads its sources, `work/`, `target/`, images, venvs, clones of public repos (record
  their commits).
- Write the resume point (phase, next 3 steps, blockers) into `STATUS.md` before packing;
  checksum the archives. On the new machine: unpack, re-link the memory folder, re-clone at
  the recorded commits, rebuild images, `check_machine.sh`.

## Loop mode (self-paced `/loop`)
- One iteration = read `STATUS.md` → do the next step (or a few small ones) → update `STATUS.md`
  (+ DECISIONS / QUESTIONS / usage log at milestones) → `ScheduleWakeup`.
- Long jobs (image builds, workflow runs): run in the background with an unbuffered log
  (`python -u`, `tee`), and let the harness notify you; schedule a long fallback wake-up (≥ 20 min),
  not short polls.
- Gate any unattended chain on **exit codes**, never on grepping a log for a marker, and give each
  step a timeout. *Why:* a pre-check with buffered output once hung for hours while the run behind it
  waited on a log line forever.
- Blocked on the user: write the question to `QUESTIONS.md`, continue with other unblocked steps;
  if none remain, end the loop and say what is needed. In automatic mode only the "never decided
  automatically" list blocks.
- Don't edit a script while a background run uses it (a run once failed with exit 127 that way).
- End the loop at the end of phase 4.

## Decisions and assumptions
- Terse chat, explicit assumptions: list platform/strategy assumptions and log them.
- Interactive mode: decide with the user; reversible local things yourself, logged "to review".
  Automatic mode: see "Decision mode" above. Always log with `decisions.py add` so the check-in
  list is complete.
- Outward-facing actions (push, PR, issue, org repo, registry/LaminDB upload) always wait for the user.

## Memory split
- General porting lessons vs facts about this benchmark: never mix. Benchmark facts (datasets,
  methods, quirks, decisions, run times) go to this project's notes/memory. A general rule only
  changes when the lesson is general; write it imperative, with the why, skill-ready.

## Usage log (`notes/usage_log.md`)
One row per session: date, session id, model, harness, wall time, API calls, tokens (input /
cache write / cache read / output), subagent tokens and time; plus a table of main compute steps
(builds, runs) with times. Tokens: run `python3 .claude/skills/op-port-workflow/scripts/usage_from_transcript.py`
(sums `message.usage` of the project's session transcripts, deduplicated by message id). Update at
milestones (end of each phase), not every step.

## Parallel ports of the same paper
- Compare before merging anything, in this order: data source file, filters before the split,
  split branch per dataset, evaluated set, whether the API can feed every paper method, which
  methods and metrics run, execution evidence (viash test, Nextflow run), blindness.
- Choose the base by fidelity and API capacity, not by size. Take over the other port's useful
  parts (description, extra metrics, quick tests) with credit; drop duplicates; map its deviation
  IDs to yours in `notes/COMPARISON_<who>.md`; worked example: `references/port_comparison_genetic_perturbation_2026-12-11.md`.
- Clone the other port **outside** the project, and don't open its paper-comparison outputs
  (`results/`, `paper_vs_*`): they hold the paper's values and the blind hook doesn't cover them.
- Adding the other porter to `_viash.yaml` authors, choosing the org repo and archiving the other
  repo are agreed with that porter: outward-facing, never automatic.

## Repo and authors
- Task repo (`new_port.sh --task`): copy `openproblems-bio/task_template` without history,
  `git init -b main`, add `common/` as submodule
  (`https://github.com/openproblems-bio/common_resources.git`), record its commit. Name
  `task_<snake_name>`, agreed with the user (automatic: the paper's task in snake case, checked
  against existing `openproblems-bio/task_*` names).
- `_viash.yaml` authors: paper first author `[author]`, last author `[author]`, porter last
  `[author, maintainer]`; emails only from the paper's correspondence info, never guessed.
- `DEVIATIONS.md` (three sections: A port vs original, B port vs OP conventions, C local
  environment); a row as soon as a mismatch appears; don't list things that match.
- Provenance script per dataset family; only its outputs ever get uploaded.
