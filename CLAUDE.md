# Porting a paper benchmark to OpenProblems — project instructions

This folder ports **one** published benchmark (the paper the user hands over at the start) to
OpenProblems v2 (OP). It starts from scratch: no task repo, no data, no prior notes. The
general know-how is in the project skills; load them before acting:

| Skill | Use it for |
|---|---|
| `op-port-workflow` | the phases below in detail, loop mode, notes layout, usage log |
| `paper-intake` | the question round on the paper (phase 0) |
| `op-platform-reference` | OP task template, viash, Nextflow, containers, R/Python interop, LaminDB |
| `data-and-ground-truth-checks` | ground-truth design, test data, the pre-run dataset check |
| `reproduction-report` | later, on request: script-rendered report comparing a full run with the paper's results |

## Phases (stop at the end of phase 4)

0. **Intake.** Read the paper (methods, datasets, ground truth, metrics; never results) and the
   original code. Ask the user every meaningful question in one round (`paper-intake`).
   Record answers in `notes/DECISIONS.md`.
1. **Test data first.** Get a small dataset with the fields the benchmark needs: download a
   suitable public one, or simulate one if nothing fits (acceptable). Run the scripted ground-truth
   and structure check on it before anything else uses it.
2. **Vertical slice.** Task repo from the template → API files → processor → one negative and one
   positive control → **one method + one metric** → local workflow run on the test data.
3. **Scale up** to all methods and all metrics of the paper (plus the controls the gap analysis
   asks for), each run on the test data, `viash test` green, local workflow run green.
4. **Report and stop.** Write `notes/REPORT.md` (what runs, what doesn't, deviations, open
   questions, compute and token usage) and a memory entry pointing to it. **Then stop.** Getting
   the full datasets and the full local run are decided with the user later.

## Working mode

- **Decision mode** (`notes/MODE`, default interactive): if the user says "automatic mode", run
  `python3 .claude/skills/op-port-workflow/scripts/decisions.py mode automatic`. Then don't ask:
  match the original benchmark even where it is not ideal, flag it (⚠ DEVIATIONS.md) and log every
  decision with `decisions.py add`; report them only at check-ins as "Possible decisions to make"
  (`decisions.py checkin`). The never-automatic list in `op-port-workflow` still blocks.
- New benchmark folder: `.claude/skills/op-port-workflow/scripts/new_port.sh <dir> [--mode automatic]`.
- Guards: `.claude/settings.json` asks before pushes/PRs/uploads and runs
  `.claude/hooks/blind_guard.py`, which denies reads of the result paths in
  `.claude/blind_paths.txt`. Add the original repo's result folders there in phase 0.

- After phase 0 the user may start a self-paced loop (`/loop` without an interval). Each
  iteration: read `notes/STATUS.md`, do the next step, update `STATUS.md`, schedule the next
  wake-up; end the loop (`stop: true`) at the end of phase 4 or when every remaining step is
  blocked on the user. Details in `op-port-workflow`.
- Decide reversible, local things yourself and log each in `notes/DECISIONS.md` (decision, why,
  alternatives) for the user to review. Put questions that block you in `notes/QUESTIONS.md` and
  keep working on unblocked steps.
- Never do outward-facing things without the user: no pushes, PRs, issues, org repos, registry or
  LaminDB uploads. Local git commits in the task repo are fine as checkpoints.
- Blind to results: never read the paper's results, figures, rankings, or result files in the
  original code repo.
- Keep `notes/usage_log.md` up to date at each milestone.
- Memory: project facts in `notes/memory/` (linked from Claude's memory folder). Keep general
  porting lessons separate from facts about this benchmark (see `op-port-workflow`).
