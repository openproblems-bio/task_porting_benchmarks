---
name: paper-intake
description: Question checklist for the start of a benchmark port - read the paper and original code (never results), then ask the user every meaningful question in one round about scope, versions, data, ground truth, methods, metrics, controls, infrastructure and autonomy - or, in automatic mode, answer each with the match-the-original default and log it for review.
---

# Paper intake

## Before asking
1. Read the paper's sections on datasets, ground truth, methods (and their settings), metrics.
   **Never** results, figures, rankings, discussion of who wins, or result files in the code repo.
   Tell subagents the same. *Why:* the port must not be tuned towards known numbers.
2. Find the original code (paper's code availability) and the commit closest to publication.
   Skim its workflow (Snakemake/Nextflow/scripts) for: datasets used, parameter grids, metric code.
3. Draft `notes/SPEC.md` (datasets, ground truth, methods + grids, metric formulas, discrepancies).
4. Only ask what the paper/code can't answer; say what you already found.

## Questions (one round; group them; give your recommendation for each)
**Scope and versions**
- Port only the original benchmark (v1, faithful), or also an updated one (v2)? Which comes first?
- Which datasets / methods / metrics are in scope for this port? Anything to park?
- Task name (`task_<snake_name>`)? Who is the porter (author + maintainer)?

**Data and ground truth** (see `data-and-ground-truth-checks`)
- What exactly is the ground truth (per unit scalar, label, matrix, graph)? Where does it live? Is it
  derived per run or precomputed? Is there a matrix-level ground truth (enables a real positive control)?
- Does the data fit OP's standard dataset? What extra inputs do methods need?
- Test data: is there a public small dataset with the needed fields, or should I simulate one?
- Data isolation on/off (structure-only inspection, no ground-truth values printed)?

**Methods**
- Original versions/containers available? Which methods need a GPU? Pin paper versions or use current?
- Pretrained weights per method: public scriptable link (figshare, HF, single Drive file), or
  login/folder share/WeChat drive/"on request", or a separate model licence? Those need the
  user (download by hand or park); ask now, not when the method is reached.
- Methods that use held-out data, run only on some datasets, or depend on another method's
  outputs/caches (found in the code reading): reproduce or fix?
- Methods' inputs: anything that could leak ground truth (labels, annotations stored with the data)?

**Metrics and controls**
- Metrics needing external trained models/references or expensive per-run steps: keep, replace, park?
- Controls: which positive/negative controls exist; may I add standard OP ones?

**Infrastructure and autonomy**
- Machine: CPUs/RAM/GPU available for local trials? Time limits?
- LaminDB/registry: deferred until the port works (default)?
- Loop mode: which decisions may I take alone (default: reversible local ones, logged for review)?
  Local git commits as checkpoints OK?

Record every answer in `notes/DECISIONS.md`; unanswered ones stay in `notes/QUESTIONS.md` with
the default you'll use meanwhile.

## Automatic mode (`notes/MODE` = automatic): no question round
Do the "Before asking" steps, then log one decision per question with
`decisions.py add --kind faithful|forced|local --question "<question>"` using these defaults, and
continue. The user reviews them at the check-in (`decisions.py checkin`).

| Question | Automatic default |
|---|---|
| v1 / v2 | v1 only (faithful); note v2 ideas as alternatives |
| Scope | everything the paper benchmarks (all datasets, methods incl. variants, metrics); park only what hits the "never automatic" list (logins, licences, multi-day compute) |
| Task name | `task_<paper's task in snake case>`, not clashing with an existing `openproblems-bio/task_*` |
| Porter / authors | paper authors as authors; porter = the git identity of the task repo if set, else blocker |
| Ground truth | exactly the original's definition and where it computes it; processor computes it |
| Data fit / extra inputs | task-specific loader of the original's data source; extra inputs as optional API fields |
| Test data | small subset of the original's public data (seeded); simulate only if none downloads |
| Versions | the original's pinned versions (environment files, paper); unpinned → last release before the paper's code commit; GPU incompatibility → minimal bump (`forced`) |
| Leaks in the original | reproduce, flag ⚠, optional input only for the flagged methods (`faithful`) |
| Weights not downloadable by script / separate licence | blocker in QUESTIONS (never automatic); port the other methods |
| Expensive / external metrics | keep if public and runs on the test data, else park as blocker |
| Controls | the original's + standard OP positive/negative so every metric is defined |
| Machine | what `check_machine.sh` finds; test data only |
| LaminDB / pushes | deferred (never automatic) |
| Local commits | yes, as checkpoints, with the repo-local identity if set |

*Why:* the defaults are what the original did; every deviation from it stays visible in
DEVIATIONS.md and the check-in list, so the user can change course in one review.
