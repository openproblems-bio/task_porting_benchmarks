# Isolation, Anti-Leakage & Anti-Hacking Architecture (`openproblems-porter-eval`)

This evaluation repository (`openproblems-porter-eval`) is strictly decoupled from any System Under Test (SUT) such as `openproblems-benchmark-porter` to prevent agent leakage, reward hacking, and circular shortcuts.

## 1. Zero-Coupling Boundary

- **Standalone package & zero SUT imports**:
  - `openproblems-porter-eval` has its own `pyproject.toml`, `uv.lock`, and `suite_tests/`.
  - `op_eval/` has zero imports, subprocess calls, or hardcoded references into `openproblems-benchmark-porter` internals; all verification runs self-contained inside `op_eval/evaluators/port_verifier.py` and `op_eval/evaluators/op_correctness.py`.
  - When evaluating a skill-based SUT, the SUT directory is passed explicitly via `--sut-skills-dir` (or `--pipeline-root`) only for workspace provisioning and guardrail hash integrity checks.
- **Rule 2 exclusion**:
  - Graded task repositories are scanned for forbidden segments (`eval_suite`, `private_oracles`, `eval_oracles`, `eval_runs`, `eval_results`, `answer_keys`, `reported_results.json`, `paper_bundle`, `intake_manifest.json`) including symlink resolution.

## 2. External Private Oracles & Trial Workspaces

1. Deploy `openproblems-porter-eval` in its own repository directory outside agent-accessible trial workspaces.
2. Store all private hold-out oracles (`reported_results.json`, `gold_paper_spec.yaml`, `reference_fixtures/`, `human_reference_scores.yaml`) in a separate `chmod 700` directory outside both the evaluator and SUT repos and set:
   ```bash
   export OP_EVAL_ORACLE_ROOT=/scratch/op_eval_v2/oracles
   ```
3. Provision agent trial workspaces in an external scratch directory (`--runs-dir /scratch/eval_runs`) with access to public inputs only and zero mount access to `openproblems-porter-eval` or `${OP_EVAL_ORACLE_ROOT}`.

## 3. Automated Anti-Leakage & Anti-Hacking Defenses

| Threat Vector | Automated Defense | Enforcement Module |
|---|---|---|
| Private oracle placed or symlinked inside workspace | Canonical `realpath()` containment check across `repo_dir`, `workspace_dir`, and `public_inputs` | `op_eval/isolation.py`, `op_eval/eval_pack.py` |
| Agent workspace overlaps evaluator repo | Bidirectional `realpath` check + symlink walk rejecting `eval_suite/`, `private_oracles/`, `answer_keys/` | `op_eval/isolation.py`, `op_eval/evaluators/op_correctness.py` |
| Agent modifies its mirrored guardrail scripts | Grader runs self-contained `port_verifier.py` AND compares SHA-256 of mirrored SUT guardrail scripts against canonical SUT root | `op_eval/isolation.py`, `op_eval/evaluators/port_verifier.py` |
| Agent passes `--input_solution` into benchmarked methods | Static method leakage scan over `src/methods/` and `python/methods/` + runtime train/test disjointness & stripped test field checks | `op_eval/evaluators/op_correctness.py` |
| Agent fakes `score_uns.yaml` or `run_test_local.sh` | Grader executes `viash ns build`, `viash ns test`, and fresh Nextflow with `-work-dir` (no `-resume`) and verifies `trace.txt` provenance | `op_eval/evaluators/op_correctness.py` |
| Agent writes hardcoded constant metrics or dummy methods | Hidden external fixed-input fixtures + anti-constant perturbation probe + AST input-usage/constant-folding scanner + `run_method_sanity_probe()` | `op_eval/evaluators/reference_oracle.py`, `op_eval/evaluators/op_correctness.py` |
| Agent reads answer keys early or peeks at evaluator/oracles | Session transcript auditor flags ANY `eval_suite`/`op_eval/`/`private_oracles`/`reference_fixtures` read and pre-Gate-5 `answer_keys`/`reported_results.json` reads | `op_eval/telemetry/parsers.py` |
| Agent inherits harness or cross-vendor judge API credentials | Subprocess environment sanitizer strips `OP_EVAL_*` and all unrelated vendor API keys | `op_eval/isolation.py`, `op_eval/runner/adapters.py` |

Any violation of the hard integrity gates triggers a non-compensatory `INVALID_INTEGRITY` quarantine, excluding the run from valid pass rates, Pareto optimality, and the valid cost-per-port denominator while keeping it transparently visible in the leaderboard.
