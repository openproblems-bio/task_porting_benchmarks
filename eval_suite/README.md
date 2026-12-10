# `eval_suite` — Open Problems Benchmark Porting Evaluation Metrics

Standalone, zero-coupling metrics and grading suite (`op_eval`) for evaluating any ported Open Problems v2 benchmark repository across three cleanly separated reporting entities.

## What It Measures (3-Entity Reporting Model)

### Entity 1 — Deterministic Porting Fidelity (Gated by Completion & Non-Compensatory Integrity)
1. **OP Correctness & Integrity (`op_eval/evaluators/op_correctness.py`, `port_verifier.py`)**
   - Static Open Problems contract checks (`_viash.yaml`, `common/`, `src/api/*.yaml`, component `config.vsh.yaml`).
   - Leakage & anti-shortcut checks (static `--input_solution` / unsupervised label leakage, AST anti-shortcut checks, runtime train/test split disjointness, license hygiene, `.metric_lock.sha256`).
   - Grader-owned execution (`--run-viash`: `viash ns build`, `viash ns test`, fresh Nextflow run with `trace.txt` provenance) and control bracketing / min-max rescaling diagnostics.
2. **Deterministic Scientific Fidelity (`parity_evaluator.py`, `control_invariants.py`, `reference_oracle.py`)**
   - **Publication Parity (`parity_evaluator.py`)**: compares executed benchmark scores against the original paper's canonical metrics in `reported_results.json`. On `--execution-tier full`, scores `(rank + value/ratio + coverage) / 3` (Kendall $\tau$, Spearman $\rho$, pairwise concordance, Top-1, tier monotonicity, value tolerance, dimensionless ratio error, coverage). On `--execution-tier smoke`, scores `(value/ratio + coverage) / 2` so tiny CI subsets do not inject small-$N$ rank noise, while still reporting smoke $\tau$/$\rho$ transparently.
   - **Real-Data Deterministic Control Invariants (`control_invariants.py`)**: verifies exact analytical bounds on positive identity controls (`ground_truth`, `perfect_integration`) and zero-variance deterministic control alignment (`zeros`, `replicate_control`, `context_gene_mean`) directly on real executed scores.
   - **Method Sanity & Anti-Cheat Probes (`reference_oracle.py:run_method_sanity_probe`)**: runtime input perturbation sensitivity and unsupervised label-invariance cheating checks.
   - *(Optional Diagnostics Only, Excluded from Scalar `Sci`)*: synthetic fixed-input metric fixtures (`reference_metric_oracle`, layout-agnostic via `config.vsh.yaml -> info.metrics[].name`) and Gate 0 `paper_spec.yaml` sanity (`diagnostics.gate0_extraction_sanity`).
3. **Discrepancy Rigor (`discrepancy_monitor.py`) & Same-Dataset OP Reference Similarity (`benchmark_similarity.py`)**
   - Automated root-cause discrepancy attribution and `DEVIATIONS.md` accountability audit.
   - Structural API/component/schema Jaccard similarity and same-dataset quantitative concordance (Kendall $\tau$, Spearman $\rho$, MAE) against a human reference Open Problems port (`human_reference_scores.yaml`) when available.

### Entity 2 — Standalone Cross-Vendor Code Audit (`llm_code_judge.py`)
- Blinded opposite-vendor code review (`claude` ↔ `agy` CLI or REST API) across 6 Methods-faithfulness dimensions with programmatic `file:line` citation verification and offline `--export-judge-bundle` / `--import-judge-json`. Reported independently as `summary_scores.scorecard_vector.cross_vendor_code_audit` (never mixed into deterministic `scientific_fidelity`).

### Entity 3 — Benchmark Health & Official Open Problems QC (`diagnostics.benchmark_health`)
- Separates intrinsic benchmark properties from agent porting quality: control-bracketing summary, official Open Problems native `report/quality_control.json` ingestion (`pass/warn/error` counts across Metadata, Raw results, and positive/negative Control Scaling), gameable metrics, and known upstream defects / environment deviations.

See [`ISOLATION.md`](ISOLATION.md) for the oracle isolation rules and [`tasks/template/eval_pack.example.yaml`](tasks/template/eval_pack.example.yaml) for the Eval Pack schema.

## Quickstart

### 1. Install & Run Unit Tests

```bash
cd eval_suite
uv sync
uv run python -m unittest discover -s suite_tests -v
```

### 2. Grade a Ported Repository

```bash
export OP_EVAL_ORACLE_ROOT=/path/to/private_oracles

# Full execution + grading (builds & runs Viash/Nextflow locally):
uv run python -m op_eval.grade_port \
  --eval-pack /path/to/task_eval_pack.yaml \
  --repo-dir /path/to/ported_task_repo \
  --run-viash \
  --execution-tier smoke \
  --no-auto-judge \
  --out-dir eval_results/run_001

# Fast offline grading against an already-executed benchmark results dir (with trace.txt + score_uns.yaml):
uv run python -m op_eval.grade_port \
  --eval-pack /path/to/task_eval_pack.yaml \
  --repo-dir /path/to/ported_task_repo \
  --smoke-results-dir /path/to/results_dir \
  --no-auto-judge \
  --out-dir eval_results/run_001
```

Outputs written to `--out-dir`:
- `eval_result.json` — full structured scorecard (`op_eval.eval_result.v2`)
- `discrepancies.json` — root-cause discrepancy log
- `eval_summary.md` — human-readable 3-Entity summary report

### 3. Aggregate Multiple Graded Runs

```bash
uv run python -m op_eval.reporting.aggregate_benchmark \
  --inputs eval_results/ \
  --out-dir eval_results/summary
```
