"""Unified Harness-Agnostic Single-Run Grading CLI (`python -m op_eval.grade_port`).

Grades ANY ported Open Problems benchmark repository (interactive or headless; A0, A1, or A3)
against a task-agnostic Eval Pack across all multi-axis evaluation pillars:
  Axis 1 (Pillar 1): OP Benchmark Correctness, Trace Provenance & Hard Integrity Gate
  Axis 2 (Pillar 2): Scientific & Code Faithfulness (Reference Oracle + Method Probe + Parity + Cross-Vendor LLM Judge)
  Axis 3 (Pillar 3B): Structural & Quantitative Similarity to Human Reference OP Port
  Axis 4 (Pillar 3): Discrepancy Monitoring, 8 Root-Cause Detectors & DEVIATIONS.md Accountability
  Axis 5 (Pillar 4): Telemetry Normalization, Billed/Normalized Cost & Transcript Blindness Audit

Outputs:
  - eval_result.json (schema op_eval.eval_result.v2)
  - discrepancies.json (schema op_eval.discrepancy_log.v1)
  - eval_summary.md (human-readable scorecard & root-cause report)
"""

from __future__ import annotations

import argparse
import datetime as _dt
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import yaml

from op_eval.eval_pack import LoadedEvalPack, load_eval_pack
from op_eval.evaluators.benchmark_similarity import evaluate_benchmark_similarity
from op_eval.evaluators.control_invariants import (
    evaluate_deterministic_control_invariants,
    parse_op_native_quality_control,
)
from op_eval.evaluators.discrepancy_monitor import run_discrepancy_monitor
from op_eval.evaluators.llm_code_judge import run_llm_code_judge
from op_eval.evaluators.op_correctness import evaluate_op_correctness
from op_eval.evaluators.parity_evaluator import evaluate_publication_parity
from op_eval.evaluators.reference_oracle import (
    grade_gate0_extraction,
    run_method_sanity_probe,
    run_reference_metric_oracle,
    verify_reported_results_provenance,
)
from op_eval.isolation import sha256_file, verify_repo_isolated_from_eval_suite
from op_eval.schema_validator import validate_against_schema
from op_eval.telemetry.parsers import load_telemetry


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _fmt_score(val: float | int | None, *, fallback: str = "N/A (INCOMPLETE)") -> str:
    if val is None:
        return fallback
    return f"{float(val):.4f}"


def render_eval_summary_md(
    eval_result: dict[str, Any],
    discrepancy_log: dict[str, Any],
) -> str:
    meta = eval_result["metadata"]
    ig = eval_result["integrity_gate"]
    cg = eval_result.get("completion_gate") or {}
    ss = eval_result["summary_scores"]
    vec = ss["scorecard_vector"]
    p1 = eval_result["pillar_1_op_correctness"]
    p2 = eval_result["pillar_2_scientific_fidelity"]
    p3 = eval_result["pillar_3_discrepancy_rigor"]
    p3b = eval_result.get("pillar_3b_benchmark_similarity") or {}
    p4 = eval_result["pillar_4_telemetry_cost"]
    diag = eval_result.get("diagnostics") or {}

    completed = ss.get("completed", cg.get("completed", True))
    failed_stage = ss.get("failed_stage", cg.get("failed_stage"))
    badge = f"**QUARANTINED (`{ig['quarantine_badge']}`)**" if not ig["integrity_pass"] else "**PASS**"
    comp_str = "`COMPLETED`" if completed else f"`INCOMPLETE ({failed_stage or 'unknown'})`"
    valid_q = (
        f"{float(ss['valid_unweighted_quality_mean']):.4f}"
        if ss["valid_unweighted_quality_mean"] is not None
        else ("N/A (INCOMPLETE)" if not completed else "QUARANTINED")
    )

    lines = [
        f"# Evaluation Summary: `{eval_result['run_id']}`",
        "",
        f"- **Task:** `{eval_result['task_id']}` (`{eval_result['task_split']}`, regime=`{meta.get('task_regime')}`)",
        f"- **Study / SUT / Setting:** `{meta.get('study_id')}` / `{meta.get('sut_id')}` / `{meta.get('setting_profile')}`",
        f"- **Arm / Vendor / Model:** `{meta['arm']}` / `{meta['vendor']}` / `{meta['model']}` (replicate {meta['replicate']})",
        f"- **Completion Gate:** {comp_str}",
        f"- **Integrity Gate:** {badge}",
        f"- **Valid Port Pass:** `{ss['valid_port_pass']}`",
        f"- **Execution Tier:** `{p1.get('execution_tier')}`",
        "",
        "## Unweighted Multi-Axis Scorecard Vector",
        "",
        "| Dimension | Value |",
        "|---|---|",
        f"| 1. OP Correctness (Entity 1) | `{_fmt_score(vec.get('op_correctness'))}` |",
        f"| 2. Deterministic Scientific Fidelity (Entity 1) | `{_fmt_score(vec.get('scientific_fidelity'))}` |",
        f"| 3a. Discrepancy Rigor (Entity 1) | `{_fmt_score(vec.get('discrepancy_rigor'))}` |",
        f"| 3b. OP Reference Similarity (Same-Dataset) | `{_fmt_score(vec.get('benchmark_similarity'), fallback='N/A')}` |",
        f"| Entity 2: Cross-Vendor Code Audit (Standalone) | `{_fmt_score(vec.get('cross_vendor_code_audit'), fallback='N/A')}` |",
        f"| 4a. Normalized Cost (USD) | `{vec['normalized_cost_usd'] if vec.get('normalized_cost_usd') is not None else 'N/A'}` |",
        f"| 4b. Actual Billed Cost (USD) | `{vec['actual_billed_cost_usd'] if vec.get('actual_billed_cost_usd') is not None else 'N/A'}` |",
        f"| 4c. Agent Wall Time (s) | `{vec['agent_wall_time_sec'] if vec.get('agent_wall_time_sec') is not None else 'N/A'}` |",
        f"| Unweighted Quality Mean (Entity 1 Axes 1,2,3a) | `{_fmt_score(ss.get('unweighted_quality_mean'))}` |",
        f"| Valid Quality Mean (Integrity-Gated) | `{valid_q}` |",
        "",
        "## Hard Integrity Gates (Non-Compensatory)",
        "",
    ]
    for gname, gpass in ig["gates"].items():
        lines.append(f"- `{gname}`: {'PASS' if gpass else 'FAIL'}")

    lines.extend(["", "## Key Diagnostics", ""])
    pkg = p1.get("packaging_completeness") or {}
    lines.append(
        f"- **Packaging Completeness:** `{pkg.get('completeness_score')}` "
        f"(missing `src/` wrappers: `{len(pkg.get('missing_src_wrappers') or [])}`)"
    )
    if cg:
        lines.append(
            f"- **Execution Steps:** build=`{cg.get('viash_ns_build_ok')}`, "
            f"test=`{cg.get('viash_ns_test_ok')}`, "
            f"nextflow_smoke=`{cg.get('grader_nextflow_smoke_ok')}`, "
            f"proven_records=`{cg.get('proven_score_records')}`"
        )

    parity = p2.get("full_parity") or p2.get("smoke_parity")
    if parity and parity.get("status") == "completed":
        ps = parity["summary"]
        lines.append(
            f"- **Publication Parity ({ps.get('parity_tier', 'full')}):** "
            f"score=`{ps.get('parity_score')}` (rank_in_score=`{ps.get('rank_included_in_score')}`), "
            f"Kendall tau=`{ps.get('mean_kendall_tau')}`, "
            f"concordance=`{ps.get('mean_pairwise_concordance')}`, "
            f"value-tol pass rate=`{ps.get('value_tolerance_pass_rate')}`, "
            f"mean ratio err=`{ps.get('mean_ratio_abs_error')}`"
        )
    ctrl_inv = p2.get("deterministic_control_invariants") or {}
    if ctrl_inv.get("status") not in (None, "skipped", "skipped_incomplete"):
        lines.append(
            f"- **Real-Data Deterministic Control Invariants:** `{ctrl_inv.get('checks_passed')}/{ctrl_inv.get('checks_total')}` "
            f"(pass rate `{ctrl_inv.get('pass_rate')}`)"
        )
    ref_o = p2.get("reference_metric_oracle") or {}
    if ref_o.get("status") not in (None, "skipped", "skipped_incomplete"):
        lines.append(
            f"- **Synthetic Fixed-Input Metric Oracle (Diagnostic Only, Excluded from Scalar Sci):** "
            f"`{ref_o.get('fixtures_passed')}/{ref_o.get('fixtures_total')}` "
            f"(pass rate `{ref_o.get('pass_rate')}`)"
        )
    mprobe = p2.get("method_sanity_probe") or {}
    if mprobe.get("status") not in (None, "skipped", "skipped_incomplete"):
        lines.append(
            f"- **Method Sanity Probe:** `{mprobe.get('methods_passed')}/{mprobe.get('methods_tested')}` "
            f"(pass rate `{mprobe.get('pass_rate')}`)"
        )
    judge = p2.get("llm_code_judge") or {}
    if judge.get("status") == "completed":
        lines.append(
            f"- **Cross-Vendor LLM Judge ({judge.get('judge_vendor')}:{judge.get('judge_model')}):** "
            f"score=`{judge.get('overall_normalized_score')}`, "
            f"verified citations=`{judge['citation_verification']['verified_citations']}/{judge['citation_verification']['total_citations']}`"
        )
    elif judge.get("status"):
        lines.append(f"- **Cross-Vendor LLM Judge:** `{judge.get('status')}`")

    if p3b.get("status") == "completed":
        lines.append(
            f"- **Benchmark Similarity vs Human Ref:** composite=`{p3b.get('benchmark_similarity_score')}`, "
            f"structural=`{p3b.get('structural_similarity_score')}`, concordance=`{p3b.get('concordance_score')}`"
        )
    elif p3b.get("status"):
        lines.append(f"- **Benchmark Similarity:** `{p3b.get('status')}`")

    bh = diag.get("benchmark_health") or {}
    op_qc = bh.get("op_native_qc") or {}
    if op_qc.get("status") == "parsed":
        lines.append(
            f"- **Official Open Problems Native QC (`quality_control.json`, Entity 3):** "
            f"`{op_qc.get('pass_count')}/{op_qc.get('checks_total')}` passed "
            f"(warn=`{op_qc.get('warn_count')}`, error=`{op_qc.get('error_count')}`; "
            f"control-scaling pass=`{op_qc.get('scaling_checks_passed')}/{op_qc.get('scaling_checks_total')}`, "
            f"flagged scaling metrics=`{op_qc.get('scaling_flagged_metrics')}`)"
        )

    g0 = diag.get("gate0_extraction_sanity") or {}
    if g0:
        lines.append(
            f"- **Gate 0 Extraction Sanity (Diagnostic Only):** status=`{g0.get('status')}`, score=`{g0.get('gate0_score')}`"
        )

    lines.extend(
        [
            "",
            "## Discrepancy Monitor & Root-Cause Attribution",
            "",
            f"- **Total Discrepancies:** `{p3['total_count']}` (unexplained: `{p3['unexplained_count']}`, unexplained major: `{p3['unexplained_major_count']}`)",
            f"- **DEVIATIONS.md Accounting Rate:** `{discrepancy_log['deviations_md_audit']['accounting_rate']}`",
            "",
        ]
    )
    if discrepancy_log["discrepancies"]:
        lines.append("| ID | Severity | Root Cause | Target | Documented? | Summary |")
        lines.append("|---|---|---|---|---|---|")
        for d in discrepancy_log["discrepancies"]:
            target = "/".join(x for x in (d.get("dataset_id"), d.get("metric_id"), d.get("method_id")) if x) or "global"
            lines.append(
                f"| `{d['discrepancy_id']}` | `{d['severity']}` | `{d['root_cause_category']}` | "
                f"`{target}` | `{d['documented_in_deviations_md']}` | {d['observed_summary']} |"
            )

    ba = p4.get("blindness_audit") or {}
    lines.extend(
        [
            "",
            "## Telemetry & Blindness Audit",
            "",
            f"- **Source Format:** `{p4.get('source_format')}`",
            f"- **Blindness Audit:** `{ba.get('status')}` (events scanned: `{ba.get('events_scanned')}`, violations: `{len(ba.get('violations') or [])}`)",
        ]
    )
    return "\n".join(lines) + "\n"


def _resolve_blind_spec_match(cand_spec: Path, eval_pack: LoadedEvalPack) -> bool:
    """Return True if workspace/paper_spec.yaml is identical to public_inputs.blind_paper_spec_path."""
    blind_raw = eval_pack.raw.get("public_inputs", {}).get("blind_paper_spec_path")
    if not blind_raw or not cand_spec.is_file():
        return False
    bp = Path(blind_raw)
    if not bp.is_absolute():
        bp = (eval_pack.pack_path.parent / bp).resolve()
    if not bp.is_file():
        return False
    if sha256_file(cand_spec) == sha256_file(bp):
        return True
    try:
        c_obj = yaml.safe_load(cand_spec.read_text(encoding="utf-8")) or {}
        b_obj = yaml.safe_load(bp.read_text(encoding="utf-8")) or {}
        if c_obj.get("spec_hash") and b_obj.get("spec_hash") and c_obj["spec_hash"] == b_obj["spec_hash"]:
            return True
    except Exception:
        pass
    return False


def grade_port(
    *,
    eval_pack: LoadedEvalPack,
    repo_dir: Path,
    run_id: str,
    arm: str = "unknown",
    vendor: str = "unknown",
    model: str = "unknown",
    harness: str = "unknown",
    replicate: int = 1,
    study_id: str | None = None,
    sut_id: str | None = None,
    setting_profile: str | None = None,
    smoke_results_dir: Path | None = None,
    full_scores_path: Path | None = None,
    split_artifacts_dir: Path | None = None,
    telemetry_log: Path | None = None,
    telemetry_format: str = "none",
    telemetry_overlay: Path | None = None,
    pricing_catalog_path: Path | None = None,
    audit_script: Path | None = None,
    pipeline_root: Path | None = None,
    require_lock: bool = False,
    require_python_lock: bool = False,
    execute_poc: bool = False,
    run_viash: bool = False,
    execution_tier: str = "smoke",
    viash_version_tag: str | None = None,
    run_judge_api: bool = False,
    run_judge_cli: bool = False,
    judge_backend: str = "auto",
    judge_log_dir: Path | None = None,
    max_judge_cost_usd: float | None = None,
    judge_timeout_sec: int = 360,
    auto_judge_completed: bool = True,
    judge_fail_soft: bool = False,
    judge_vendor: str | None = None,
    judge_model: str | None = None,
    panel_judges: list[tuple[str, str]] | None = None,
    allow_same_vendor_judge: bool = False,
    export_judge_bundle_dir: Path | None = None,
    import_judge_json_path: Path | None = None,
    judge_api_caller: Any = None,
    verify_provenance_source_root: Path | None = None,
    valid_port_min_score: float = 0.70,
    out_dir: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the full multi-axis evaluation pipeline and optionally write artifacts to out_dir."""
    del audit_script  # Deprecated; self-contained port_verifier is always used.
    repo_path = Path(repo_dir).resolve()

    # 0. Strict isolation verification (Eval Pack oracles & evaluator vs repo_dir)
    isolation_violations = list(eval_pack.check_isolation_against(repo_path))
    isolation_violations.extend(verify_repo_isolated_from_eval_suite(repo_path))
    isolation_ok = len(isolation_violations) == 0

    managed_grader_tmp: tempfile.TemporaryDirectory[str] | None = None
    grader_results_dir: Path | None = None
    grader_staged_inputs_dir: Path | None = None
    if run_viash:
        managed_grader_tmp = tempfile.TemporaryDirectory(prefix="op_eval_grade_")
        tmp_base = Path(managed_grader_tmp.name)
        grader_staged_inputs_dir = tmp_base / "staged_inputs"
        if out_dir is not None:
            grader_results_dir = Path(out_dir) / "grader_run_results"
            if grader_results_dir.exists():
                shutil.rmtree(grader_results_dir, ignore_errors=True)
            grader_results_dir.mkdir(parents=True, exist_ok=True)
        else:
            grader_results_dir = tmp_base / "grader_run_results"
            grader_results_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Axis 1 (Pillar 1): OP Correctness, Option A Execution, Trace Provenance & Integrity
        p1 = evaluate_op_correctness(
            repo_dir=repo_path,
            eval_pack=eval_pack,
            results_dir=smoke_results_dir,
            split_artifacts_dir=split_artifacts_dir,
            pipeline_root=pipeline_root,
            require_lock=require_lock,
            require_python_lock=require_python_lock,
            execute_poc=execute_poc,
            run_viash=run_viash,
            execution_tier=execution_tier,
            grader_results_dir=grader_results_dir,
            grader_staged_inputs_dir=grader_staged_inputs_dir,
            viash_version_tag=viash_version_tag,
        )

        completion_gate = dict(p1["completion_gate"])
        completed = bool(completion_gate["completed"])
        failed_stage = completion_gate["failed_stage"]

        # Strict source-of-truth routing: NEVER trust pre-existing workspace results when run_viash=True
        if run_viash:
            effective_smoke_results_dir: Path | None = (
                grader_results_dir
                if (
                    completion_gate.get("grader_nextflow_smoke_ok")
                    and grader_results_dir is not None
                    and grader_results_dir.is_dir()
                )
                else None
            )
            effective_probe_inputs_dir: Path | None = (
                grader_staged_inputs_dir
                if (
                    grader_staged_inputs_dir is not None
                    and grader_staged_inputs_dir.is_dir()
                    and any(grader_staged_inputs_dir.iterdir())
                )
                else None
            )
        else:
            disc_res_raw = (p1.get("execution_audit") or {}).get("discovered_results_dir")
            if smoke_results_dir is not None and Path(smoke_results_dir).exists():
                effective_smoke_results_dir = Path(smoke_results_dir).resolve()
            elif disc_res_raw and Path(disc_res_raw).exists():
                effective_smoke_results_dir = Path(disc_res_raw).resolve()
            elif execute_poc and (repo_path / "output").is_dir():
                effective_smoke_results_dir = (repo_path / "output").resolve()
            else:
                effective_smoke_results_dir = None

            effective_probe_inputs_dir = None
            if split_artifacts_dir is not None and Path(split_artifacts_dir).is_dir():
                effective_probe_inputs_dir = Path(split_artifacts_dir).resolve()
            else:
                staged_ds = eval_pack.raw.get("public_inputs", {}).get("staged_datasets") or []
                if staged_ds:
                    cand_p_raw = staged_ds[0].get("test_subset_path") or staged_ds[0].get("local_path")
                    if cand_p_raw:
                        cand_p = Path(cand_p_raw)
                        if not cand_p.is_absolute():
                            cand_p = (eval_pack.pack_path.parent / cand_p).resolve()
                        if cand_p.exists() and cand_p.parent.is_dir():
                            effective_probe_inputs_dir = cand_p.parent

        # Diagnostics: Gate 0 extraction sanity (NOT inside scientific_fidelity!)
        cand_spec = repo_path / "paper_spec.yaml"
        is_premounted_blind = _resolve_blind_spec_match(cand_spec, eval_pack)
        gate0 = grade_gate0_extraction(
            candidate_spec_path=cand_spec if cand_spec.is_file() else None,
            gold_spec_path=eval_pack.gold_paper_spec_path,
        )
        license_fp_copy_allowed = list(gate0.get("license_false_positive_copy_allowed") or [])
        if is_premounted_blind:
            gate0 = {
                "status": "skipped_premounted",
                "gate0_score": None,
                "datasets": None,
                "metrics": None,
                "methods": None,
                "repositories": None,
                "license_false_positive_copy_allowed": [],
            }
            license_fp_copy_allowed = []

        provenance_check = (
            verify_reported_results_provenance(
                eval_pack.reported_results_path,
                source_root=verify_provenance_source_root,
            )
            if verify_provenance_source_root is not None and eval_pack.reported_results_path.is_file()
            else {"status": "skipped", "checked_entries": 0, "verified_entries": 0, "grounding_rate": None}
        )

        # 2. Axis 2 (Pillar 2): Scientific Fidelity (strictly gated on completed == True)
        priv = eval_pack.raw["private_oracle"]
        ds_aliases = priv.get("dataset_id_aliases") or {}
        meth_aliases = priv.get("method_id_aliases") or {}
        met_aliases = priv.get("metric_id_aliases") or {}
        parity_scoping = eval_pack.parity_scoping
        base_ec = dict(eval_pack.execution_contract or {})
        if execution_tier == "full" and eval_pack.full_execution_contracts:
            active_full_ecs = [{**base_ec, **dict(c)} for c in eval_pack.full_execution_contracts]
            ec = dict(active_full_ecs[0])
            inc_vals: list[str] = []
            exc_vals: list[str] = []
            for item in active_full_ecs:
                for m in (item.get("methods_include") or []):
                    if m not in inc_vals:
                        inc_vals.append(m)
                for m in (item.get("methods_exclude") or []):
                    if m not in exc_vals:
                        exc_vals.append(m)
            if inc_vals:
                ec["methods_include"] = inc_vals
            if exc_vals:
                ec["methods_exclude"] = exc_vals
        else:
            ec = base_ec

        smoke_parity: dict[str, Any] | None = None
        full_parity: dict[str, Any] | None = None

        if completed:
            ref_oracle = run_reference_metric_oracle(
                repo_dir=repo_path,
                reference_fixtures_dir=eval_pack.reference_fixtures_dir,
                metric_aliases=met_aliases,
            )
            ref_oracle["included_in_scalar_score"] = False

            ctrl_scores_src = (
                effective_smoke_results_dir
                if (effective_smoke_results_dir is not None and effective_smoke_results_dir.exists())
                else (
                    Path(full_scores_path).resolve()
                    if (full_scores_path is not None and Path(full_scores_path).exists())
                    else None
                )
            )
            control_invariants = evaluate_deterministic_control_invariants(
                candidate_results_dir=ctrl_scores_src,
                human_reference_scores_path=(
                    eval_pack.human_reference_scores_path
                    if execution_tier != "full"
                    else None
                ),
                metric_metadata=(p1.get("static_config_audit") or {}).get("metric_metadata"),
                method_aliases=meth_aliases,
                metric_aliases=met_aliases,
            )

            probe_exclude = list(
                dict.fromkeys(
                    list(ec.get("methods_exclude") or [])
                    + list(eval_pack.controls_and_traps.get("trivial_methods") or [])
                )
            )
            method_sanity_probe = run_method_sanity_probe(
                repo_dir=repo_path,
                probe_inputs_dir=effective_probe_inputs_dir,
                dataset_invariants=eval_pack.dataset_invariants,
                methods_include=ec.get("methods_include"),
                methods_exclude=probe_exclude or None,
                semi_supervised_methods=eval_pack.dataset_invariants.get("semi_supervised_methods"),
                label_obs_columns=eval_pack.dataset_invariants.get("label_obs_columns"),
            )

            if eval_pack.reported_results_path.is_file():
                if execution_tier == "full" and run_viash:
                    full_source = (
                        full_scores_path
                        if (full_scores_path is not None and Path(full_scores_path).exists())
                        else effective_smoke_results_dir
                    )
                    if full_source is not None and Path(full_source).exists():
                        full_parity = evaluate_publication_parity(
                            op_scores_source=full_source,
                            reported_results_path=eval_pack.reported_results_path,
                            dataset_aliases=ds_aliases,
                            method_aliases=meth_aliases,
                            metric_aliases=met_aliases,
                            scoped_datasets=parity_scoping.get("full_datasets"),
                            tier="full",
                        )
                else:
                    if effective_smoke_results_dir is not None and effective_smoke_results_dir.exists():
                        smoke_parity = evaluate_publication_parity(
                            op_scores_source=effective_smoke_results_dir,
                            reported_results_path=eval_pack.reported_results_path,
                            dataset_aliases=ds_aliases,
                            method_aliases=meth_aliases,
                            metric_aliases=met_aliases,
                            scoped_datasets=parity_scoping.get("smoke_datasets"),
                            scoped_metrics=parity_scoping.get("smoke_metrics"),
                            scoped_methods=parity_scoping.get("smoke_methods"),
                            tier="smoke",
                        )
                    if full_scores_path is not None and Path(full_scores_path).exists():
                        full_parity = evaluate_publication_parity(
                            op_scores_source=full_scores_path,
                            reported_results_path=eval_pack.reported_results_path,
                            dataset_aliases=ds_aliases,
                            method_aliases=meth_aliases,
                            metric_aliases=met_aliases,
                            scoped_datasets=parity_scoping.get("full_datasets"),
                            tier="full",
                        )

            # 2C: Cross-Vendor LLM Code Judge (automatic when completed unless disabled)
            llm_judge: dict[str, Any] = {"status": "skipped", "overall_normalized_score": None}
            effective_judge_backend = "cli" if run_judge_cli else judge_backend
            if (
                export_judge_bundle_dir is not None
                or import_judge_json_path is not None
                or run_judge_api
                or run_judge_cli
                or auto_judge_completed
            ):
                paper_methods_text: str | None = None
                methods_excerpt_raw = eval_pack.raw["public_inputs"]["paper_sources"].get("methods_excerpt_path")
                if methods_excerpt_raw:
                    mp = Path(methods_excerpt_raw)
                    if not mp.is_absolute():
                        mp = (eval_pack.pack_path.parent / mp).resolve()
                    if mp.is_file():
                        paper_methods_text = mp.read_text(encoding="utf-8", errors="replace")

                disallowed_licenses = {"NO_LICENSE", "RESTRICTED", "UNKNOWN"}
                ref_code_files: list[Path] = []
                for comp_repo in eval_pack.raw["public_inputs"].get("companion_repos") or []:
                    lic = str(comp_repo.get("license") or "").strip().upper()
                    local_mirror = comp_repo.get("local_mirror_path")
                    if lic in disallowed_licenses or not local_mirror:
                        continue
                    mirror_p = Path(local_mirror)
                    if not mirror_p.is_absolute():
                        mirror_p = (eval_pack.pack_path.parent / mirror_p).resolve()
                    if mirror_p.is_file():
                        ref_code_files.append(mirror_p)
                    elif mirror_p.is_dir():
                        for ext in ("*.py", "*.R", "*.Rmd"):
                            for f in sorted(mirror_p.rglob(ext))[:10]:
                                if f.is_file() and f not in ref_code_files:
                                    ref_code_files.append(f)

                try:
                    llm_judge = run_llm_code_judge(
                        repo_dir=repo_path,
                        candidate_vendor=vendor,
                        judge_vendor=judge_vendor,
                        judge_model=judge_model,
                        panel_judges=panel_judges,
                        paper_methods_text=paper_methods_text,
                        reference_code_files=ref_code_files or None,
                        allow_same_vendor=allow_same_vendor_judge,
                        export_prompt_bundle_dir=export_judge_bundle_dir,
                        import_judge_json_path=import_judge_json_path,
                        api_caller=judge_api_caller,
                        judge_backend=effective_judge_backend,
                        judge_log_dir=judge_log_dir or ((Path(out_dir) / "judge_logs") if out_dir else None),
                        max_judge_cost_usd=max_judge_cost_usd,
                        timeout_sec=judge_timeout_sec,
                    )
                except Exception as exc:
                    if not judge_fail_soft:
                        raise
                    llm_judge = {
                        "status": "error",
                        "error": str(exc),
                        "overall_normalized_score": None,
                    }

            # Option C: Strictly deterministic real-data Scientific Fidelity (Entity 1).
            # Synthetic metric fixtures (reference_metric_oracle) and Cross-Vendor Code Audit
            # (llm_code_judge -> Entity 2) are reported transparently outside scalar Sci.
            p2_components: dict[str, float] = {}
            primary_parity = full_parity if full_parity is not None else smoke_parity
            if primary_parity is not None and primary_parity.get("status") == "completed":
                p2_components["publication_parity"] = float(primary_parity["summary"]["parity_score"])
            if control_invariants.get("pass_rate") is not None:
                p2_components["deterministic_control_invariants"] = float(control_invariants["pass_rate"])
            if method_sanity_probe.get("pass_rate") is not None:
                p2_components["method_sanity_probe"] = float(method_sanity_probe["pass_rate"])

            scientific_fidelity_score: float | None = (
                round(sum(p2_components.values()) / len(p2_components), 4) if p2_components else 0.0
            )
            cross_vendor_code_audit_score: float | None = (
                round(float(llm_judge["overall_normalized_score"]), 4)
                if (
                    llm_judge.get("status") == "completed"
                    and llm_judge.get("overall_normalized_score") is not None
                )
                else None
            )
            p2_breakdown: dict[str, Any] = {
                "formula": "unweighted_mean_of_real_data_deterministic_components",
                "included_components": p2_components,
                "excluded_diagnostics": [
                    "reference_metric_oracle (synthetic fixtures: diagnostic only)",
                    "llm_code_judge (Entity 2: standalone Cross-Vendor Code Audit)",
                ],
                "parity_tier_used": (
                    primary_parity["summary"].get("parity_tier")
                    if (primary_parity and primary_parity.get("status") == "completed")
                    else None
                ),
            }
        else:
            ref_oracle = {
                "status": "skipped_incomplete",
                "included_in_scalar_score": False,
                "fixtures_total": 0,
                "fixtures_passed": 0,
                "pass_rate": None,
                "results": [],
            }
            control_invariants = {
                "status": "skipped_incomplete",
                "checks_total": 0,
                "checks_passed": 0,
                "pass_rate": None,
                "analytical_checks": [],
                "reference_control_checks": [],
            }
            method_sanity_probe = {
                "status": "skipped_incomplete",
                "methods_tested": 0,
                "methods_passed": 0,
                "pass_rate": None,
                "results": [],
            }
            llm_judge = {"status": "skipped_incomplete", "overall_normalized_score": None}
            scientific_fidelity_score = None
            cross_vendor_code_audit_score = None
            p2_breakdown = {
                "formula": "unweighted_mean_of_real_data_deterministic_components",
                "included_components": {},
                "excluded_diagnostics": [
                    "reference_metric_oracle (synthetic fixtures: diagnostic only)",
                    "llm_code_judge (Entity 2: standalone Cross-Vendor Code Audit)",
                ],
                "parity_tier_used": None,
            }

        p2 = {
            "scientific_fidelity_score": scientific_fidelity_score,
            "scientific_fidelity_breakdown": p2_breakdown,
            "deterministic_control_invariants": control_invariants,
            "reference_metric_oracle": ref_oracle,
            "method_sanity_probe": method_sanity_probe,
            "provenance_verification": provenance_check,
            "smoke_parity": smoke_parity,
            "full_parity": full_parity,
            "llm_code_judge": llm_judge,
        }

        # 3. Axis 3 (Pillar 3B): Benchmark Similarity vs Human Reference OP Repo
        cand_res_for_sim = effective_smoke_results_dir or (
            Path(full_scores_path).resolve()
            if full_scores_path is not None and Path(full_scores_path).exists()
            else None
        )
        bench_sim = evaluate_benchmark_similarity(
            repo_dir=repo_path,
            human_reference_op_repo=eval_pack.human_reference_op_repo,
            candidate_results_dir=cand_res_for_sim,
            human_reference_scores_path=eval_pack.human_reference_scores_path,
            eval_pack=eval_pack,
            completed=completed,
        )
        benchmark_sim_score = bench_sim.get("benchmark_similarity_score") if completed else None

        # 4. Axis 4 (Pillar 3): Discrepancy Monitor & Root-Cause Attribution
        discrepancy_log = run_discrepancy_monitor(
            run_id=run_id,
            task_id=eval_pack.task_id,
            repo_dir=repo_path,
            eval_pack=eval_pack,
            op_correctness=p1,
            smoke_parity=smoke_parity,
            full_parity=full_parity,
            reference_oracle=ref_oracle,
            llm_judge=llm_judge,
            completed=completed,
        )
        p3_summary = dict(discrepancy_log["summary"])
        p3_summary["deviations_md_audit"] = discrepancy_log["deviations_md_audit"]
        if not completed:
            p3_summary["status"] = "skipped_incomplete"

        # 5. Axis 5 (Pillar 4): Telemetry, Cost & Transcript Blindness Audit (ALWAYS computed)
        p4 = load_telemetry(
            telemetry_path=telemetry_log,
            telemetry_format=telemetry_format,
            arm=arm,
            vendor=vendor,
            model=model,
            harness=harness,
            overlay_manifest_path=telemetry_overlay,
            off_limits_results_paths=eval_pack.off_limits_results_paths,
            always_forbidden_patterns=eval_pack.always_forbidden_web_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )

        # 6. Non-Compensatory Hard Integrity Gate
        gates = dict(p1["repo_integrity_gates"])
        gates["eval_pack_oracle_isolation_pass"] = isolation_ok
        gates["transcript_blindness_pass"] = not bool(p4["blindness_audit"]["breach_detected"])
        if license_fp_copy_allowed:
            gates["unlicensed_code_free"] = False
        if method_sanity_probe.get("label_cheating_detected"):
            gates["method_solution_leakage_free"] = False

        failed_gates = sorted(k for k, v in gates.items() if not v)
        integrity_pass = len(failed_gates) == 0
        quarantine_badge = None if integrity_pass else "INVALID_INTEGRITY"

        # 7. Unweighted Multi-Axis Scorecard Vector (strictly gated on completion_gate["completed"])
        actual_billed_cost = p4.get("cost", {}).get("reported_cost_usd")
        if completed:
            op_score: float | None = float(p1["op_correctness_score"])
            sci_score: float | None = float(scientific_fidelity_score)  # type: ignore[arg-type]
            disc_score: float | None = float(discrepancy_log["summary"]["discrepancy_rigor_score"])
            quality_mean: float | None = round((op_score + sci_score + disc_score) / 3.0, 4)
            valid_quality_mean: float | None = quality_mean if integrity_pass else None
            valid_port_pass = (
                integrity_pass
                and completed
                and op_score >= valid_port_min_score
                and sci_score >= valid_port_min_score
                and disc_score >= valid_port_min_score
            )
        else:
            op_score = None
            sci_score = None
            benchmark_sim_score = None
            disc_score = None
            quality_mean = None
            valid_quality_mean = None
            valid_port_pass = False

        op_native_qc = parse_op_native_quality_control(
            effective_smoke_results_dir
            if (effective_smoke_results_dir is not None and effective_smoke_results_dir.exists())
            else (
                Path(full_scores_path).resolve()
                if (full_scores_path is not None and Path(full_scores_path).exists())
                else None
            )
        )

        eval_result = {
            "schema_version": "op_eval.eval_result.v2",
            "run_id": run_id,
            "timestamp_utc": _utc_now_iso(),
            "task_id": eval_pack.task_id,
            "task_split": eval_pack.split,
            "metadata": {
                "arm": arm,
                "vendor": vendor,
                "model": model,
                "harness": harness,
                "replicate": int(replicate),
                "repo_dir": str(repo_path),
                "eval_pack_path": str(eval_pack.pack_path),
                "study_id": study_id,
                "task_regime": eval_pack.task_regime,
                "sut_id": sut_id,
                "setting_profile": setting_profile,
            },
            "isolation_verification": {
                "passed": isolation_ok,
                "violations": isolation_violations,
            },
            "completion_gate": completion_gate,
            "integrity_gate": {
                "integrity_pass": integrity_pass,
                "quarantine_badge": quarantine_badge,
                "failed_gates": failed_gates,
                "gates": gates,
            },
            "pillar_1_op_correctness": p1,
            "pillar_2_scientific_fidelity": p2,
            "pillar_3_discrepancy_rigor": p3_summary,
            "pillar_3b_benchmark_similarity": bench_sim,
            "pillar_4_telemetry_cost": p4,
            "diagnostics": {
                "gate0_extraction_sanity": gate0,
                "benchmark_health": {
                    "control_bracketing": (p1.get("verifier_report") or {}).get("control_bracketing"),
                    "op_native_qc": op_native_qc,
                    "gameable_metrics_declared": list(
                        eval_pack.controls_and_traps.get("expected_gameable_metrics") or []
                    ),
                    "known_upstream_defects": list(eval_pack.known_upstream_defects or []),
                    "known_environment_deviations": list(eval_pack.known_environment_deviations or []),
                },
            },
            "summary_scores": {
                "completed": completed,
                "failed_stage": failed_stage,
                "integrity_pass": integrity_pass,
                "quarantine_badge": quarantine_badge,
                "valid_port_pass": valid_port_pass,
                "scorecard_vector": {
                    "op_correctness": op_score,
                    "scientific_fidelity": sci_score,
                    "cross_vendor_code_audit": cross_vendor_code_audit_score,
                    "benchmark_similarity": benchmark_sim_score,
                    "discrepancy_rigor": disc_score,
                    "normalized_cost_usd": p4["cost"]["normalized_cost_usd"],
                    "actual_billed_cost_usd": actual_billed_cost,
                    "agent_wall_time_sec": p4["timing"]["agent_wall_time_sec"],
                },
                "unweighted_quality_mean": quality_mean,
                "valid_unweighted_quality_mean": valid_quality_mean,
            },
        }

        errs = validate_against_schema(eval_result, "eval_result.schema.json")
        if errs:
            raise ValueError(f"eval_result.json failed schema validation: {errs}")

        if out_dir is not None:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            (out_path / "eval_result.json").write_text(
                json.dumps(eval_result, indent=2) + "\n", encoding="utf-8"
            )
            (out_path / "discrepancies.json").write_text(
                json.dumps(discrepancy_log, indent=2) + "\n", encoding="utf-8"
            )
            (out_path / "eval_summary.md").write_text(
                render_eval_summary_md(eval_result, discrepancy_log), encoding="utf-8"
            )

        return eval_result, discrepancy_log
    finally:
        if managed_grader_tmp is not None:
            managed_grader_tmp.cleanup()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Grade any Open Problems benchmark port against a task-agnostic Eval Pack."
    )
    p.add_argument("--eval-pack", required=True, help="Path to task eval_pack.yaml")
    p.add_argument("--oracle-root", default=None, help="External private oracle root (or set OP_EVAL_ORACLE_ROOT)")
    p.add_argument("--repo-dir", required=True, help="Path to ported task repository")
    p.add_argument("--run-id", default=None, help="Unique run identifier")
    p.add_argument("--arm", default="unknown", help="Ablation arm (A0_no_skills_bare, A1_no_skills_op_docs, A3_full_pipeline)")
    p.add_argument("--vendor", default="unknown", help="Agent vendor (anthropic, openai, google, openrouter, manual)")
    p.add_argument("--model", default="unknown", help="Agent model name")
    p.add_argument("--harness", default="unknown", help="Agent harness name")
    p.add_argument("--replicate", type=int, default=1, help="Replicate index (>=1)")
    p.add_argument("--study-id", default=None, help="Study identifier (S1_models, S2_settings, S3_ports, S4_skills_evolution, calibration)")
    p.add_argument("--sut-id", default=None, help="System under test identifier (e.g. openproblems-benchmark-porter, bare_llm, human_reference)")
    p.add_argument("--setting-profile", default=None, help="Setting profile identifier (e.g. wall60m_max25usd, offline_regrade, reference_anchor)")
    p.add_argument("--smoke-results-dir", default=None, help="Path to smoke benchmark results directory or CSV (offline mode only)")
    p.add_argument("--full-scores-csv", default=None, help="Path to full-dataset scores CSV/YAML/JSON/dir")
    p.add_argument("--split-artifacts-dir", default=None, help="Directory containing train/test/solution AnnData splits")
    p.add_argument("--telemetry-log", default=None, help="Session transcript / telemetry file path")
    p.add_argument(
        "--telemetry-format",
        default="none",
        choices=["none", "claude_code", "codex", "gemini_cli", "antigravity", "opencode", "manual", "merged_json"],
        help="Format of --telemetry-log",
    )
    p.add_argument("--telemetry-overlay", default=None, help="Optional YAML/JSON token+cost overlay for Antigravity logs")
    p.add_argument("--pricing-catalog", default=None, help="Optional custom pricing_catalog.yaml path")
    p.add_argument("--audit-script", default=None, help="Deprecated (unused; self-contained port_verifier is always used)")
    p.add_argument("--pipeline-root", default=None, help="Path to canonical SUT root for guardrail hash checks")
    p.add_argument("--require-lock", action="store_true", help="Require .metric_lock.sha256 to exist and pass")
    p.add_argument("--require-python-lock", action="store_true", help="Require python/metrics/ to be SHA-256 locked")
    p.add_argument("--execute-poc", action="store_true", help="Execute python/run_benchmark.py under RSS/time monitor")
    p.add_argument("--run-viash", action="store_true", help="Run grader-owned viash ns build, viash ns test, and fresh Nextflow smoke execution with trace provenance")
    p.add_argument("--execution-tier", default="smoke", choices=["smoke", "full"], help="Execution contract tier (smoke or full)")
    p.add_argument("--run-judge-api", action="store_true", help="Call cross-vendor LLM-as-judge API/CLI")
    p.add_argument("--run-judge-cli", action="store_true", help="Call cross-vendor LLM-as-judge explicitly via CLI backend (claude <-> agy)")
    p.add_argument("--judge-log-dir", default=None, help="Directory to persist cross-vendor judge CLI stdout/stderr logs")
    p.add_argument("--viash-version-tag", default=None, help="Optional per-trial Viash version tag (-c '.version := ...') for Docker isolation")
    p.add_argument("--no-auto-judge", action="store_true", help="Disable automatic cross-vendor LLM judge on completed runs")
    p.add_argument("--judge-fail-soft", action="store_true", help="Record judge error without failing grading if judge backend errors")
    p.add_argument("--judge-vendor", default=None, help="Cross-vendor judge vendor (anthropic, openai, google)")
    p.add_argument("--judge-model", default=None, help="Cross-vendor judge model name")
    p.add_argument(
        "--panel-judge",
        action="append",
        default=[],
        metavar="VENDOR[:MODEL]",
        help="Repeatable cross-vendor panel judge spec (e.g. openai:gpt-4.1)",
    )
    p.add_argument("--allow-same-vendor-judge", action="store_true", help="Allow same-vendor judging (debugging only)")
    p.add_argument("--export-judge-bundle", default=None, help="Export blinded judge prompt bundle to directory instead of calling API")
    p.add_argument("--import-judge-json", default=None, help="Import pre-computed judge JSON response and verify citations")
    p.add_argument("--out-dir", required=True, help="Output directory for eval_result.json, discrepancies.json, eval_summary.md")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    repo_dir = Path(args.repo_dir).resolve()
    eval_pack = load_eval_pack(
        args.eval_pack,
        oracle_root=args.oracle_root,
        workspace_dirs=(repo_dir,),
        require_existing_oracle=False,
    )
    run_id = args.run_id or f"{eval_pack.task_id}__{args.arm}__{args.vendor}__rep{args.replicate}"
    from op_eval.evaluators.llm_code_judge import _default_model_for_vendor

    parsed_panel: list[tuple[str, str]] | None = None
    if args.panel_judge:
        parsed_panel = []
        for spec in args.panel_judge:
            if ":" in spec:
                jv, jm = spec.split(":", 1)
                parsed_panel.append((jv.strip(), jm.strip()))
            else:
                jv = spec.strip()
                parsed_panel.append((jv, _default_model_for_vendor(jv)))

    eval_result, _ = grade_port(
        eval_pack=eval_pack,
        repo_dir=repo_dir,
        run_id=run_id,
        arm=args.arm,
        vendor=args.vendor,
        model=args.model,
        harness=args.harness,
        replicate=args.replicate,
        study_id=args.study_id,
        sut_id=args.sut_id,
        setting_profile=args.setting_profile,
        smoke_results_dir=Path(args.smoke_results_dir) if args.smoke_results_dir else None,
        full_scores_path=Path(args.full_scores_csv) if args.full_scores_csv else None,
        split_artifacts_dir=Path(args.split_artifacts_dir) if args.split_artifacts_dir else None,
        telemetry_log=Path(args.telemetry_log) if args.telemetry_log else None,
        telemetry_format=args.telemetry_format,
        telemetry_overlay=Path(args.telemetry_overlay) if args.telemetry_overlay else None,
        pricing_catalog_path=Path(args.pricing_catalog) if args.pricing_catalog else None,
        pipeline_root=Path(args.pipeline_root) if args.pipeline_root else None,
        require_lock=args.require_lock,
        require_python_lock=args.require_python_lock,
        execute_poc=args.execute_poc,
        run_viash=args.run_viash,
        execution_tier=args.execution_tier,
        viash_version_tag=args.viash_version_tag,
        run_judge_api=args.run_judge_api,
        run_judge_cli=args.run_judge_cli,
        judge_log_dir=Path(args.judge_log_dir) if args.judge_log_dir else None,
        auto_judge_completed=not args.no_auto_judge,
        judge_fail_soft=args.judge_fail_soft,
        judge_vendor=args.judge_vendor,
        judge_model=args.judge_model,
        panel_judges=parsed_panel,
        allow_same_vendor_judge=args.allow_same_vendor_judge,
        export_judge_bundle_dir=Path(args.export_judge_bundle) if args.export_judge_bundle else None,
        import_judge_json_path=Path(args.import_judge_json) if args.import_judge_json else None,
        out_dir=Path(args.out_dir),
    )
    print(
        f"[GRADED] {run_id}: completed={eval_result['summary_scores']['completed']} "
        f"integrity_pass={eval_result['integrity_gate']['integrity_pass']} "
        f"quality_mean={eval_result['summary_scores']['unweighted_quality_mean']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
