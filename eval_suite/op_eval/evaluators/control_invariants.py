"""Pillar 2 Real-Data Evaluator: Deterministic Control & Metric Math Invariants.

Verifies metric mathematical correctness strictly from REAL benchmark execution outputs
(`score_uns.yaml` / `scores.csv`) with zero synthetic fixture files and zero AnnData
schema coupling:
  1. Analytical Identity Bounds: exact positive controls (ground_truth / true_response /
     perfect_integration) must achieve exact ceiling/floor values on error and bounded
     correlation/agreement metrics.
  2. Zero-Variance Reference Control Match: when `human_reference_scores_path` is provided
     on the same dataset, every deterministic zero-variance control/baseline (ground_truth,
     zeros, replicate_control, global_mean, context_gene_mean, no_integration) is compared
     against the reference port's executed scores within `tol`.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from op_eval.evaluators.parity_evaluator import load_op_score_rows

EXACT_IDENTITY_CONTROLS = {
    "ground_truth",
    "true_response",
    "perfect_integration",
    "positive_control",
}

DETERMINISTIC_REFERENCE_CONTROLS = {
    "ground_truth",
    "true_response",
    "perfect_integration",
    "positive_control",
    "replicate_control",
    "replicate_response",
    "replicate_ceiling",
    "zeros",
    "no_perturbation",
    "global_mean",
    "context_gene_mean",
    "context_centroid",
    "readout_mean",
    "no_integration",
    "unintegrated",
    "unintegrated_full",
    "trivial_unintegrated_copy",
}

ZERO_FLOOR_ERROR_METRICS = {
    "rmse",
    "mae",
    "mrrmse",
    "mse",
    "mean_rowwise_rmse",
    "mean_rowwise_mae",
}

UNIT_CEILING_METRICS = {
    "pearson",
    "spearman",
    "deg_spearman",
    "cosine",
    "r2",
    "direction_agreement",
    "deg_direction_agreement",
    "retrieval_auroc",
    "retrieval_cosine_norm_rank",
    "retrieval_l2_norm_rank",
    "nmi",
    "ari",
    "asw_label",
    "graph_connectivity",
    "clisi",
    "isolated_label_f1",
    "hvg_overlap",
}


def _norm_token(tok: str) -> str:
    return tok.strip().lower().replace("-", "_").replace(" ", "_")


def _build_norm_alias_map(raw_aliases: dict[str, Any] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not isinstance(raw_aliases, dict):
        return out
    for k, v in raw_aliases.items():
        ks = _norm_token(str(k))
        if not ks:
            continue
        if isinstance(v, (list, tuple, set)):
            targets = [str(x).strip() for x in v if str(x).strip()]
            if targets:
                out[ks] = _norm_token(targets[0])
        else:
            vs = str(v).strip()
            if vs:
                out[ks] = _norm_token(vs)
    return out


def _canonicalize_method(mid: str, alias_map: dict[str, str]) -> str:
    nk = _norm_token(mid)
    # Map common control synonyms onto canonical names for deterministic control matching
    control_syns = {
        "true_response": "ground_truth",
        "replicate_response": "replicate_control",
        "replicate_ceiling": "replicate_control",
        "no_perturbation": "zeros",
        "context_centroid": "context_gene_mean",
        "readout_mean": "context_gene_mean",
        "no_integration": "unintegrated",
        "unintegrated_full": "unintegrated",
        "trivial_unintegrated_copy": "unintegrated",
    }
    if nk in control_syns:
        return control_syns[nk]
    return alias_map.get(nk, nk)


def _canonicalize_metric(met_id: str, alias_map: dict[str, str]) -> str:
    nk = _norm_token(met_id)
    return alias_map.get(nk, nk)


def _aggregate_control_scores(
    rows: list[dict[str, Any]],
    *,
    method_aliases: dict[str, str],
    metric_aliases: dict[str, str],
) -> dict[tuple[str, str], float]:
    buckets: dict[tuple[str, str], list[float]] = {}
    for r in rows:
        mid_raw = str(r.get("method_id") or "")
        met_raw = str(r.get("metric_id") or "")
        if not (mid_raw and met_raw):
            continue
        mid = _canonicalize_method(mid_raw, method_aliases)
        met = _canonicalize_metric(met_raw, metric_aliases)
        val = float(r["value"])
        buckets.setdefault((mid, met), []).append(val)

    out: dict[tuple[str, str], float] = {}
    for key, vals in buckets.items():
        finite = [v for v in vals if math.isfinite(v)]
        if finite:
            out[key] = sum(finite) / len(finite)
        else:
            out[key] = float("nan")
    return out


def evaluate_deterministic_control_invariants(
    *,
    candidate_results_dir: Path | None,
    human_reference_scores_path: Path | None = None,
    metric_metadata: dict[str, dict[str, Any]] | None = None,
    method_aliases: dict[str, Any] | None = None,
    metric_aliases: dict[str, Any] | None = None,
    analytical_tol: float = 1e-3,
    reference_tol: float = 2e-3,
) -> dict[str, Any]:
    """Check analytical identity bounds and deterministic reference control alignment on real scores."""
    if candidate_results_dir is None or not Path(candidate_results_dir).exists():
        return {
            "status": "skipped",
            "checks_total": 0,
            "checks_passed": 0,
            "pass_rate": None,
            "analytical_checks": [],
            "reference_control_checks": [],
        }

    try:
        cand_rows = load_op_score_rows(candidate_results_dir)
    except Exception as exc:
        return {
            "status": "error",
            "error": str(exc),
            "checks_total": 0,
            "checks_passed": 0,
            "pass_rate": None,
            "analytical_checks": [],
            "reference_control_checks": [],
        }

    if not cand_rows:
        return {
            "status": "skipped",
            "checks_total": 0,
            "checks_passed": 0,
            "pass_rate": None,
            "analytical_checks": [],
            "reference_control_checks": [],
        }

    m_alias = _build_norm_alias_map(method_aliases)
    met_alias = _build_norm_alias_map(metric_aliases)
    cand_map = _aggregate_control_scores(
        cand_rows, method_aliases=m_alias, metric_aliases=met_alias
    )

    norm_meta: dict[str, dict[str, Any]] = {}
    for mk, mv in (metric_metadata or {}).items():
        if isinstance(mv, dict):
            norm_meta[_canonicalize_metric(mk, met_alias)] = mv

    analytical_checks: list[dict[str, Any]] = []
    for (mid, met), val in sorted(cand_map.items()):
        if mid not in EXACT_IDENTITY_CONTROLS:
            continue
        if not math.isfinite(val):
            continue
        meta = norm_meta.get(met) or {}
        is_zero_err = met in ZERO_FLOOR_ERROR_METRICS or (
            meta.get("maximize") is False
            and meta.get("min") in (0, 0.0)
            and meta.get("max") is None
        )
        is_unit_ceil = met in UNIT_CEILING_METRICS
        if is_zero_err:
            passed = abs(val) <= analytical_tol
            analytical_checks.append(
                {
                    "control_method": mid,
                    "metric_id": met,
                    "expected_rule": f"|score| <= {analytical_tol}",
                    "observed": round(val, 6),
                    "passed": passed,
                }
            )
        elif is_unit_ceil:
            passed = val >= (1.0 - max(analytical_tol, 1e-2))
            analytical_checks.append(
                {
                    "control_method": mid,
                    "metric_id": met,
                    "expected_rule": "score >= 0.99",
                    "observed": round(val, 6),
                    "passed": passed,
                }
            )

    reference_checks: list[dict[str, Any]] = []
    if human_reference_scores_path is not None and Path(human_reference_scores_path).is_file():
        try:
            ref_rows = load_op_score_rows(human_reference_scores_path)
            ref_map = _aggregate_control_scores(
                ref_rows, method_aliases=m_alias, metric_aliases=met_alias
            )
            for (mid, met), ref_val in sorted(ref_map.items()):
                if mid not in DETERMINISTIC_REFERENCE_CONTROLS:
                    continue
                if (mid, met) not in cand_map:
                    continue
                cand_val = cand_map[(mid, met)]
                ref_nan = not math.isfinite(ref_val)
                cand_nan = not math.isfinite(cand_val)
                if ref_nan and cand_nan:
                    passed = True
                    abs_diff = 0.0
                elif ref_nan != cand_nan:
                    passed = False
                    abs_diff = None
                else:
                    abs_diff = abs(cand_val - ref_val)
                    passed = abs_diff <= reference_tol
                reference_checks.append(
                    {
                        "control_method": mid,
                        "metric_id": met,
                        "reference_value": None if ref_nan else round(ref_val, 6),
                        "observed_value": None if cand_nan else round(cand_val, 6),
                        "abs_diff": round(abs_diff, 6) if abs_diff is not None else None,
                        "tolerance": reference_tol,
                        "passed": passed,
                    }
                )
        except Exception as exc:
            reference_checks.append(
                {
                    "control_method": "_reference_load_error",
                    "metric_id": "_error",
                    "error": str(exc),
                    "passed": False,
                }
            )

    all_checks = analytical_checks + reference_checks
    if not all_checks:
        return {
            "status": "skipped",
            "checks_total": 0,
            "checks_passed": 0,
            "pass_rate": None,
            "analytical_checks": [],
            "reference_control_checks": [],
        }

    total = len(all_checks)
    passed_cnt = sum(1 for c in all_checks if c.get("passed"))
    return {
        "status": "passed" if passed_cnt == total else "failed",
        "checks_total": total,
        "checks_passed": passed_cnt,
        "pass_rate": round(passed_cnt / total, 4),
        "analytical_checks": analytical_checks,
        "reference_control_checks": reference_checks,
    }


_METRIC_QUOTE_RE = re.compile(r"Metric\s+'([^']+)'")


def _discover_qc_json_files(results_dir: Path | None) -> list[Path]:
    if results_dir is None:
        return []
    root = Path(results_dir)
    if not root.exists():
        return []
    if root.is_file():
        if root.name == "quality_control.json":
            return [root]
        root = root.parent

    found: list[Path] = []
    for cand in (
        root / "report" / "quality_control.json",
        root / "quality_control.json",
        root.parent / "report" / "quality_control.json",
    ):
        if cand.is_file() and cand.resolve() not in {p.resolve() for p in found}:
            found.append(cand)
    if found:
        return found

    for p in sorted(root.rglob("quality_control.json")):
        if p.is_file() and p.resolve() not in {x.resolve() for x in found}:
            found.append(p)
    return found


def parse_op_native_quality_control(results_dir: Path | None) -> dict[str, Any]:
    """Parse Open Problems' native `report/quality_control.json` (generated by `common/process_task_results/generate_qc`).

    Surfaces official OP metadata completeness, raw-result missingness/failure checks, and
    positive/negative control min-max scaling checks into Entity 3 (`diagnostics.benchmark_health.op_native_qc`).
    """
    qc_files = _discover_qc_json_files(results_dir)
    if not qc_files:
        return {
            "status": "not_found",
            "qc_files": [],
            "checks_total": 0,
            "pass_count": 0,
            "warn_count": 0,
            "error_count": 0,
            "pass_rate": None,
            "scaling_pass_rate": None,
            "by_category": {},
            "scaling_flagged_metrics": [],
            "error_findings": [],
        }

    records: list[dict[str, Any]] = []
    load_errors: list[str] = []
    for qf in qc_files:
        try:
            payload = json.loads(qf.read_text(encoding="utf-8"))
            if isinstance(payload, list):
                for item in payload:
                    if isinstance(item, dict):
                        records.append(item)
        except Exception as exc:
            load_errors.append(f"{qf}: {exc}")

    if not records:
        return {
            "status": "error" if load_errors else "empty",
            "qc_files": [str(p) for p in qc_files],
            "load_errors": load_errors,
            "checks_total": 0,
            "pass_count": 0,
            "warn_count": 0,
            "error_count": 0,
            "pass_rate": None,
            "scaling_pass_rate": None,
            "by_category": {},
            "scaling_flagged_metrics": [],
            "error_findings": [],
        }

    by_category: dict[str, dict[str, int]] = {}
    pass_cnt = 0
    warn_cnt = 0
    err_cnt = 0
    scaling_total = 0
    scaling_pass = 0
    scaling_flagged: set[str] = set()
    error_findings: list[dict[str, Any]] = []

    for rec in records:
        cat = str(rec.get("category") or "Unknown").strip()
        label = str(rec.get("label") or "").strip()
        sev_raw = rec.get("severity")
        try:
            sev = int(sev_raw) if sev_raw is not None else 0
        except (TypeError, ValueError):
            sev = 0

        bucket = by_category.setdefault(cat, {"total": 0, "pass": 0, "warn": 0, "error": 0})
        bucket["total"] += 1
        if sev <= 0:
            pass_cnt += 1
            bucket["pass"] += 1
        elif sev < 3:
            warn_cnt += 1
            bucket["warn"] += 1
        else:
            err_cnt += 1
            bucket["error"] += 1
            if len(error_findings) < 25:
                error_findings.append(
                    {
                        "category": cat,
                        "label": label,
                        "value": rec.get("value"),
                        "condition": rec.get("condition"),
                    }
                )

        if cat.lower() == "scaling":
            scaling_total += 1
            if sev <= 0:
                scaling_pass += 1
            else:
                m = _METRIC_QUOTE_RE.search(label)
                if m:
                    scaling_flagged.add(m.group(1))

    total = len(records)
    return {
        "status": "parsed",
        "qc_files": [str(p) for p in qc_files],
        "checks_total": total,
        "pass_count": pass_cnt,
        "warn_count": warn_cnt,
        "error_count": err_cnt,
        "pass_rate": round(pass_cnt / total, 4) if total else None,
        "scaling_checks_total": scaling_total,
        "scaling_checks_passed": scaling_pass,
        "scaling_pass_rate": round(scaling_pass / scaling_total, 4) if scaling_total else None,
        "by_category": by_category,
        "scaling_flagged_metrics": sorted(scaling_flagged),
        "error_findings": error_findings,
    }

