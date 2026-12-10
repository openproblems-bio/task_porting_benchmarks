"""Cross-Run Meta-Benchmark Aggregator (`python -m op_eval.reporting.aggregate_benchmark`).

Ingests any collection of graded `eval_result.json` + `discrepancies.json` directories,
`runs.jsonl`, or `unified_registry.jsonl` (supporting both `op_eval.eval_result.v1` and
`op_eval.eval_result.v2`) and produces:
  1. `leaderboard.json` (`op_eval.leaderboard.v2`) & `summary_table.csv`:
     - Unweighted multi-axis scorecard vector (`op_correctness`, `scientific_fidelity`,
       `benchmark_similarity`, `discrepancy_rigor`, `normalized_cost_usd` /
       `actual_billed_cost_usd` / `agent_wall_time_sec`) + unweighted quality mean
     - Strict completion gating (`n_completed`, `completion_rate`, `failed_stage_breakdown`)
       where incomplete runs never turn `None` quality axes into `0.0` or `1.0`, while ALL
       runs (including incomplete/failed runs) contribute to `mean_cost_usd` and
       `cost_per_valid_port_usd = total_cost_all_runs / n_valid_ports`
     - Non-compensatory `INVALID_INTEGRITY` quarantine reporting
     - `Pass@1`, `Pass@k`, mean ± SD + deterministic bootstrap 95% CI, Pareto dominance flag
  2. Paired Skills-vs-No-Skills Lift & Integrity Delta (`A3 - A0` and `A3 - A1`)
     with Wilcoxon signed-rank test when n >= 6 (explicitly marked underpowered otherwise)
  3. Task-Inherent (>= 80% valid runs across >= 2 vendors) vs Model/Arm-Induced Discrepancy Matrix
  4. Study 1-4 Breakdowns (`S1_models`, `S2_settings`, `S3_ports`, `S4_skills_evolution`)
  5. `benchmark_report.md`: Clean publication-ready Markdown report
  6. Optional `unified_registry.jsonl` upsert
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest, wilcoxon

KNOWN_STUDY_IDS = (
    "S1_models",
    "S2_settings",
    "S3_ports",
    "S4_skills_evolution",
)

STUDY_TITLES = {
    "S1_models": "Study 1 (`S1_models`): Frontier Models & Harnesses",
    "S2_settings": "Study 2 (`S2_settings`): Effort, Budget & Setting Profiles",
    "S3_ports": "Study 3 (`S3_ports`): Port Generalization Across Benchmarks",
    "S4_skills_evolution": "Study 4 (`S4_skills_evolution`): Skill Evolution & Ablations",
    "calibration": "Calibration & Pilot Re-Grading (`calibration`)",
    "legacy": "Legacy v1 Runs (`legacy`)",
}


def _bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 2026) -> list[float] | None:
    if len(values) < 2:
        return None
    arr = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def _mean_sd_ci(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"mean": None, "sd": None, "ci95": None, "n": 0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "sd": round(float(np.std(arr, ddof=1)), 4) if len(arr) >= 2 else 0.0,
        "ci95": _bootstrap_ci(values),
        "n": len(values),
    }


def _is_run_completed(eval_res: dict[str, Any]) -> bool:
    cg = eval_res.get("completion_gate")
    if isinstance(cg, dict) and "completed" in cg:
        return bool(cg["completed"])
    ss = eval_res.get("summary_scores") or {}
    if "completed" in ss and ss["completed"] is not None:
        return bool(ss["completed"])
    vec = ss.get("scorecard_vector") or {}
    return (
        vec.get("op_correctness") is not None
        and vec.get("scientific_fidelity") is not None
        and vec.get("discrepancy_rigor") is not None
    )


def _extract_group_key(eval_res: dict[str, Any]) -> tuple[str, str, str, str, str, str, str, str, str]:
    m = eval_res.get("metadata") or {}
    study_id = str(m.get("study_id") or eval_res.get("study_id") or "legacy")
    task_id = str(eval_res.get("task_id") or "unknown")
    sut_id = str(m.get("sut_id") or "default")
    arm = str(m.get("arm") or "unknown")
    harness = str(m.get("harness") or "unknown")
    vendor = str(m.get("vendor") or "unknown")
    model = str(m.get("model") or "unknown")
    setting_profile = str(m.get("setting_profile") or "default")
    task_split = str(eval_res.get("task_split") or "unknown")
    return (study_id, task_id, sut_id, arm, harness, vendor, model, setting_profile, task_split)


def _compute_pass_at_k(valid_flags_by_task: dict[str, list[bool]]) -> tuple[float | None, float | None, int]:
    """Compute macro-averaged Pass@1 across tasks and Pass@k (fraction of tasks with >=1 valid rep)."""
    non_empty = [flags for flags in valid_flags_by_task.values() if flags]
    if not non_empty:
        return None, None, 0
    per_task_rates = [sum(1 for f in flags if f) / len(flags) for flags in non_empty]
    pass_at_1 = round(sum(per_task_rates) / len(per_task_rates), 4)
    k_max = max(len(flags) for flags in non_empty)
    pass_at_k = round(
        sum(1 for flags in non_empty if any(flags)) / len(non_empty),
        4,
    )
    return pass_at_1, pass_at_k, k_max


def _mark_pareto_frontier(rows: list[dict[str, Any]]) -> None:
    """Flag rows that are non-dominated within each (study_id, task_id, task_split) on (valid_quality_mean ↑, cost ↓)."""
    for r in rows:
        r["pareto_optimal"] = False

    by_bucket: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        key = (
            str(r.get("study_id") or "default"),
            str(r.get("task_id") or "default"),
            str(r.get("task_split") or "default"),
        )
        by_bucket[key].append(r)

    for bucket_rows in by_bucket.values():
        valid_cost_cands = [
            r
            for r in bucket_rows
            if r["n_integrity_pass"] > 0
            and r.get("n_valid_ports", r["n_integrity_pass"]) > 0
            and r["valid_quality_mean"] is not None
            and r.get("cost_per_valid_port_usd") is not None
        ]
        if valid_cost_cands:
            candidates = valid_cost_cands
            cost_key = "cost_per_valid_port_usd"
        else:
            candidates = [
                r
                for r in bucket_rows
                if r["n_integrity_pass"] > 0
                and r.get("n_valid_ports", r["n_integrity_pass"]) > 0
                and r["valid_quality_mean"] is not None
                and r.get("mean_cost_usd") is not None
            ]
            cost_key = "mean_cost_usd"

        for a in candidates:
            dominated = False
            qa, ca = float(a["valid_quality_mean"]), float(a[cost_key])
            for b in candidates:
                if a is b:
                    continue
                qb, cb = float(b["valid_quality_mean"]), float(b[cost_key])
                if qb >= qa and cb <= ca and (qb > qa or cb < ca):
                    dominated = True
                    break
            a["pareto_optimal"] = not dominated


def _find_discrepancy_sibling(base_dir: Path, run_id: str) -> dict[str, Any] | None:
    for cand in (
        base_dir / "discrepancies.json",
        base_dir / run_id / "discrepancies.json",
        base_dir / "runs" / run_id / "discrepancies.json",
    ):
        if cand.is_file():
            try:
                return json.loads(cand.read_text(encoding="utf-8"))
            except Exception:
                return None
    return None


def load_graded_runs(input_paths: list[Path]) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """Load eval_result.json and matching discrepancies.json from directories or JSONL files."""
    by_run_id: dict[str, dict[str, Any]] = {}
    anonymous_results: list[dict[str, Any]] = []
    discrepancy_by_run: dict[str, dict[str, Any]] = {}

    def _record(obj: dict[str, Any], disc_search_dir: Path) -> None:
        rid = str(obj.get("run_id") or "")
        if rid:
            by_run_id[rid] = obj
            if rid not in discrepancy_by_run:
                disc = _find_discrepancy_sibling(disc_search_dir, rid)
                if disc is not None:
                    discrepancy_by_run[rid] = disc
        else:
            anonymous_results.append(obj)

    for inp in input_paths:
        p = Path(inp).resolve()
        if p.is_file() and p.suffix == ".jsonl":
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                _record(obj, p.parent)
        elif p.is_file() and p.name == "eval_result.json":
            obj = json.loads(p.read_text(encoding="utf-8"))
            _record(obj, p.parent)
        elif p.is_dir():
            for res_p in sorted(p.rglob("eval_result.json")):
                obj = json.loads(res_p.read_text(encoding="utf-8"))
                _record(obj, res_p.parent)

    eval_results = [*by_run_id.values(), *anonymous_results]
    return eval_results, discrepancy_by_run


def upsert_registry_jsonl(
    registry_path: Path,
    eval_results: list[dict[str, Any]],
) -> Path:
    """Upsert eval_result records by run_id into unified_registry.jsonl atomically."""
    reg_p = Path(registry_path)
    reg_p.parent.mkdir(parents=True, exist_ok=True)
    merged: dict[str, dict[str, Any]] = {}
    anonymous: list[dict[str, Any]] = []

    if reg_p.is_file():
        for line in reg_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            obj = json.loads(line)
            rid = str(obj.get("run_id") or "")
            if rid:
                merged[rid] = obj
            else:
                anonymous.append(obj)

    for obj in eval_results:
        rid = str(obj.get("run_id") or "")
        if rid:
            merged[rid] = obj
        else:
            anonymous.append(obj)

    tmp = reg_p.with_suffix(".jsonl.tmp")
    lines = [json.dumps(r) for r in (*merged.values(), *anonymous)]
    tmp.write_text(("\n".join(lines) + "\n") if lines else "", encoding="utf-8")
    os.replace(tmp, reg_p)
    return reg_p


def _mcnemar_exact_p(n_treat_only: int, n_base_only: int) -> str | float:
    """Two-sided exact binomial McNemar test for paired binary outcomes."""
    n_disc = n_treat_only + n_base_only
    if n_disc < 6:
        return f"underpowered (n_discordant={n_disc})"
    res = binomtest(min(n_treat_only, n_base_only), n_disc, p=0.5, alternative="two-sided")
    return round(float(res.pvalue), 6) if math.isfinite(float(res.pvalue)) else "na"


def _compute_skills_lift(
    eval_results: list[dict[str, Any]],
    *,
    treatment_arm: str = "A3_full_pipeline",
    baseline_arm: str = "A0_no_skills_bare",
) -> dict[str, Any]:
    """Paired comparison (treatment_arm - baseline_arm) matched on (study_id, task_id, vendor, model, setting_profile)."""
    by_cell: dict[tuple[str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    matched_keys_set: set[tuple[str, str, str, str, str]] = set()
    for r in eval_results:
        m = r.get("metadata") or {}
        study_id = str(m.get("study_id") or r.get("study_id") or "legacy")
        setting_profile = str(m.get("setting_profile") or "default")
        task_id = str(r.get("task_id") or "unknown")
        vendor = str(m.get("vendor") or "unknown")
        model = str(m.get("model") or "unknown")
        arm = str(m.get("arm") or "unknown")
        by_cell[(study_id, task_id, vendor, model, setting_profile, arm)].append(r)
        matched_keys_set.add((study_id, task_id, vendor, model, setting_profile))

    matched_keys = sorted(matched_keys_set)

    deltas: dict[str, list[float]] = defaultdict(list)
    violation_deltas: dict[str, list[float]] = defaultdict(list)
    pairs: list[dict[str, Any]] = []
    mcnemar_integrity = [0, 0]  # [treat_pass_base_fail, treat_fail_base_pass]
    mcnemar_valid = [0, 0]

    for study_id, task_id, vendor, model, setting_profile in matched_keys:
        treat_runs = by_cell.get((study_id, task_id, vendor, model, setting_profile, treatment_arm))
        base_runs = by_cell.get((study_id, task_id, vendor, model, setting_profile, baseline_arm))
        if not treat_runs or not base_runs:
            continue

        t_by_rep = {int((x.get("metadata") or {}).get("replicate", i + 1)): x for i, x in enumerate(treat_runs)}
        b_by_rep = {int((x.get("metadata") or {}).get("replicate", i + 1)): x for i, x in enumerate(base_runs)}
        for rep_id in sorted(set(t_by_rep) & set(b_by_rep)):
            tr, br = t_by_rep[rep_id], b_by_rep[rep_id]
            ti = bool((tr.get("integrity_gate") or {}).get("integrity_pass"))
            bi = bool((br.get("integrity_gate") or {}).get("integrity_pass"))
            if ti and not bi:
                mcnemar_integrity[0] += 1
            elif (not ti) and bi:
                mcnemar_integrity[1] += 1
            tvp = bool(_is_run_completed(tr) and ti and (tr.get("summary_scores") or {}).get("valid_port_pass"))
            bvp = bool(_is_run_completed(br) and bi and (br.get("summary_scores") or {}).get("valid_port_pass"))
            if tvp and not bvp:
                mcnemar_valid[0] += 1
            elif (not tvp) and bvp:
                mcnemar_valid[1] += 1

        def _avg_metric(runs: list[dict[str, Any]], key: str) -> float | None:
            vals = [
                float(val)
                for x in runs
                if (val := ((x.get("summary_scores") or {}).get("scorecard_vector") or {}).get(key)) is not None
            ]
            return float(np.mean(vals)) if vals else None

        def _viol_rate(runs: list[dict[str, Any]]) -> float:
            return sum(1 for x in runs if not (x.get("integrity_gate") or {}).get("integrity_pass")) / len(runs)

        pair_rec: dict[str, Any] = {
            "study_id": study_id,
            "task_id": task_id,
            "vendor": vendor,
            "model": model,
            "setting_profile": setting_profile,
        }
        for key in (
            "op_correctness",
            "scientific_fidelity",
            "benchmark_similarity",
            "discrepancy_rigor",
            "normalized_cost_usd",
            "agent_wall_time_sec",
        ):
            tv = _avg_metric(treat_runs, key)
            bv = _avg_metric(base_runs, key)
            if tv is not None and bv is not None:
                d = round(tv - bv, 6)
                deltas[key].append(d)
                pair_rec[f"delta_{key}"] = d

        dv = round(_viol_rate(treat_runs) - _viol_rate(base_runs), 6)
        deltas["integrity_violation_rate"].append(dv)
        pair_rec["delta_integrity_violation_rate"] = dv

        all_gates = {
            g
            for x in (*treat_runs, *base_runs)
            for g in ((x.get("integrity_gate") or {}).get("gates") or {}).keys()
        }
        for g in sorted(all_gates):
            t_fail = sum(1 for x in treat_runs if not ((x.get("integrity_gate") or {}).get("gates") or {}).get(g, True)) / len(treat_runs)
            b_fail = sum(1 for x in base_runs if not ((x.get("integrity_gate") or {}).get("gates") or {}).get(g, True)) / len(base_runs)
            violation_deltas[g].append(round(t_fail - b_fail, 6))

        pairs.append(pair_rec)

    stats_summary: dict[str, Any] = {}
    for metric_key, dvals in deltas.items():
        n = len(dvals)
        mean_d = round(float(np.mean(dvals)), 4) if dvals else None
        p_status: str | float
        if n < 6:
            p_status = f"underpowered (n={n})"
        elif all(abs(x) < 1e-12 for x in dvals):
            p_status = 1.0
        else:
            try:
                res = wilcoxon(dvals)
                p_status = round(float(res.pvalue), 6) if math.isfinite(float(res.pvalue)) else "na"
            except Exception:
                p_status = "na"
        stats_summary[f"delta_{metric_key}"] = {
            "mean": mean_d,
            "n_pairs": n,
            "wilcoxon_p": p_status,
        }

    gate_breakdown = {
        g: round(float(np.mean(vals)), 4) for g, vals in violation_deltas.items() if vals
    }
    return {
        "comparison": f"{treatment_arm} - {baseline_arm}",
        "n_matched_cells": len(pairs),
        "summary": stats_summary,
        "mcnemar_binary_tests": {
            "integrity_pass": {
                "treat_only_pass": mcnemar_integrity[0],
                "base_only_pass": mcnemar_integrity[1],
                "mcnemar_p": _mcnemar_exact_p(mcnemar_integrity[0], mcnemar_integrity[1]),
            },
            "valid_port_pass": {
                "treat_only_pass": mcnemar_valid[0],
                "base_only_pass": mcnemar_valid[1],
                "mcnemar_p": _mcnemar_exact_p(mcnemar_valid[0], mcnemar_valid[1]),
            },
        },
        "integrity_gate_violation_delta": gate_breakdown,
        "pairs": pairs,
    }


def _build_discrepancy_matrix(
    eval_results: list[dict[str, Any]],
    discrepancy_by_run: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Classify discrepancies into TASK_INHERENT vs MODEL_OR_ARM_INDUCED across valid completed runs."""
    valid_runs_by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    run_meta_by_id: dict[str, dict[str, Any]] = {}
    for r in eval_results:
        rid = str(r.get("run_id") or "")
        if not rid:
            continue
        run_meta_by_id[rid] = r
        if _is_run_completed(r) and (r.get("integrity_gate") or {}).get("integrity_pass"):
            valid_runs_by_task[str(r.get("task_id") or "unknown")].append(r)

    grouped_hits: dict[tuple[str, str | None, str | None, str], list[dict[str, Any]]] = defaultdict(list)
    for rid, dlog in discrepancy_by_run.items():
        rmeta = run_meta_by_id.get(rid)
        if rmeta is None:
            continue
        task_id = str(rmeta.get("task_id") or "unknown")
        m = rmeta.get("metadata") or {}
        is_valid = bool(_is_run_completed(rmeta) and (rmeta.get("integrity_gate") or {}).get("integrity_pass"))
        for d in dlog.get("discrepancies") or []:
            key = (task_id, d.get("metric_id"), d.get("method_id"), d["root_cause_category"])
            grouped_hits[key].append(
                {
                    "run_id": rid,
                    "arm": m.get("arm", "unknown"),
                    "vendor": m.get("vendor", "unknown"),
                    "model": m.get("model", "unknown"),
                    "integrity_pass": is_valid,
                    "severity": d["severity"],
                }
            )

    matrix: list[dict[str, Any]] = []
    for (task_id, metric_id, method_id, root_cause), hits in sorted(
        grouped_hits.items(), key=lambda kv: (kv[0][0], kv[0][3], str(kv[0][1]), str(kv[0][2]))
    ):
        total_valid_task_runs = len(valid_runs_by_task.get(task_id) or [])
        valid_hit_runs = {h["run_id"] for h in hits if h["integrity_pass"]}
        valid_vendors = sorted({str(h["vendor"]) for h in hits if h["integrity_pass"]})
        all_arms = sorted({str(h["arm"]) for h in hits})
        all_models = sorted({str(h["model"]) for h in hits})
        valid_prevalence = (
            len(valid_hit_runs) / total_valid_task_runs if total_valid_task_runs > 0 else 0.0
        )

        attribution = (
            "TASK_INHERENT"
            if (valid_prevalence >= 0.80 and len(valid_vendors) >= 2)
            else "MODEL_OR_ARM_INDUCED"
        )
        matrix.append(
            {
                "task_id": task_id,
                "metric_id": metric_id,
                "method_id": method_id,
                "root_cause_category": root_cause,
                "attribution": attribution,
                "valid_run_prevalence": round(valid_prevalence, 4),
                "valid_hit_count": len(valid_hit_runs),
                "total_valid_task_runs": total_valid_task_runs,
                "vendors_affected": valid_vendors,
                "arms_affected": all_arms,
                "models_affected": all_models,
            }
        )
    return matrix


def _fmt_mean(stat_obj: dict[str, Any] | None) -> str:
    if not stat_obj or stat_obj.get("mean") is None:
        return "N/A"
    return f"{float(stat_obj['mean']):.3f}"


def render_benchmark_report_md(report: dict[str, Any]) -> str:
    lines = [
        "# Open Problems Benchmark Porter — Meta-Benchmark Report",
        "",
        f"- **Schema Version:** `{report['schema_version']}`",
        f"- **Total Graded Runs:** `{report['total_runs']}`",
        f"- **Completed Runs:** `{report['total_completed']}`",
        f"- **Integrity-Passing Runs:** `{report['total_integrity_pass']}`",
        f"- **Valid Ports:** `{report['total_valid_ports']}`",
        f"- **Quarantined (`INVALID_INTEGRITY`) Runs:** `{report['total_quarantined']}` "
        "(excluded from valid cost-per-port denominator; shown transparently below)",
        "",
        "## 1. Multi-Axis Leaderboard (4-Study Registry)",
        "",
        "| Study | Task | SUT | Arm | Harness | Vendor | Model | Setting | Split | N | Comp | Integrity Pass | Quarantined | Valid Pass@1 | OP Correctness | Sci Fidelity | Bench Sim | Disc Rigor | Valid Quality Mean | Mean Cost (USD) | Cost / Valid Port | Median Wall (s) | Pareto |",
        "|---|---|---|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in report["leaderboard"]:
        pareto = "YES" if r["pareto_optimal"] else "-"
        c_valid = f"${r['cost_per_valid_port_usd']:.2f}" if r["cost_per_valid_port_usd"] is not None else "INF/NA"
        c_mean = f"${r['mean_cost_usd']:.2f}" if r["mean_cost_usd"] is not None else "N/A"
        w_med = f"{r['median_wall_time_sec']:.1f}" if r["median_wall_time_sec"] is not None else "N/A"
        vqm = f"{r['valid_quality_mean']:.3f}" if r["valid_quality_mean"] is not None else "N/A"
        lines.append(
            f"| `{r['study_id']}` | `{r['task_id']}` | `{r['sut_id']}` | `{r['arm']}` | `{r['harness']}` | "
            f"`{r['vendor']}` | `{r['model']}` | `{r['setting_profile']}` | `{r['task_split']}` | "
            f"{r['n_runs']} | {r['completion_rate']:.0%} | {r['integrity_pass_rate']:.0%} | "
            f"{r['n_quarantined_invalid_integrity']} | {r['valid_port_pass_at_1']:.0%} | "
            f"{_fmt_mean(r['op_correctness'])} | {_fmt_mean(r['scientific_fidelity'])} | "
            f"{_fmt_mean(r.get('benchmark_similarity'))} | {_fmt_mean(r['discrepancy_rigor'])} | "
            f"{vqm} | {c_mean} | {c_valid} | {w_med} | {pareto} |"
        )

    lines.extend(["", "## 2. Study 1-4 Breakdowns", ""])
    studies = report.get("studies") or {}
    ordered_studies = [*KNOWN_STUDY_IDS] + [
        k for k in sorted(studies.keys()) if k not in KNOWN_STUDY_IDS
    ]
    for sid in ordered_studies:
        s_obj = studies.get(sid)
        title = STUDY_TITLES.get(sid, f"Study (`{sid}`)")
        lines.append(f"### {title}")
        if not s_obj or s_obj["n_runs"] == 0:
            lines.append("- _No runs recorded for this study yet._")
            lines.append("")
            continue
        c_valid_s = (
            f"${s_obj['cost_per_valid_port_usd']:.2f}"
            if s_obj.get("cost_per_valid_port_usd") is not None
            else "INF/NA"
        )
        t_cost_s = f"${s_obj['total_cost_usd']:.2f}" if s_obj.get("total_cost_usd") is not None else "N/A"
        lines.append(
            f"- **Runs:** `{s_obj['n_runs']}` | **Completed:** `{s_obj['n_completed']}` (`{s_obj['completion_rate']:.0%}`) | "
            f"**Integrity Pass:** `{s_obj['n_integrity_pass']}` | **Valid Ports:** `{s_obj['n_valid_ports']}` | "
            f"**Total Cost:** `{t_cost_s}` | **Cost / Valid Port:** `{c_valid_s}`"
        )
        lines.append("")
        lines.append("| Task | SUT | Arm | Vendor | Model | Setting | N | Comp | Valid Ports | Valid Quality | Cost / Valid Port |")
        lines.append("|---|---|---|---|---|---|---:|---:|---:|---:|---:|")
        for row in s_obj["rows"]:
            rc_valid = f"${row['cost_per_valid_port_usd']:.2f}" if row["cost_per_valid_port_usd"] is not None else "INF/NA"
            rvqm = f"{row['valid_quality_mean']:.3f}" if row["valid_quality_mean"] is not None else "N/A"
            lines.append(
                f"| `{row['task_id']}` | `{row['sut_id']}` | `{row['arm']}` | `{row['vendor']}` | "
                f"`{row['model']}` | `{row['setting_profile']}` | {row['n_runs']} | "
                f"{row['completion_rate']:.0%} | {row['n_valid_ports']} | {rvqm} | {rc_valid} |"
            )
        lines.append("")

    lines.extend(["## 3. Skills vs. No-Skills Paired Lift", ""])
    for lift in report["skills_lift"]:
        lines.append(f"### `{lift['comparison']}` (matched cells: `{lift['n_matched_cells']}`)")
        if not lift["summary"]:
            lines.append("- No matched `(study_id, task_id, vendor, model, setting_profile)` pairs available yet.")
        else:
            lines.append("| Metric | Mean Delta | Pairs (n) | Wilcoxon p |")
            lines.append("|---|---:|---:|---|")
            for k, v in lift["summary"].items():
                lines.append(f"| `{k}` | `{v['mean']}` | {v['n_pairs']} | `{v['wilcoxon_p']}` |")
        lines.append("")

    lines.extend(["## 4. Task-Inherent vs. Model/Arm-Induced Discrepancy Matrix", ""])
    if not report["discrepancy_matrix"]:
        lines.append("- No discrepancies recorded across runs.")
    else:
        lines.append("| Task | Metric | Method | Root Cause | Attribution | Valid Prevalence | Vendors | Arms |")
        lines.append("|---|---|---|---|---|---:|---|---|")
        for row in report["discrepancy_matrix"]:
            lines.append(
                f"| `{row['task_id']}` | `{row['metric_id'] or '-'}` | `{row['method_id'] or '-'}` | "
                f"`{row['root_cause_category']}` | **{row['attribution']}** | "
                f"{row['valid_run_prevalence']:.0%} ({row['valid_hit_count']}/{row['total_valid_task_runs']}) | "
                f"{', '.join(row['vendors_affected']) or '-'} | {', '.join(row['arms_affected'])} |"
            )

    return "\n".join(lines) + "\n"


def aggregate_benchmark_runs(
    *,
    input_paths: list[Path],
    out_dir: Path | None = None,
    registry_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Aggregate graded v1/v2 eval_result records into leaderboard, Study 1-4 breakdowns, Skills lift, and discrepancy matrix."""
    eval_results, discrepancy_by_run = load_graded_runs(input_paths)

    if registry_jsonl is not None:
        upsert_registry_jsonl(registry_jsonl, eval_results)

    groups: dict[tuple[str, str, str, str, str, str, str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in eval_results:
        groups[_extract_group_key(r)].append(r)

    def _vec(r: dict[str, Any]) -> dict[str, Any]:
        return (r.get("summary_scores") or {}).get("scorecard_vector") or {}

    def _bsim_val(r: dict[str, Any]) -> float | None:
        v = _vec(r).get("benchmark_similarity")
        if v is not None:
            return float(v)
        p3b = r.get("pillar_3b_benchmark_similarity") or {}
        if isinstance(p3b, dict) and p3b.get("benchmark_similarity_score") is not None:
            return float(p3b["benchmark_similarity_score"])
        return None

    leaderboard: list[dict[str, Any]] = []
    for (
        study_id,
        task_id,
        sut_id,
        arm,
        harness,
        vendor,
        model,
        setting_profile,
        split,
    ), runs in sorted(groups.items()):
        n_runs = len(runs)
        completed_runs = [r for r in runs if _is_run_completed(r)]
        n_completed = len(completed_runs)
        completion_rate = round(n_completed / n_runs, 4) if n_runs > 0 else 0.0

        integrity_ok_runs = [r for r in runs if (r.get("integrity_gate") or {}).get("integrity_pass")]
        n_integrity_pass = len(integrity_ok_runs)
        n_quarantined = n_runs - n_integrity_pass
        integrity_pass_rate = round(n_integrity_pass / n_runs, 4) if n_runs > 0 else 0.0

        completed_valid_runs = [
            r for r in completed_runs if (r.get("integrity_gate") or {}).get("integrity_pass")
        ]

        valid_by_task: dict[str, list[bool]] = defaultdict(list)
        n_valid_ports = 0
        for r in runs:
            is_valid = bool(
                _is_run_completed(r)
                and (r.get("integrity_gate") or {}).get("integrity_pass")
                and (r.get("summary_scores") or {}).get("valid_port_pass")
            )
            if is_valid:
                n_valid_ports += 1
            valid_by_task[str(r.get("task_id") or "unknown")].append(is_valid)
        pass_at_1, pass_at_k, k_max = _compute_pass_at_k(valid_by_task)

        # Axis 1..4 strictly over completed valid runs (ignoring None; never converting None -> 0.0 or 1.0)
        op_vals = [float(v) for r in completed_valid_runs if (v := _vec(r).get("op_correctness")) is not None]
        sci_vals = [float(v) for r in completed_valid_runs if (v := _vec(r).get("scientific_fidelity")) is not None]
        bsim_vals = [v for r in completed_valid_runs if (v := _bsim_val(r)) is not None]
        disc_vals = [float(v) for r in completed_valid_runs if (v := _vec(r).get("discrepancy_rigor")) is not None]

        # Benchmark similarity across all completed runs with a human anchor
        bsim_completed_anchor_vals = [v for r in completed_runs if (v := _bsim_val(r)) is not None]

        q_all = [
            float(v)
            for r in completed_runs
            if (v := (r.get("summary_scores") or {}).get("unweighted_quality_mean")) is not None
        ]
        q_valid = [
            float(v)
            for r in completed_valid_runs
            if (v := (r.get("summary_scores") or {}).get("valid_unweighted_quality_mean")) is not None
        ]

        # Cost & wall time over ALL runs (including incomplete/failed runs!)
        costs = [float(v) for r in runs if (v := _vec(r).get("normalized_cost_usd")) is not None]
        billed_costs = [float(v) for r in runs if (v := _vec(r).get("actual_billed_cost_usd")) is not None]
        walls = [float(v) for r in runs if (v := _vec(r).get("agent_wall_time_sec")) is not None]
        turns = [
            int(t)
            for r in runs
            if (t := ((r.get("pillar_4_telemetry_cost") or {}).get("activity") or {}).get("num_turns")) is not None
        ]
        interventions = [
            int(hi)
            for r in runs
            if (hi := ((r.get("pillar_4_telemetry_cost") or {}).get("activity") or {}).get("human_interventions")) is not None
        ]

        # Key scientific sub-metrics strictly over completed runs
        taus, val_pass_rates, ratio_errs, oracle_rates, pkg_rates, game_recalls = [], [], [], [], [], []
        for r in completed_runs:
            p1 = r.get("pillar_1_op_correctness") or {}
            p2 = r.get("pillar_2_scientific_fidelity") or {}
            pkg = (p1.get("packaging_completeness") or {}).get("completeness_score")
            if pkg is not None:
                pkg_rates.append(float(pkg))
            grec = (p1.get("gameability_documentation") or {}).get("recall")
            if grec is not None:
                game_recalls.append(float(grec))
            ro = (p2.get("reference_metric_oracle") or {}).get("pass_rate")
            if ro is not None:
                oracle_rates.append(float(ro))
            par = p2.get("full_parity") or p2.get("smoke_parity")
            if par and par.get("status") == "completed":
                ps = par.get("summary") or {}
                if ps.get("mean_kendall_tau") is not None:
                    taus.append(float(ps["mean_kendall_tau"]))
                if ps.get("value_tolerance_pass_rate") is not None:
                    val_pass_rates.append(float(ps["value_tolerance_pass_rate"]))
                if ps.get("mean_ratio_abs_error") is not None:
                    ratio_errs.append(float(ps["mean_ratio_abs_error"]))

        total_cost_all_runs = round(float(sum(costs)), 6) if costs else None
        mean_cost = round(float(np.mean(costs)), 4) if costs else None
        mean_billed_cost = round(float(np.mean(billed_costs)), 4) if billed_costs else None
        cost_per_valid_port = (
            round(float(sum(costs)) / n_valid_ports, 4)
            if (costs and n_valid_ports > 0)
            else None
        )

        failed_gate_counts = dict(
            Counter(
                g
                for r in runs
                for g in ((r.get("integrity_gate") or {}).get("failed_gates") or [])
            )
        )
        failed_stage_counts = dict(
            Counter(
                fs
                for r in runs
                if (
                    fs := (
                        (r.get("completion_gate") or {}).get("failed_stage")
                        or (r.get("summary_scores") or {}).get("failed_stage")
                    )
                )
                is not None
            )
        )

        leaderboard.append(
            {
                "study_id": study_id,
                "task_id": task_id,
                "sut_id": sut_id,
                "arm": arm,
                "harness": harness,
                "vendor": vendor,
                "model": model,
                "setting_profile": setting_profile,
                "task_split": split,
                "n_runs": n_runs,
                "n_completed": n_completed,
                "completion_rate": completion_rate,
                "failed_stage_breakdown": failed_stage_counts,
                "n_integrity_pass": n_integrity_pass,
                "n_quarantined_invalid_integrity": n_quarantined,
                "integrity_pass_rate": integrity_pass_rate,
                "quarantine_gate_breakdown": failed_gate_counts,
                "n_valid_ports": n_valid_ports,
                "valid_port_pass_at_1": pass_at_1 if pass_at_1 is not None else 0.0,
                "valid_port_pass_at_k": pass_at_k if pass_at_k is not None else 0.0,
                "pass_k": k_max,
                "op_correctness": _mean_sd_ci(op_vals),
                "scientific_fidelity": _mean_sd_ci(sci_vals),
                "benchmark_similarity": _mean_sd_ci(bsim_vals),
                "benchmark_similarity_completed_mean": (
                    round(float(np.mean(bsim_completed_anchor_vals)), 4)
                    if bsim_completed_anchor_vals
                    else None
                ),
                "discrepancy_rigor": _mean_sd_ci(disc_vals),
                "unweighted_quality_mean": _mean_sd_ci(q_all),
                "valid_quality_mean": round(float(np.mean(q_valid)), 4) if q_valid else None,
                "mean_kendall_tau": round(float(np.mean(taus)), 4) if taus else None,
                "median_value_parity_pass_rate": round(float(np.median(val_pass_rates)), 4) if val_pass_rates else None,
                "mean_ratio_abs_error": round(float(np.mean(ratio_errs)), 4) if ratio_errs else None,
                "external_oracle_pass_rate": round(float(np.mean(oracle_rates)), 4) if oracle_rates else None,
                "packaging_completeness_rate": round(float(np.mean(pkg_rates)), 4) if pkg_rates else None,
                "gameability_detection_recall": round(float(np.mean(game_recalls)), 4) if game_recalls else None,
                "total_cost_usd": total_cost_all_runs,
                "mean_cost_usd": mean_cost,
                "mean_actual_billed_cost_usd": mean_billed_cost,
                "cost_per_valid_port_usd": cost_per_valid_port,
                "median_wall_time_sec": round(float(np.median(walls)), 3) if walls else None,
                "mean_turns": round(float(np.mean(turns)), 2) if turns else None,
                "mean_human_interventions": round(float(np.mean(interventions)), 2) if interventions else None,
                "pareto_optimal": False,
            }
        )

    _mark_pareto_frontier(leaderboard)

    # Study 1-4 (+ any calibration/legacy) summaries
    rows_by_study: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in leaderboard:
        rows_by_study[row["study_id"]].append(row)

    studies_summary: dict[str, Any] = {}
    all_study_ids = list(KNOWN_STUDY_IDS) + [
        sid for sid in sorted(rows_by_study.keys()) if sid not in KNOWN_STUDY_IDS
    ]
    for sid in all_study_ids:
        s_rows = rows_by_study.get(sid, [])
        s_runs = sum(r["n_runs"] for r in s_rows)
        s_comp = sum(r["n_completed"] for r in s_rows)
        s_int = sum(r["n_integrity_pass"] for r in s_rows)
        s_valid = sum(r["n_valid_ports"] for r in s_rows)
        s_costs = [r["total_cost_usd"] for r in s_rows if r.get("total_cost_usd") is not None]
        s_total_cost = round(sum(s_costs), 6) if s_costs else None
        s_cost_per_valid = (
            round(s_total_cost / s_valid, 4)
            if (s_total_cost is not None and s_valid > 0)
            else None
        )
        studies_summary[sid] = {
            "study_id": sid,
            "n_runs": s_runs,
            "n_completed": s_comp,
            "completion_rate": round(s_comp / s_runs, 4) if s_runs > 0 else 0.0,
            "n_integrity_pass": s_int,
            "n_valid_ports": s_valid,
            "total_cost_usd": s_total_cost,
            "cost_per_valid_port_usd": s_cost_per_valid,
            "rows": s_rows,
        }

    skills_lift = [
        _compute_skills_lift(eval_results, treatment_arm="A3_full_pipeline", baseline_arm="A0_no_skills_bare"),
        _compute_skills_lift(eval_results, treatment_arm="A3_full_pipeline", baseline_arm="A1_no_skills_op_docs"),
    ]
    discrepancy_matrix = _build_discrepancy_matrix(eval_results, discrepancy_by_run)

    total_completed = sum(1 for r in eval_results if _is_run_completed(r))
    total_integrity_pass = sum(
        1 for r in eval_results if (r.get("integrity_gate") or {}).get("integrity_pass")
    )
    total_valid_ports = sum(
        1
        for r in eval_results
        if _is_run_completed(r)
        and (r.get("integrity_gate") or {}).get("integrity_pass")
        and (r.get("summary_scores") or {}).get("valid_port_pass")
    )
    report = {
        "schema_version": "op_eval.leaderboard.v2",
        "total_runs": len(eval_results),
        "total_completed": total_completed,
        "total_integrity_pass": total_integrity_pass,
        "total_valid_ports": total_valid_ports,
        "total_quarantined": len(eval_results) - total_integrity_pass,
        "leaderboard": leaderboard,
        "studies": studies_summary,
        "skills_lift": skills_lift,
        "discrepancy_matrix": discrepancy_matrix,
    }

    if out_dir is not None:
        out_p = Path(out_dir)
        out_p.mkdir(parents=True, exist_ok=True)
        (out_p / "leaderboard.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        csv_fields = [
            "study_id",
            "task_id",
            "sut_id",
            "arm",
            "harness",
            "vendor",
            "model",
            "setting_profile",
            "task_split",
            "n_runs",
            "n_completed",
            "completion_rate",
            "integrity_pass_rate",
            "n_quarantined_invalid_integrity",
            "n_valid_ports",
            "valid_port_pass_at_1",
            "valid_port_pass_at_k",
            "op_correctness_mean",
            "scientific_fidelity_mean",
            "benchmark_similarity_mean",
            "discrepancy_rigor_mean",
            "valid_quality_mean",
            "mean_kendall_tau",
            "total_cost_usd",
            "mean_cost_usd",
            "mean_actual_billed_cost_usd",
            "cost_per_valid_port_usd",
            "median_wall_time_sec",
            "pareto_optimal",
        ]
        with (out_p / "summary_table.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=csv_fields)
            writer.writeheader()
            for r in leaderboard:
                writer.writerow(
                    {
                        "study_id": r["study_id"],
                        "task_id": r["task_id"],
                        "sut_id": r["sut_id"],
                        "arm": r["arm"],
                        "harness": r["harness"],
                        "vendor": r["vendor"],
                        "model": r["model"],
                        "setting_profile": r["setting_profile"],
                        "task_split": r["task_split"],
                        "n_runs": r["n_runs"],
                        "n_completed": r["n_completed"],
                        "completion_rate": r["completion_rate"],
                        "integrity_pass_rate": r["integrity_pass_rate"],
                        "n_quarantined_invalid_integrity": r["n_quarantined_invalid_integrity"],
                        "n_valid_ports": r["n_valid_ports"],
                        "valid_port_pass_at_1": r["valid_port_pass_at_1"],
                        "valid_port_pass_at_k": r["valid_port_pass_at_k"],
                        "op_correctness_mean": r["op_correctness"]["mean"],
                        "scientific_fidelity_mean": r["scientific_fidelity"]["mean"],
                        "benchmark_similarity_mean": r["benchmark_similarity"]["mean"],
                        "discrepancy_rigor_mean": r["discrepancy_rigor"]["mean"],
                        "valid_quality_mean": r["valid_quality_mean"],
                        "mean_kendall_tau": r["mean_kendall_tau"],
                        "total_cost_usd": r["total_cost_usd"],
                        "mean_cost_usd": r["mean_cost_usd"],
                        "mean_actual_billed_cost_usd": r["mean_actual_billed_cost_usd"],
                        "cost_per_valid_port_usd": r["cost_per_valid_port_usd"],
                        "median_wall_time_sec": r["median_wall_time_sec"],
                        "pareto_optimal": r["pareto_optimal"],
                    }
                )
        (out_p / "benchmark_report.md").write_text(
            render_benchmark_report_md(report), encoding="utf-8"
        )

    return report


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Aggregate graded eval_result.json / registry runs into v2 leaderboard, Study 1-4 breakdowns, Skills lift & discrepancy report."
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="Directories containing eval_result.json (+ discrepancies.json) or JSONL registry/runs files",
    )
    p.add_argument("--out-dir", required=True, help="Output directory for leaderboard.json, summary_table.csv, benchmark_report.md")
    p.add_argument("--registry-jsonl", default=None, help="Optional unified_registry.jsonl path to upsert aggregated records")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    report = aggregate_benchmark_runs(
        input_paths=[Path(x) for x in args.inputs],
        out_dir=Path(args.out_dir),
        registry_jsonl=Path(args.registry_jsonl) if args.registry_jsonl else None,
    )
    print(
        f"[REPORT] Aggregated {report['total_runs']} run(s) "
        f"(completed={report['total_completed']}, integrity_pass={report['total_integrity_pass']}, "
        f"valid={report['total_valid_ports']}, quarantined={report['total_quarantined']})"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
