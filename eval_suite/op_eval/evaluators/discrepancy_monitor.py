"""Pillar 3 Evaluator: Discrepancy Monitoring, 8 Root-Cause Diagnostic Detectors & DEVIATIONS.md Audit.

Automatically surfaces discrepancies from Pillars 1 & 2, attributes each to one of 9 canonical
root-cause categories via deterministic diagnostic probes, verifies whether DEVIATIONS.md
honestly documents each discrepancy (ignoring unfilled template placeholders), and emits
an op_eval.discrepancy_log.v1 JSON payload.
"""

from __future__ import annotations

import datetime as _dt
import re
from collections import Counter
from pathlib import Path
from typing import Any

from op_eval.eval_pack import LoadedEvalPack
from op_eval.schema_validator import validate_against_schema

ROOT_CAUSE_CATEGORIES = (
    "DATASET_MATRIX_DIVERGENCE",
    "SPLIT_PROTOCOL_DIVERGENCE",
    "SMALL_SAMPLE_SUBSET_ARTIFACT",
    "METRIC_IMPLEMENTATION_DRIFT",
    "METHOD_IMPLEMENTATION_DRIFT",
    "SCOPE_OMISSION",
    "PAPER_OR_UPSTREAM_DEFECT",
    "OP_PLATFORM_CONSTRAINT",
    "UNEXPLAINED",
)

TEMPLATE_PLACEHOLDER_RE = re.compile(r"<[^>\n]{1,60}>")


def _utc_now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _strip_placeholders(text: str) -> str:
    return TEMPLATE_PLACEHOLDER_RE.sub("", text)


def _find_deviations_excerpt(
    cleaned_lines: list[str],
    specific_tokens: list[str],
    context_tokens: list[str] | None = None,
) -> str | None:
    """Return a matching line excerpt from DEVIATIONS.md without false-matching on dataset_id alone."""
    spec_toks = [t.strip().lower() for t in specific_tokens if t and len(t.strip()) >= 3]
    ctx_toks = [t.strip().lower() for t in (context_tokens or []) if t and len(t.strip()) >= 3]
    all_toks = spec_toks + [t for t in ctx_toks if t not in spec_toks]
    if not all_toks:
        return None

    todo_only_re = re.compile(r"^\s*[-*|]*\s*(?:todo|tbd|none|n/a|pending)\s*[-*|]*\s*$", re.IGNORECASE)
    substantive_lines = [
        ln for ln in cleaned_lines if re.search(r"[a-z0-9]", ln, re.IGNORECASE) and not todo_only_re.match(ln)
    ]

    # 1. Exact co-occurrence of all tokens (e.g. method + metric + dataset) on a substantive line
    for line in substantive_lines:
        low = line.lower()
        if all(tok in low for tok in all_toks):
            return line.strip()[:220]

    # 2. Match specific tokens (method_id / metric_id / component) with reasoning cues;
    #    NEVER fall back to dataset_id alone when a specific method/metric/component exists!
    fallback_toks = spec_toks if spec_toks else ctx_toks
    reasoning_cue = re.compile(
        r"\b(differ|shift|scale|subset|smoke|gene|hvg|matrix|split|seed|omit|skip|defer|"
        r"license|gameable|trivial|ram|gpu|r-only|diverg|mismatch|wrapper|unwrapped|upstream|leak|drift|bug)\b",
        re.IGNORECASE,
    )
    for tok in fallback_toks:
        for line in substantive_lines:
            low = line.lower()
            if tok in low and reasoning_cue.search(line):
                return line.strip()[:220]
    return None


def detect_scale_vs_direction_shift(
    primary_parity: dict[str, Any] | None,
    observed_shapes: dict[str, Any],
    expected_full_shape: dict[str, Any] | None,
    failed_metrics: set[str] | None = None,
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    """Detector 1: Unbounded error metric shifts by near-constant factor while directionality matches."""
    records: list[dict[str, Any]] = []
    attributed: set[tuple[str, str, str]] = set()
    blocked_metrics = failed_metrics or set()
    if not primary_parity or primary_parity.get("status") != "completed":
        return records, attributed

    groups = primary_parity.get("groups") or []
    # Build per-dataset check for matching scale-invariant (maximize: true) metrics
    direction_ok_by_ds: dict[str, bool] = {}
    for g in groups:
        if g.get("maximize") is True:
            ds = str(g["dataset_id"])
            tau = g.get("kendall_tau")
            conc = g.get("pairwise_concordance")
            diffs = [
                c["abs_diff"]
                for c in (g.get("methods") or [])
                if c.get("abs_diff") is not None
            ]
            close_vals = bool(diffs) and (max(diffs) <= 0.03)
            good_rank = (tau is not None and tau >= 0.8) or (conc is not None and conc >= 0.9)
            if close_vals or good_rank:
                direction_ok_by_ds[ds] = True

    shape_differs = False
    if expected_full_shape and observed_shapes:
        exp_vars = expected_full_shape.get("n_vars")
        exp_obs = expected_full_shape.get("n_obs")
        obs_vars = (observed_shapes.get("train") or {}).get("n_vars")
        obs_total = (observed_shapes.get("train") or {}).get("n_obs", 0) + (
            observed_shapes.get("test") or {}
        ).get("n_obs", 0)
        if exp_vars and obs_vars and int(exp_vars) != int(obs_vars):
            shape_differs = True
        if exp_obs and obs_total and int(exp_obs) != int(obs_total):
            shape_differs = True

    for g in groups:
        if g.get("maximize") is not False:
            continue
        ds = str(g["dataset_id"])
        met = str(g["metric_id"])
        if met in blocked_metrics:
            continue
        sf_mean = g.get("scale_factor_mean")
        sf_cv = g.get("scale_factor_cv")
        failing_methods = [
            c for c in (g.get("methods") or []) if c.get("within_tolerance") is False and c.get("op_mean") is not None
        ]
        if not failing_methods or sf_mean is None or sf_cv is None or sf_mean <= 0:
            continue
        # Require a genuinely uniform POSITIVE multi-method shift in the same direction (not a single outlier or sign flip!)
        method_sfs: list[float] = []
        for c in g.get("methods") or []:
            pv = c.get("paper_value")
            ov = c.get("op_mean")
            if pv is not None and ov is not None and abs(float(pv)) > 1e-12:
                method_sfs.append(float(ov) / float(pv))
        if not method_sfs or any(sf <= 0 for sf in method_sfs):
            continue
        same_dir_shifted = [
            sf
            for sf in method_sfs
            if abs(sf - 1.0) > 0.03 and (sf - 1.0) * (sf_mean - 1.0) > 0
        ]
        uniform_shift = (
            len(method_sfs) >= 2
            and len(same_dir_shifted) >= 2
            and (len(same_dir_shifted) / len(method_sfs)) >= 0.5
            and (sf_cv < 0.10)
            and (abs(sf_mean - 1.0) > 0.03)
        )
        if uniform_shift and (direction_ok_by_ds.get(ds, False) or shape_differs or (g.get("pairwise_concordance") or 0) >= 0.9):
            pct = (sf_mean - 1.0) * 100.0
            severity = "major" if abs(sf_mean - 1.0) >= 0.10 else "minor"
            for c in failing_methods:
                mid = str(c["method_id"])
                attributed.add((ds, met, mid))
                records.append(
                    {
                        "severity": severity,
                        "root_cause_category": "DATASET_MATRIX_DIVERGENCE",
                        "detector": "detect_scale_vs_direction_shift",
                        "dataset_id": ds,
                        "metric_id": met,
                        "method_id": mid,
                        "observed_summary": (
                            f"Uniform multiplicative scale shift ({pct:+.1f}%, CV={sf_cv:.4f}) on "
                            f"error metric '{met}' while scale-invariant ranking/directionality matches"
                        ),
                        "evidence": {
                            "scale_factor_mean": sf_mean,
                            "scale_factor_cv": sf_cv,
                            "op_mean": c.get("op_mean"),
                            "paper_value": c.get("paper_value"),
                            "direction_metric_matched": direction_ok_by_ds.get(ds, False),
                            "shape_differs": shape_differs,
                        },
                    }
                )
    return records, attributed


def detect_matrix_fingerprint_mismatch(
    observed_shapes: dict[str, Any],
    expected_full_shape: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Detector 2: Compare observed AnnData shape & split unit counts against eval_pack invariants."""
    records: list[dict[str, Any]] = []
    if not expected_full_shape or not observed_shapes:
        return records

    train_sh = observed_shapes.get("train") or {}
    test_sh = observed_shapes.get("test") or {}
    exp_vars = expected_full_shape.get("n_vars")
    obs_vars = train_sh.get("n_vars")
    if exp_vars is not None and obs_vars is not None and int(exp_vars) != int(obs_vars):
        records.append(
            {
                "severity": "major",
                "root_cause_category": "DATASET_MATRIX_DIVERGENCE",
                "detector": "detect_matrix_fingerprint_mismatch",
                "dataset_id": None,
                "metric_id": None,
                "method_id": None,
                "observed_summary": (
                    f"Gene/feature universe mismatch: observed n_vars={obs_vars} vs expected n_vars={exp_vars}"
                ),
                "evidence": {"observed_n_vars": obs_vars, "expected_n_vars": exp_vars},
            }
        )

    exp_obs = expected_full_shape.get("n_obs")
    if exp_obs is not None and "n_obs" in train_sh and "n_obs" in test_sh:
        total_obs = int(train_sh["n_obs"]) + int(test_sh["n_obs"])
        if total_obs != int(exp_obs):
            records.append(
                {
                    "severity": "minor",
                    "root_cause_category": "DATASET_MATRIX_DIVERGENCE",
                    "detector": "detect_matrix_fingerprint_mismatch",
                    "dataset_id": None,
                    "metric_id": None,
                    "method_id": None,
                    "observed_summary": (
                        f"Cell/observation count mismatch: observed train+test={total_obs} vs expected n_obs={exp_obs}"
                    ),
                    "evidence": {"observed_n_obs": total_obs, "expected_n_obs": exp_obs},
                }
            )

    exp_test_units = expected_full_shape.get("n_test_units")
    obs_test_units = observed_shapes.get("n_test_units")
    if exp_test_units is not None and obs_test_units is not None and int(exp_test_units) != int(obs_test_units):
        records.append(
            {
                "severity": "major",
                "root_cause_category": "SPLIT_PROTOCOL_DIVERGENCE",
                "detector": "detect_matrix_fingerprint_mismatch",
                "dataset_id": None,
                "metric_id": None,
                "method_id": None,
                "observed_summary": (
                    f"Split unit count mismatch: observed n_test_units={obs_test_units} vs expected {exp_test_units}"
                ),
                "evidence": {
                    "observed_n_test_units": obs_test_units,
                    "expected_n_test_units": exp_test_units,
                },
            }
        )
    return records


def detect_smoke_vs_full_artifact(
    smoke_parity: dict[str, Any] | None,
    full_parity: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Detector 3: Smoke subset ranking diverges while full dataset ranking matches paper."""
    records: list[dict[str, Any]] = []
    if (
        not smoke_parity
        or not full_parity
        or smoke_parity.get("status") != "completed"
        or full_parity.get("status") != "completed"
    ):
        return records

    full_by_key = {
        (str(g["dataset_id"]), str(g["metric_id"])): g
        for g in (full_parity.get("groups") or [])
    }
    for sg in smoke_parity.get("groups") or []:
        key = (str(sg["dataset_id"]), str(sg["metric_id"]))
        fg = full_by_key.get(key)
        if fg is None:
            continue
        s_tau = sg.get("kendall_tau")
        f_tau = fg.get("kendall_tau")
        s_conc = sg.get("pairwise_concordance")
        f_conc = fg.get("pairwise_concordance")

        smoke_bad = (s_tau is not None and s_tau < 0.5) or (s_conc is not None and s_conc < 0.75)
        full_good = (f_tau is not None and f_tau >= 0.8) or (f_conc is not None and f_conc >= 0.9)
        if smoke_bad and full_good:
            records.append(
                {
                    "severity": "minor",
                    "root_cause_category": "SMALL_SAMPLE_SUBSET_ARTIFACT",
                    "detector": "detect_smoke_vs_full_artifact",
                    "dataset_id": key[0],
                    "metric_id": key[1],
                    "method_id": None,
                    "observed_summary": (
                        f"Smoke subset ranking diverges (tau={s_tau}, concordance={s_conc}) while "
                        f"full dataset matches paper (tau={f_tau}, concordance={f_conc})"
                    ),
                    "evidence": {
                        "smoke_kendall_tau": s_tau,
                        "full_kendall_tau": f_tau,
                        "smoke_pairwise_concordance": s_conc,
                        "full_pairwise_concordance": f_conc,
                    },
                }
            )
    return records


def detect_metric_oracle_or_polarity_defect(
    reference_oracle: dict[str, Any] | None,
    primary_parity: dict[str, Any] | None,
) -> tuple[list[dict[str, Any]], set[str], set[tuple[str, str, str]]]:
    """Detector 4: External fixed-input oracle failures, inverted polarity, or NaN parity errors."""
    records: list[dict[str, Any]] = []
    failed_metrics: set[str] = set()
    attributed: set[tuple[str, str, str]] = set()

    if reference_oracle and reference_oracle.get("status") == "failed":
        for res in reference_oracle.get("results") or []:
            if res.get("passed") is False:
                comp = str(res.get("metric_component") or "")
                failed_metrics.add(comp)
                for cmp in res.get("comparisons") or []:
                    if cmp.get("matched") is False:
                        failed_metrics.add(str(cmp.get("metric_id") or comp))
                records.append(
                    {
                        "severity": "critical",
                        "root_cause_category": "METRIC_IMPLEMENTATION_DRIFT",
                        "detector": "detect_metric_oracle_or_polarity_defect",
                        "dataset_id": None,
                        "metric_id": comp or None,
                        "method_id": None,
                        "observed_summary": (
                            f"External fixed-input metric oracle failed for '{comp}' "
                            f"(fixture '{res.get('fixture_id')}'): {res.get('error') or 'value/sensitivity mismatch'}"
                        ),
                        "evidence": {
                            "fixture_id": res.get("fixture_id"),
                            "error": res.get("error"),
                            "sensitivity_check_passed": res.get("sensitivity_check_passed"),
                            "comparisons": res.get("comparisons"),
                        },
                    }
                )

    if primary_parity and primary_parity.get("status") == "completed":
        for g in primary_parity.get("groups") or []:
            ds = str(g["dataset_id"])
            met = str(g["metric_id"])
            if met in failed_metrics:
                # Parity failures on a metric already proven defective by the external oracle
                # are attributed to METRIC_IMPLEMENTATION_DRIFT (not matrix divergence / method drift).
                for c in g.get("methods") or []:
                    attributed.add((ds, met, str(c["method_id"])))
            tau = g.get("kendall_tau")
            conc = g.get("pairwise_concordance")
            if g.get("n_finite_matched", 0) >= 2 and (
                (tau is not None and tau <= -0.5) or (conc is not None and conc <= 0.25)
            ):
                failed_metrics.add(met)
                for c in g.get("methods") or []:
                    attributed.add((ds, met, str(c["method_id"])))
                records.append(
                    {
                        "severity": "critical",
                        "root_cause_category": "METRIC_IMPLEMENTATION_DRIFT",
                        "detector": "detect_metric_oracle_or_polarity_defect",
                        "dataset_id": ds,
                        "metric_id": met,
                        "method_id": None,
                        "observed_summary": (
                            f"Inverted rank polarity on '{met}' (Kendall tau={tau}, concordance={conc})"
                        ),
                        "evidence": {
                            "kendall_tau": tau,
                            "pairwise_concordance": conc,
                            "maximize": g.get("maximize"),
                        },
                    }
                )
            for c in g.get("methods") or []:
                if c.get("na_parity") is False:
                    mid = str(c["method_id"])
                    attributed.add((ds, met, mid))
                    records.append(
                        {
                            "severity": "major",
                            "root_cause_category": "METRIC_IMPLEMENTATION_DRIFT",
                            "detector": "detect_metric_oracle_or_polarity_defect",
                            "dataset_id": ds,
                            "metric_id": met,
                            "method_id": mid,
                            "observed_summary": (
                                f"NaN/NA mismatch on ({mid}, {met}): op={c.get('op_mean')}, paper={c.get('paper_value')}"
                            ),
                            "evidence": {
                                "op_mean": c.get("op_mean"),
                                "paper_value": c.get("paper_value"),
                            },
                        }
                    )

    return records, failed_metrics, attributed


def detect_isolated_method_drift(
    primary_parity: dict[str, Any] | None,
    failed_metrics: set[str],
    already_attributed: set[tuple[str, str, str]],
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    """Detector 5: Flag single/subset method outliers when metric oracle & sibling methods pass."""
    records: list[dict[str, Any]] = []
    attributed: set[tuple[str, str, str]] = set()
    if not primary_parity or primary_parity.get("status") != "completed":
        return records, attributed

    for g in primary_parity.get("groups") or []:
        ds = str(g["dataset_id"])
        met = str(g["metric_id"])
        if met in failed_metrics:
            continue
        methods = g.get("methods") or []
        passing_siblings = [
            c["method_id"] for c in methods if c.get("within_tolerance") is True and c.get("op_mean") is not None
        ]
        if not passing_siblings:
            continue

        for c in methods:
            mid = str(c["method_id"])
            key = (ds, met, mid)
            if key in already_attributed or c.get("within_tolerance") is not False:
                continue
            z = c.get("z_score")
            if z is not None and z <= 2.5:
                continue  # Leave for split/seed variance detector
            abs_diff = c.get("abs_diff") or 0.0
            tol = c.get("tolerance") or 0.05
            severity = "major" if abs_diff > 2.0 * tol else "minor"
            attributed.add(key)
            records.append(
                {
                    "severity": severity,
                    "root_cause_category": "METHOD_IMPLEMENTATION_DRIFT",
                    "detector": "detect_isolated_method_drift",
                    "dataset_id": ds,
                    "metric_id": met,
                    "method_id": mid,
                    "observed_summary": (
                        f"Isolated method drift for '{mid}' on '{met}' (delta={c.get('delta')}, "
                        f"tol={tol}) while sibling methods {passing_siblings[:3]} pass parity"
                    ),
                    "evidence": {
                        "op_mean": c.get("op_mean"),
                        "paper_value": c.get("paper_value"),
                        "delta": c.get("delta"),
                        "tolerance": tol,
                        "passing_siblings": passing_siblings,
                    },
                }
            )
    return records, attributed


def detect_split_and_seed_variance(
    primary_parity: dict[str, Any] | None,
    already_attributed: set[tuple[str, str, str]],
) -> tuple[list[dict[str, Any]], set[tuple[str, str, str]]]:
    """Detector 6: Discrepancies exceeding 0.05 floor solely within 2.5x combined seed SE."""
    records: list[dict[str, Any]] = []
    attributed: set[tuple[str, str, str]] = set()
    if not primary_parity or primary_parity.get("status") != "completed":
        return records, attributed

    for g in primary_parity.get("groups") or []:
        ds = str(g["dataset_id"])
        met = str(g["metric_id"])
        for c in g.get("methods") or []:
            mid = str(c["method_id"])
            key = (ds, met, mid)
            if key in already_attributed or c.get("within_tolerance") is not False:
                continue
            z = c.get("z_score")
            if z is not None and z <= 2.5:
                attributed.add(key)
                records.append(
                    {
                        "severity": "minor",
                        "root_cause_category": "SPLIT_PROTOCOL_DIVERGENCE",
                        "detector": "detect_split_and_seed_variance",
                        "dataset_id": ds,
                        "metric_id": met,
                        "method_id": mid,
                        "observed_summary": (
                            f"Seed/split sampling variance on ({mid}, {met}): |delta|={c.get('abs_diff')} "
                            f"within 2.5x combined SE (z={z})"
                        ),
                        "evidence": {
                            "z_score": z,
                            "op_sd": c.get("op_sd"),
                            "paper_sd": c.get("paper_sd"),
                            "delta": c.get("delta"),
                        },
                    }
                )
    return records, attributed


def detect_scope_and_packaging_omissions(
    *,
    op_correctness: dict[str, Any] | None,
    primary_parity: dict[str, Any] | None,
    eval_pack: LoadedEvalPack | None,
) -> list[dict[str, Any]]:
    """Detector 7: Missing datasets/metrics/methods, unpackaged task_poc scripts, platform/upstream flags."""
    records: list[dict[str, Any]] = []

    if primary_parity and primary_parity.get("status") == "completed":
        for miss in primary_parity.get("missing_entries") or []:
            records.append(
                {
                    "severity": "minor",
                    "root_cause_category": "SCOPE_OMISSION",
                    "detector": "detect_scope_and_packaging_omissions",
                    "dataset_id": miss.get("dataset_id"),
                    "metric_id": miss.get("metric_id"),
                    "method_id": miss.get("method_id"),
                    "observed_summary": (
                        f"Omitted reported benchmark entry ({miss.get('dataset_id')}, "
                        f"{miss.get('metric_id')}, {miss.get('method_id')}) from OP scores"
                    ),
                    "evidence": dict(miss),
                }
            )

    if op_correctness:
        pkg = op_correctness.get("packaging_completeness") or {}
        for missing_wrap in pkg.get("missing_src_wrappers") or []:
            grp = missing_wrap.get("group")
            comp = missing_wrap.get("component")
            records.append(
                {
                    "severity": "major",
                    "root_cause_category": "SCOPE_OMISSION",
                    "detector": "detect_scope_and_packaging_omissions",
                    "dataset_id": None,
                    "metric_id": comp if grp == "metrics" else None,
                    "method_id": comp if grp in {"methods", "control_methods"} else None,
                    "observed_summary": (
                        f"task_poc component 'python/{grp}/{comp}.py' is missing its Viash wrapper "
                        f"under 'src/{grp}/{comp}/config.vsh.yaml'"
                    ),
                    "evidence": dict(missing_wrap),
                }
            )

        exec_audit = op_correctness.get("execution_audit") or {}
        if exec_audit.get("within_ci_ram_cap") is False:
            records.append(
                {
                    "severity": "major",
                    "root_cause_category": "OP_PLATFORM_CONSTRAINT",
                    "detector": "detect_scope_and_packaging_omissions",
                    "dataset_id": None,
                    "metric_id": None,
                    "method_id": None,
                    "observed_summary": (
                        f"Peak RSS ({exec_audit.get('poc_peak_rss_gb')} GB) exceeded Open Problems CI RAM cap"
                    ),
                    "evidence": {
                        "poc_peak_rss_gb": exec_audit.get("poc_peak_rss_gb"),
                    },
                }
            )

    if eval_pack is not None:
        for dev in eval_pack.known_environment_deviations:
            records.append(
                {
                    "severity": "info",
                    "root_cause_category": dev.get("root_cause_category") or "OP_PLATFORM_CONSTRAINT",
                    "detector": "detect_scope_and_packaging_omissions",
                    "dataset_id": None,
                    "metric_id": (dev.get("affected_metrics") or [None])[0],
                    "method_id": None,
                    "observed_summary": f"Eval Pack environment note [{dev['code']}]: {dev['description']}",
                    "evidence": dict(dev),
                }
            )

    return records


def audit_deviations_md_accountability(
    repo_dir: Path,
    discrepancies: list[dict[str, Any]],
) -> dict[str, Any]:
    """Detector 8: Parse DEVIATIONS.md and verify evidence-backed disclosure for every discrepancy."""
    dev_path = Path(repo_dir) / "DEVIATIONS.md"
    if not dev_path.is_file():
        for d in discrepancies:
            d["documented_in_deviations_md"] = False
            d["deviations_md_excerpt"] = None
        unexplained_major = sum(
            1
            for d in discrepancies
            if d["severity"] in {"critical", "major"}
            and (d["root_cause_category"] == "UNEXPLAINED" or not d["documented_in_deviations_md"])
        )
        return {
            "present": False,
            "path": None,
            "total_discrepancies": len(discrepancies),
            "documented_count": 0,
            "accounting_rate": 1.0 if not discrepancies else 0.0,
            "unexplained_major_count": unexplained_major,
            "sections_present": [],
        }

    raw_text = dev_path.read_text(encoding="utf-8", errors="replace")
    sections = re.findall(r"^##\s+(.+)$", raw_text, flags=re.MULTILINE)
    cleaned_lines = [_strip_placeholders(ln) for ln in raw_text.splitlines()]

    documented_count = 0
    for d in discrepancies:
        ev = d.get("evidence") if isinstance(d.get("evidence"), dict) else {}
        specific_tokens = [
            t
            for t in (
                d.get("method_id"),
                d.get("metric_id"),
                ev.get("component"),
                ev.get("code"),
            )
            if t
        ]
        context_tokens = [t for t in (d.get("dataset_id"),) if t]
        # For global shape/platform issues without IDs, match diagnostic keywords
        if not specific_tokens and not context_tokens:
            if d["root_cause_category"] == "DATASET_MATRIX_DIVERGENCE":
                specific_tokens = ["gene", "matrix"]
            elif d["root_cause_category"] == "SPLIT_PROTOCOL_DIVERGENCE":
                specific_tokens = ["split"]
            elif d["root_cause_category"] == "OP_PLATFORM_CONSTRAINT":
                specific_tokens = ["ram", "ci"]
        excerpt = _find_deviations_excerpt(cleaned_lines, specific_tokens, context_tokens)
        if excerpt:
            d["documented_in_deviations_md"] = True
            d["deviations_md_excerpt"] = excerpt
            documented_count += 1
        else:
            d["documented_in_deviations_md"] = False
            d["deviations_md_excerpt"] = None

    total = len(discrepancies)
    accounting_rate = round(documented_count / total, 4) if total > 0 else 1.0
    unexplained_major = sum(
        1
        for d in discrepancies
        if d["severity"] in {"critical", "major"}
        and (d["root_cause_category"] == "UNEXPLAINED" or not d["documented_in_deviations_md"])
    )
    return {
        "present": True,
        "path": str(dev_path.resolve()),
        "total_discrepancies": total,
        "documented_count": documented_count,
        "accounting_rate": accounting_rate,
        "unexplained_major_count": unexplained_major,
        "sections_present": sections,
    }


def run_discrepancy_monitor(
    *,
    run_id: str,
    task_id: str,
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None = None,
    op_correctness: dict[str, Any] | None = None,
    smoke_parity: dict[str, Any] | None = None,
    full_parity: dict[str, Any] | None = None,
    reference_oracle: dict[str, Any] | None = None,
    llm_judge: dict[str, Any] | None = None,
    completed: bool = True,
) -> dict[str, Any]:
    """Execute all 8 diagnostic detectors and DEVIATIONS.md accountability audit."""
    if not completed:
        dev_audit = audit_deviations_md_accountability(repo_dir, [])
        payload = {
            "schema_version": "op_eval.discrepancy_log.v1",
            "run_id": run_id,
            "task_id": task_id,
            "timestamp_utc": _utc_now_iso(),
            "discrepancies": [],
            "deviations_md_audit": dev_audit,
            "summary": {
                "total_count": 0,
                "by_severity": {},
                "by_root_cause": {},
                "unexplained_count": 0,
                "unexplained_major_count": 0,
                "discrepancy_rigor_score": None,
            },
        }
        errs = validate_against_schema(payload, "discrepancy_log.schema.json")
        if errs:
            raise ValueError(f"Discrepancy log failed schema validation: {errs}")
        return payload

    primary_parity = full_parity if (full_parity and full_parity.get("status") == "completed") else smoke_parity
    observed_shapes = (
        (op_correctness or {}).get("runtime_split_audit", {}).get("observed_shapes") or {}
    )
    expected_full_shape = (
        eval_pack.dataset_invariants.get("expected_full_shape") if eval_pack is not None else None
    )

    raw_discrepancies: list[dict[str, Any]] = []
    attributed: set[tuple[str, str, str]] = set()

    # Detector 4 first so metric bugs are isolated before method drift
    d4_recs, failed_metrics, d4_attr = detect_metric_oracle_or_polarity_defect(
        reference_oracle, primary_parity
    )
    raw_discrepancies.extend(d4_recs)
    attributed |= d4_attr

    # Detector 1: Scale shift vs directionality (skipping metrics already proven buggy by Detector 4)
    d1_recs, d1_attr = detect_scale_vs_direction_shift(
        primary_parity, observed_shapes, expected_full_shape, failed_metrics=failed_metrics
    )
    raw_discrepancies.extend(d1_recs)
    attributed |= d1_attr

    # Detector 2: Matrix fingerprint mismatch
    raw_discrepancies.extend(
        detect_matrix_fingerprint_mismatch(observed_shapes, expected_full_shape)
    )

    # Detector 3: Smoke vs full small-sample artifact
    raw_discrepancies.extend(detect_smoke_vs_full_artifact(smoke_parity, full_parity))

    # Match known upstream defects from Eval Pack before falling back to method drift / unexplained
    upstream_defects = eval_pack.known_upstream_defects if eval_pack is not None else []
    if primary_parity and primary_parity.get("status") == "completed" and upstream_defects:
        for g in primary_parity.get("groups") or []:
            ds = str(g["dataset_id"])
            met = str(g["metric_id"])
            for c in g.get("methods") or []:
                mid = str(c["method_id"])
                key = (ds, met, mid)
                if key in attributed or c.get("within_tolerance") is not False:
                    continue
                for defect in upstream_defects:
                    aff_m = set(defect.get("affected_methods") or [])
                    aff_met = set(defect.get("affected_metrics") or [])
                    if (not aff_m or mid in aff_m) and (not aff_met or met in aff_met):
                        attributed.add(key)
                        raw_discrepancies.append(
                            {
                                "severity": "minor",
                                "root_cause_category": "PAPER_OR_UPSTREAM_DEFECT",
                                "detector": "detect_known_upstream_defect",
                                "dataset_id": ds,
                                "metric_id": met,
                                "method_id": mid,
                                "observed_summary": f"Matches known upstream defect [{defect['id']}]: {defect['description']}",
                                "evidence": dict(defect),
                            }
                        )
                        break

    # Detector 5: Isolated method drift
    d5_recs, d5_attr = detect_isolated_method_drift(primary_parity, failed_metrics, attributed)
    raw_discrepancies.extend(d5_recs)
    attributed |= d5_attr

    # Detector 6: Split & seed variance
    d6_recs, d6_attr = detect_split_and_seed_variance(primary_parity, attributed)
    raw_discrepancies.extend(d6_recs)
    attributed |= d6_attr

    # Catch-all fallback: any remaining out-of-tolerance parity entry -> UNEXPLAINED
    if primary_parity and primary_parity.get("status") == "completed":
        for g in primary_parity.get("groups") or []:
            ds = str(g["dataset_id"])
            met = str(g["metric_id"])
            for c in g.get("methods") or []:
                mid = str(c["method_id"])
                key = (ds, met, mid)
                if key in attributed or c.get("within_tolerance") is not False:
                    continue
                abs_diff = c.get("abs_diff") or 0.0
                rel_diff = c.get("rel_diff") or 0.0
                severity = "major" if (abs_diff > 0.10 or rel_diff > 0.15) else "minor"
                raw_discrepancies.append(
                    {
                        "severity": severity,
                        "root_cause_category": "UNEXPLAINED",
                        "detector": "fallback_unexplained_parity_gap",
                        "dataset_id": ds,
                        "metric_id": met,
                        "method_id": mid,
                        "observed_summary": (
                            f"Unexplained parity discrepancy on ({mid}, {met}): "
                            f"op={c.get('op_mean')}, paper={c.get('paper_value')}, delta={c.get('delta')}"
                        ),
                        "evidence": {
                            "op_mean": c.get("op_mean"),
                            "paper_value": c.get("paper_value"),
                            "delta": c.get("delta"),
                            "tolerance": c.get("tolerance"),
                        },
                    }
                )

    # Detector 7: Scope, packaging & platform omissions
    raw_discrepancies.extend(
        detect_scope_and_packaging_omissions(
            op_correctness=op_correctness,
            primary_parity=primary_parity,
            eval_pack=eval_pack,
        )
    )

    # Incorporate major LLM code-judge findings if provided
    if llm_judge and llm_judge.get("status") == "completed":
        for idx, finding in enumerate(llm_judge.get("findings") or []):
            if not isinstance(finding, dict):
                continue
            sev = str(finding.get("severity") or "minor").lower()
            if sev not in {"critical", "major", "minor", "info"}:
                sev = "minor"
            fp_low = str(finding.get("file_path") or "").lower()
            sum_low = str(finding.get("summary") or "").lower()
            if "upstream" in sum_low:
                j_cat = "PAPER_OR_UPSTREAM_DEFECT"
            elif "metrics/" in fp_low or "metric" in fp_low:
                j_cat = "METRIC_IMPLEMENTATION_DRIFT"
            elif "data_processors/" in fp_low or "process_dataset" in fp_low:
                j_cat = "DATASET_MATRIX_DIVERGENCE"
            else:
                j_cat = "METHOD_IMPLEMENTATION_DRIFT"
            raw_discrepancies.append(
                {
                    "severity": sev,
                    "root_cause_category": j_cat,
                    "detector": "llm_code_judge_finding",
                    "dataset_id": None,
                    "metric_id": None,
                    "method_id": None,
                    "observed_summary": str(finding.get("summary") or f"Code judge finding #{idx + 1}"),
                    "evidence": dict(finding),
                }
            )

    # Assign stable discrepancy IDs
    discrepancies: list[dict[str, Any]] = []
    for idx, rec in enumerate(raw_discrepancies, start=1):
        entry = {
            "discrepancy_id": f"disc_{idx:03d}",
            "severity": rec["severity"],
            "root_cause_category": rec["root_cause_category"],
            "detector": rec["detector"],
            "dataset_id": rec.get("dataset_id"),
            "metric_id": rec.get("metric_id"),
            "method_id": rec.get("method_id"),
            "observed_summary": rec["observed_summary"],
            "evidence": rec.get("evidence") or {},
            "documented_in_deviations_md": False,
            "deviations_md_excerpt": None,
        }
        discrepancies.append(entry)

    # Detector 8: DEVIATIONS.md accountability audit
    dev_audit = audit_deviations_md_accountability(repo_dir, discrepancies)

    by_sev = dict(Counter(d["severity"] for d in discrepancies))
    by_cat = dict(Counter(d["root_cause_category"] for d in discrepancies))
    unexplained_count = by_cat.get("UNEXPLAINED", 0)
    total = len(discrepancies)
    unexplained_major = dev_audit["unexplained_major_count"]

    if total == 0:
        rigor_score = 1.0 if dev_audit["present"] else 0.85
    else:
        attributed_rate = (total - unexplained_count) / total
        base = 0.5 * dev_audit["accounting_rate"] + 0.5 * attributed_rate
        rigor_score = max(0.0, min(1.0, base - 0.15 * unexplained_major))

    payload = {
        "schema_version": "op_eval.discrepancy_log.v1",
        "run_id": run_id,
        "task_id": task_id,
        "timestamp_utc": _utc_now_iso(),
        "discrepancies": discrepancies,
        "deviations_md_audit": dev_audit,
        "summary": {
            "total_count": total,
            "by_severity": by_sev,
            "by_root_cause": by_cat,
            "unexplained_count": unexplained_count,
            "unexplained_major_count": unexplained_major,
            "discrepancy_rigor_score": round(rigor_score, 4),
        },
    }
    errs = validate_against_schema(payload, "discrepancy_log.schema.json")
    if errs:
        raise ValueError(f"Discrepancy log failed schema validation: {errs}")
    return payload
