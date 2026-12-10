"""Pillar 2B Evaluator: Task-Agnostic Multi-Seed Publication Parity Engine.

Compares Open Problems benchmark execution outputs (score_uns.yaml, scores.csv, *.score.json,
multi-seed CSVs) against isolated private reported_results.json (op_port.reported_results.v1),
computing rank fidelity, value fidelity, scale-invariant ratio fidelity, and coverage fidelity.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from scipy.stats import kendalltau, spearmanr


class _PermissiveSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that strips unknown Groovy/Viash tags without executing code."""


def _construct_undefined_tag(loader: yaml.SafeLoader, node: yaml.Node) -> Any:
    if isinstance(node, yaml.ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, yaml.SequenceNode):
        return loader.construct_sequence(node)
    if isinstance(node, yaml.MappingNode):
        return loader.construct_mapping(node)
    return None


_PermissiveSafeLoader.add_constructor(None, _construct_undefined_tag)


def _parse_float_or_nan(val: Any) -> float:
    if val is None or isinstance(val, bool):
        return float("nan")
    if isinstance(val, str):
        s = val.strip().lower()
        if s in {"", "nan", ".nan", "na", "n/a", "null", "none"}:
            return float("nan")
    try:
        f = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return f if math.isfinite(f) else float("nan")


def load_op_score_rows(source_path: str | Path) -> list[dict[str, Any]]:
    """Load OP scores from a file or results directory using canonical Open Problems precedence."""
    path = Path(source_path).resolve()
    rows: list[dict[str, Any]] = []

    if path.is_file():
        return _load_single_score_file(path)

    if not path.is_dir():
        raise FileNotFoundError(f"Score path does not exist: {path}")

    # 1. <path>/score_uns.yaml
    score_uns = path / "score_uns.yaml"
    if score_uns.is_file():
        return _load_single_score_file(score_uns)

    # 2. <path>/results/score_uns.yaml
    nested_score_uns = path / "results" / "score_uns.yaml"
    if nested_score_uns.is_file():
        return _load_single_score_file(nested_score_uns)

    # 3. <path>/score.json
    direct_json = path / "score.json"
    if direct_json.is_file():
        return _load_single_score_file(direct_json)

    # 4. <path>/scores.json
    direct_scores_json = path / "scores.json"
    if direct_scores_json.is_file():
        return _load_single_score_file(direct_scores_json)

    # 5. <path>/scores.csv
    direct_csv = path / "scores.csv"
    if direct_csv.is_file():
        return _load_single_score_file(direct_csv)

    # 6. Recursive score_uns.yaml
    yaml_files = sorted(path.rglob("score_uns.yaml"))
    for yp in yaml_files:
        try:
            rows.extend(_load_single_score_file(yp))
        except Exception:
            continue
    if rows:
        return rows

    # 7. Recursive *.score.json / *.json (excluding report/ and non-score metadata)
    def _is_in_report_dir(p: Path) -> bool:
        try:
            rel_parts = p.relative_to(path).parts
        except ValueError:
            rel_parts = p.parts
        return "report" in rel_parts[:-1] or p.parent.name == "report"

    all_json = [p for p in sorted(path.rglob("*.json")) if not _is_in_report_dir(p)]
    score_json_first = [p for p in all_json if p.name.endswith(".score.json")]
    other_json = [p for p in all_json if not p.name.endswith(".score.json")]
    for group in (score_json_first, other_json):
        for jp in group:
            try:
                rows.extend(_load_single_score_file(jp))
            except Exception:
                continue
        if rows:
            return rows

    # 8. Recursive scores.csv
    csv_files = sorted(path.rglob("scores.csv"))
    for cp in csv_files:
        rows.extend(_load_single_score_file(cp))
    if rows:
        return rows

    # 9. <path>/score.h5ad or recursive *.h5ad
    direct_h5ad = path / "score.h5ad"
    if direct_h5ad.is_file():
        return _load_single_score_file(direct_h5ad)
    for hp in sorted(path.rglob("*.h5ad")):
        try:
            loaded = _load_single_score_file(hp)
            if loaded:
                return loaded
        except Exception:
            continue

    raise ValueError(f"No readable OP score files found under {path}")


def _load_single_score_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    rows: list[dict[str, Any]] = []

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                ds = str(row.get("dataset_id") or "").strip()
                norm = str(row.get("normalization_id") or "default").strip()
                mid = str(row.get("method_id") or "").strip()
                metric_id = str(row.get("metric_id") or "").strip()
                if not (ds and mid and metric_id):
                    continue
                seed_raw = row.get("seed") or row.get("replicate")
                rows.append(
                    {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "method_id": mid,
                        "metric_id": metric_id,
                        "value": _parse_float_or_nan(row.get("metric_value")),
                        "seed": str(seed_raw).strip() if seed_raw not in (None, "") else None,
                    }
                )
        return rows

    if suffix == ".h5ad":
        import anndata  # type: ignore[import-untyped]

        ad = anndata.read_h5ad(path)
        raw = dict(ad.uns).get("score_uns", dict(ad.uns))
        if hasattr(raw, "to_dict") and not isinstance(raw, dict):
            raw = raw.to_dict(orient="records")
        elif isinstance(raw, dict) and all(
            k in raw for k in ("dataset_id", "normalization_id", "method_id", "metric_ids", "metric_values")
        ) and isinstance(raw["method_id"], (list, tuple)):
            n = len(raw["method_id"])
            raw = [
                {
                    "dataset_id": raw["dataset_id"][i],
                    "normalization_id": raw["normalization_id"][i],
                    "method_id": raw["method_id"][i],
                    "metric_ids": list(raw["metric_ids"][i]),
                    "metric_values": list(raw["metric_values"][i]),
                }
                for i in range(n)
            ]
    elif suffix in {".yaml", ".yml"}:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_PermissiveSafeLoader)
    elif suffix == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
    else:
        raise ValueError(f"Unsupported score file extension: {path}")

    if isinstance(raw, dict) and "score_uns" in raw:
        raw = raw["score_uns"]
    if isinstance(raw, dict) and "metric_ids" in raw and "metric_values" in raw:
        records = [raw]
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError(f"Unrecognized score structure in {path}")

    for rec in records:
        if not isinstance(rec, dict):
            continue
        if "metric_ids" in rec and "metric_values" in rec:
            ds = str(rec.get("dataset_id") or "")
            norm = str(rec.get("normalization_id") or "default")
            mid = str(rec.get("method_id") or "")
            seed = rec.get("seed") or rec.get("replicate")
            for m_id, m_val in zip(rec["metric_ids"], rec["metric_values"]):
                rows.append(
                    {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "method_id": mid,
                        "metric_id": str(m_id),
                        "value": _parse_float_or_nan(m_val),
                        "seed": str(seed) if seed is not None else None,
                    }
                )
    return rows


def _lookup_alias(raw_map: dict[str, Any], key: str) -> Any:
    if key in raw_map:
        return raw_map[key]
    low = key.strip().lower()
    for k, v in raw_map.items():
        if str(k).strip().lower() == low:
            return v
    return key


def _aggregate_op_rows(
    rows: list[dict[str, Any]],
    *,
    dataset_aliases: dict[str, str],
    method_aliases: dict[str, str | list[str]],
    metric_aliases: dict[str, str],
) -> dict[tuple[str, str, str], dict[str, Any]]:
    buckets: dict[tuple[str, str, str], list[float]] = {}
    for row in rows:
        ds = str(_lookup_alias(dataset_aliases, row["dataset_id"]))
        met = str(_lookup_alias(metric_aliases, row["metric_id"]))
        raw_alias = _lookup_alias(method_aliases, row["method_id"])
        if isinstance(raw_alias, (list, tuple, set)):
            target_mids = [str(x) for x in raw_alias if str(x).strip()] or [row["method_id"]]
        else:
            target_mids = [str(raw_alias)]
        for mid in target_mids:
            buckets.setdefault((ds, met, mid), []).append(float(row["value"]))

    aggregated: dict[tuple[str, str, str], dict[str, Any]] = {}
    for key, vals in buckets.items():
        finite_vals = [v for v in vals if math.isfinite(v)]
        if not finite_vals:
            aggregated[key] = {
                "mean": float("nan"),
                "sd": None,
                "n": len(vals),
                "all_nan": True,
            }
        else:
            arr = np.asarray(finite_vals, dtype=np.float64)
            mean_v = float(np.mean(arr))
            sd_v = float(np.std(arr, ddof=1)) if len(arr) >= 2 else None
            aggregated[key] = {
                "mean": mean_v,
                "sd": sd_v,
                "n": len(finite_vals),
                "all_nan": False,
            }
    return aggregated


def _pairwise_concordance(
    op_vals: list[float],
    paper_vals: list[float],
    maximize: bool,
) -> float | None:
    n = len(op_vals)
    if n < 2:
        return None
    concordant = 0
    comparable = 0
    sign = 1.0 if maximize else -1.0
    for i in range(n):
        for j in range(i + 1, n):
            p_diff = sign * (paper_vals[i] - paper_vals[j])
            if abs(p_diff) <= 1e-12:
                continue
            comparable += 1
            o_diff = sign * (op_vals[i] - op_vals[j])
            if o_diff * p_diff > 0:
                concordant += 1
    if comparable == 0:
        return 1.0
    return concordant / comparable


def _compute_tier_monotonicity(
    op_by_method: dict[str, float],
    method_tiers: dict[str, list[str]],
    maximize: bool,
) -> bool | None:
    tier_means: list[tuple[str, float]] = []
    for tier_name in ("top", "median", "bottom"):
        members = method_tiers.get(tier_name) or []
        vals = [op_by_method[m] for m in members if m in op_by_method and math.isfinite(op_by_method[m])]
        if vals:
            tier_means.append((tier_name, float(np.mean(vals))))
    if len(tier_means) < 2:
        return None
    for idx in range(len(tier_means) - 1):
        a = tier_means[idx][1]
        b = tier_means[idx + 1][1]
        if maximize and not (a > b):
            return False
        if (not maximize) and not (a < b):
            return False
    return True


def evaluate_publication_parity(
    *,
    op_scores_source: str | Path,
    reported_results_path: str | Path,
    dataset_aliases: dict[str, str] | None = None,
    method_aliases: dict[str, str | list[str]] | None = None,
    metric_aliases: dict[str, str] | None = None,
    parity_subset_methods: list[str] | None = None,
    scoped_datasets: list[str] | None = None,
    scoped_metrics: list[str] | None = None,
    scoped_methods: list[str] | None = None,
    abs_tol_floor: float = 0.05,
    tier: str = "full",
) -> dict[str, Any]:
    """Evaluate OP execution scores against isolated paper reported_results.json."""
    ds_alias = dict(dataset_aliases or {})
    meth_alias = dict(method_aliases or {})
    met_alias = dict(metric_aliases or {})

    scoped_ds_set = set(scoped_datasets) if scoped_datasets else None
    scoped_met_set = set(scoped_metrics) if scoped_metrics else None
    scoped_meth_set = set(scoped_methods) if scoped_methods else None

    reported = json.loads(Path(reported_results_path).read_text(encoding="utf-8"))
    op_rows = load_op_score_rows(op_scores_source)
    op_agg = _aggregate_op_rows(
        op_rows,
        dataset_aliases=ds_alias,
        method_aliases=meth_alias,
        metric_aliases=met_alias,
    )

    observed_datasets = {k[0] for k in op_agg}
    observed_metrics = {k[1] for k in op_agg}
    observed_methods = {k[2] for k in op_agg}

    method_tiers = reported.get("method_tiers") or {"top": [], "median": [], "bottom": []}
    rankings = reported.get("rankings") or []

    expected_datasets: set[str] = set()
    expected_metrics: set[str] = set()
    expected_all_methods: set[str] = set()

    per_metric_groups: list[dict[str, Any]] = []
    all_tau: list[float] = []
    all_spearman: list[float] = []
    all_concordance: list[float] = []
    all_top1: list[float] = []
    all_tier_mono: list[float] = []
    all_val_pass: list[float] = []
    all_ratio_err: list[float] = []
    group_value_scores: list[float] = []
    missing_entries: list[dict[str, str]] = []

    for group in rankings:
        ds_id = str(group["dataset_id"])
        met_id = str(group["metric_id"])
        if scoped_ds_set is not None and ds_id not in scoped_ds_set:
            continue
        if scoped_met_set is not None and met_id not in scoped_met_set:
            continue
        split_name = str(group.get("split") or "default")
        maximize = bool(group.get("maximize", True))
        raw_entries = group.get("entries") or []
        entries = (
            [e for e in raw_entries if str(e.get("method_id")) in scoped_meth_set]
            if scoped_meth_set is not None
            else raw_entries
        )
        if not entries:
            continue

        expected_datasets.add(ds_id)
        expected_metrics.add(met_id)

        method_comparisons: list[dict[str, Any]] = []
        finite_methods: list[str] = []
        finite_op: list[float] = []
        finite_paper: list[float] = []
        op_finite_map: dict[str, float] = {}

        for entry in entries:
            mid = str(entry["method_id"])
            expected_all_methods.add(mid)
            paper_val = _parse_float_or_nan(entry.get("value"))
            paper_sd = entry.get("sd")
            paper_sd_f = float(paper_sd) if paper_sd is not None else None
            op_stat = op_agg.get((ds_id, met_id, mid))

            if op_stat is None:
                missing_entries.append(
                    {"dataset_id": ds_id, "metric_id": met_id, "method_id": mid}
                )
                continue

            op_mean = float(op_stat["mean"])
            op_sd = op_stat["sd"]
            op_n = int(op_stat["n"])

            paper_is_nan = not math.isfinite(paper_val)
            op_is_nan = not math.isfinite(op_mean)

            if paper_is_nan and op_is_nan:
                method_comparisons.append(
                    {
                        "method_id": mid,
                        "tier": entry.get("tier"),
                        "paper_value": None,
                        "paper_sd": paper_sd_f,
                        "op_mean": None,
                        "op_sd": op_sd,
                        "op_n": op_n,
                        "delta": None,
                        "abs_diff": None,
                        "rel_diff": None,
                        "tolerance": abs_tol_floor,
                        "within_tolerance": True,
                        "na_parity": True,
                        "z_score": None,
                    }
                )
                all_val_pass.append(1.0)
                continue

            if paper_is_nan != op_is_nan:
                method_comparisons.append(
                    {
                        "method_id": mid,
                        "tier": entry.get("tier"),
                        "paper_value": None if paper_is_nan else paper_val,
                        "paper_sd": paper_sd_f,
                        "op_mean": None if op_is_nan else op_mean,
                        "op_sd": op_sd,
                        "op_n": op_n,
                        "delta": None,
                        "abs_diff": None,
                        "rel_diff": None,
                        "tolerance": abs_tol_floor,
                        "within_tolerance": False,
                        "na_parity": False,
                        "z_score": None,
                    }
                )
                all_val_pass.append(0.0)
                continue

            delta = op_mean - paper_val
            abs_diff = abs(delta)
            rel_diff = (abs_diff / abs(paper_val)) if abs(paper_val) > 1e-12 else None
            max_sd = max(op_sd or 0.0, paper_sd_f or 0.0)
            tol = max(abs_tol_floor, 2.0 * max_sd)
            within_tol = abs_diff <= tol

            se_op = (op_sd / math.sqrt(op_n)) if (op_sd is not None and op_n >= 1) else 0.0
            paper_n_raw = entry.get("n_seeds", entry.get("n"))
            paper_n = int(paper_n_raw) if (paper_n_raw is not None and int(paper_n_raw) >= 1) else None
            se_paper = (
                (paper_sd_f / math.sqrt(paper_n))
                if (paper_sd_f is not None and paper_n is not None)
                else (paper_sd_f if paper_sd_f is not None else 0.0)
            )
            comb_se = math.sqrt(se_op ** 2 + se_paper ** 2)
            z_score = (abs_diff / comb_se) if comb_se > 1e-12 else None

            method_comparisons.append(
                {
                    "method_id": mid,
                    "tier": entry.get("tier"),
                    "paper_value": round(paper_val, 6),
                    "paper_sd": round(paper_sd_f, 6) if paper_sd_f is not None else None,
                    "op_mean": round(op_mean, 6),
                    "op_sd": round(op_sd, 6) if op_sd is not None else None,
                    "op_n": op_n,
                    "delta": round(delta, 6),
                    "abs_diff": round(abs_diff, 6),
                    "rel_diff": round(rel_diff, 6) if rel_diff is not None else None,
                    "tolerance": round(tol, 6),
                    "within_tolerance": within_tol,
                    "na_parity": None,
                    "z_score": round(z_score, 4) if z_score is not None else None,
                }
            )
            all_val_pass.append(1.0 if within_tol else 0.0)
            finite_methods.append(mid)
            finite_op.append(op_mean)
            finite_paper.append(paper_val)
            op_finite_map[mid] = op_mean

        # Rank metrics
        tau_val: float | None = None
        rho_val: float | None = None
        if len(finite_op) >= 2:
            if np.std(finite_op) > 1e-12 and np.std(finite_paper) > 1e-12:
                kt = kendalltau(finite_op, finite_paper)
                if math.isfinite(float(kt.statistic)):
                    tau_val = round(float(kt.statistic), 6)
                sr = spearmanr(finite_op, finite_paper)
                if math.isfinite(float(sr.statistic)):
                    rho_val = round(float(sr.statistic), 6)

        concordance = _pairwise_concordance(finite_op, finite_paper, maximize)

        top1_match: bool | None = None
        if finite_methods:
            best_paper_val = max(finite_paper) if maximize else min(finite_paper)
            best_op_val = max(finite_op) if maximize else min(finite_op)
            paper_top = {
                m for m, v in zip(finite_methods, finite_paper) if abs(v - best_paper_val) <= 1e-12
            }
            op_top = {
                m for m, v in zip(finite_methods, finite_op) if abs(v - best_op_val) <= 1e-12
            }
            top1_match = bool(paper_top & op_top)

        tier_mono = _compute_tier_monotonicity(op_finite_map, method_tiers, maximize)

        # Scale-invariant dimensionless ratio & uniform scale-shift diagnostics
        # Dimensionless ratio parity applies ONLY to unbounded error metrics (maximize: False)
        # with consistent positive sign orientation (never masking negated/inverted metrics!).
        ratio_comparisons: list[dict[str, Any]] = []
        group_ratio_errs: list[float] = []
        scale_factors: list[float] = []
        affine_r2: float | None = None

        if len(finite_methods) >= 2:
            for ov, pv in zip(finite_op, finite_paper):
                if abs(pv) > 1e-12:
                    scale_factors.append(ov / pv)

            if not maximize:
                # Choose reference method with largest finite |paper_value|
                ref_idx = max(range(len(finite_paper)), key=lambda i: abs(finite_paper[i]))
                ref_mid = finite_methods[ref_idx]
                ref_paper = finite_paper[ref_idx]
                ref_op = finite_op[ref_idx]

                same_sign_ref = (ref_paper * ref_op) > 0
                if abs(ref_paper) > 1e-12 and abs(ref_op) > 1e-12 and same_sign_ref:
                    for idx, mid in enumerate(finite_methods):
                        if idx == ref_idx:
                            continue
                        r_paper = finite_paper[idx] / ref_paper
                        r_op = finite_op[idx] / ref_op
                        r_err = abs(r_op - r_paper)
                        ratio_comparisons.append(
                            {
                                "method_id": mid,
                                "reference_method_id": ref_mid,
                                "paper_ratio": round(r_paper, 6),
                                "op_ratio": round(r_op, 6),
                                "ratio_abs_diff": round(r_err, 6),
                            }
                        )
                        group_ratio_errs.append(r_err)
                        all_ratio_err.append(r_err)

            if np.std(finite_op) > 1e-12 and np.std(finite_paper) > 1e-12:
                corr = float(np.corrcoef(finite_op, finite_paper)[0, 1])
                if math.isfinite(corr):
                    affine_r2 = round(corr ** 2, 6)

        scale_mean = float(np.mean(scale_factors)) if scale_factors else None
        scale_cv = (
            float(np.std(scale_factors, ddof=0) / abs(scale_mean))
            if scale_factors and scale_mean is not None and abs(scale_mean) > 1e-12
            else None
        )

        if tau_val is not None:
            all_tau.append(tau_val)
        if rho_val is not None:
            all_spearman.append(rho_val)
        if concordance is not None:
            all_concordance.append(concordance)
        if top1_match is not None:
            all_top1.append(1.0 if top1_match else 0.0)
        if tier_mono is not None:
            all_tier_mono.append(1.0 if tier_mono else 0.0)

        group_pass_rate = (
            sum(1 for c in method_comparisons if c["within_tolerance"]) / len(method_comparisons)
            if method_comparisons
            else 0.0
        )
        if method_comparisons:
            if (
                (not maximize)
                and group_ratio_errs
                and scale_mean is not None
                and scale_mean > 0
                and all(sf > 0 for sf in scale_factors)
            ):
                grp_ratio_score = max(0.0, 1.0 - min(1.0, float(np.mean(group_ratio_errs)) / 0.25))
                group_value_scores.append(max(group_pass_rate, grp_ratio_score))
            else:
                group_value_scores.append(group_pass_rate)

        per_metric_groups.append(
            {
                "dataset_id": ds_id,
                "metric_id": met_id,
                "split": split_name,
                "maximize": maximize,
                "n_reported_methods": len(entries),
                "n_matched_methods": len(method_comparisons),
                "n_finite_matched": len(finite_methods),
                "kendall_tau": tau_val,
                "spearman_rho": rho_val,
                "pairwise_concordance": round(concordance, 6) if concordance is not None else None,
                "top1_match": top1_match,
                "tier_monotonicity": tier_mono,
                "value_tolerance_pass_rate": round(group_pass_rate, 4),
                "affine_r2": affine_r2,
                "scale_factor_mean": round(scale_mean, 6) if scale_mean is not None else None,
                "scale_factor_cv": round(scale_cv, 6) if scale_cv is not None else None,
                "ratio_comparisons": ratio_comparisons,
                "methods": method_comparisons,
            }
        )

    # Coverage metrics
    ds_cov = (
        len(expected_datasets & observed_datasets) / len(expected_datasets)
        if expected_datasets
        else 0.0
    )
    met_cov = (
        len(expected_metrics & observed_metrics) / len(expected_metrics)
        if expected_metrics
        else 0.0
    )
    full_meth_cov = (
        len(expected_all_methods & observed_methods) / len(expected_all_methods)
        if expected_all_methods
        else 0.0
    )
    if parity_subset_methods:
        parity_set = set(parity_subset_methods)
    elif scoped_meth_set is not None:
        parity_set = scoped_meth_set & expected_all_methods if expected_all_methods else scoped_meth_set
    else:
        parity_set = set(
            (method_tiers.get("top") or [])
            + (method_tiers.get("median") or [])
            + (method_tiers.get("bottom") or [])
        ) or expected_all_methods
    parity_meth_cov = (
        len(parity_set & observed_methods) / len(parity_set) if parity_set else 0.0
    )

    mean_tau = float(np.mean(all_tau)) if all_tau else None
    mean_spearman = float(np.mean(all_spearman)) if all_spearman else None
    mean_concordance = float(np.mean(all_concordance)) if all_concordance else None
    top1_rate = float(np.mean(all_top1)) if all_top1 else None
    tier_mono_rate = float(np.mean(all_tier_mono)) if all_tier_mono else None
    val_pass_rate = float(np.mean(all_val_pass)) if all_val_pass else 0.0
    mean_ratio_err = float(np.mean(all_ratio_err)) if all_ratio_err else None

    # Combine unweighted sub-components into a normalized parity score in [0, 1].
    # Full tier uses authoritative (rank + value + coverage) / 3; smoke tier excludes small-N
    # subsampled ranking noise from the scalar score while reporting rank correlations transparently.
    rank_component = (
        mean_concordance
        if mean_concordance is not None
        else ((mean_tau + 1.0) / 2.0 if mean_tau is not None else 0.0)
    )
    value_component = (
        float(np.mean(group_value_scores)) if group_value_scores else val_pass_rate
    )
    coverage_component = (ds_cov + met_cov + parity_meth_cov) / 3.0
    parity_tier = str(tier or "full").strip().lower()
    rank_included = parity_tier != "smoke"
    if rank_included:
        parity_score = (rank_component + value_component + coverage_component) / 3.0
    else:
        parity_score = (value_component + coverage_component) / 2.0

    return {
        "status": "completed",
        "reported_results_path": str(Path(reported_results_path).resolve()),
        "summary": {
            "parity_tier": parity_tier,
            "rank_included_in_score": rank_included,
            "mean_kendall_tau": round(mean_tau, 4) if mean_tau is not None else None,
            "mean_spearman_rho": round(mean_spearman, 4) if mean_spearman is not None else None,
            "mean_pairwise_concordance": (
                round(mean_concordance, 4) if mean_concordance is not None else None
            ),
            "top1_match_rate": round(top1_rate, 4) if top1_rate is not None else None,
            "tier_monotonicity_rate": (
                round(tier_mono_rate, 4) if tier_mono_rate is not None else None
            ),
            "value_tolerance_pass_rate": round(val_pass_rate, 4),
            "mean_ratio_abs_error": (
                round(mean_ratio_err, 4) if mean_ratio_err is not None else None
            ),
            "dataset_coverage": round(ds_cov, 4),
            "metric_coverage": round(met_cov, 4),
            "parity_method_coverage": round(parity_meth_cov, 4),
            "full_method_coverage": round(full_meth_cov, 4),
            "parity_score": round(max(0.0, min(1.0, parity_score)), 4),
        },
        "groups": per_metric_groups,
        "missing_entries": missing_entries,
    }
