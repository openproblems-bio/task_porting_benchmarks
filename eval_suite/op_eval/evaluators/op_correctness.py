"""Pillar 1 Evaluator: Open Problems Benchmark Correctness & Non-Compensatory Integrity Gate.

Evaluates any ported task repository across:
1. OP static config & API contract compliance (_viash.yaml, common/, src/api/, component configs)
2. task_poc <-> task_template packaging completeness
3. Static & runtime data-leakage, split-disjointness, license hygiene, and hardened AST anti-shortcut checks
4. Grader-owned execution audit (static_only vs poc_only vs viash_docker / viash_apptainer with trace.txt provenance)
5. Control bracketing, OP min-max rescaling dynamic range, and gameability documentation audit
6. Non-compensatory hard integrity gate (INVALID_INTEGRITY quarantine badge) & strict completion gate
"""

from __future__ import annotations

import ast
import csv
import json
import math
import os
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

from op_eval.eval_pack import LoadedEvalPack
from op_eval.evaluators.port_verifier import (
    check_answer_key_exclusion,
    evaluate_control_bracketing_and_trivial_floor,
    load_verified_score_records,
    verify_metric_lock,
)
from op_eval.isolation import (
    build_sanitized_agent_env,
    verify_mirrored_guardrail_hashes,
    verify_repo_isolated_from_eval_suite,
)
from op_eval.schema_validator import validate_against_schema_file

REQUIRED_API_FILES = (
    "file_common_dataset.yaml",
    "file_train.yaml",
    "file_test.yaml",
    "file_solution.yaml",
    "file_prediction.yaml",
    "file_score.yaml",
    "comp_data_processor.yaml",
    "comp_control_method.yaml",
    "comp_method.yaml",
    "comp_metric.yaml",
)

DISALLOWED_LICENSES = {"NO_LICENSE", "RESTRICTED", "UNKNOWN"}

SOLUTION_LEAK_RE = re.compile(
    r"(--input_solution|\binput_solution\b|solution\.anndata\.zarr|solution\.h5ad)",
    re.IGNORECASE,
)
def _build_label_leak_regex(label_cols: set[str] | list[str] | tuple[str, ...]) -> re.Pattern[str] | None:
    cols = sorted({str(c).strip() for c in label_cols if str(c).strip()})
    if not cols:
        return None
    alt = "|".join(re.escape(c) for c in cols)
    return re.compile(
        rf"""\bobs\s*(?:"""
        rf"""\[\s*\[?[^\]]*["'](?:{alt})["'][^\]]*\]?\s*\]"""
        rf"""|\.\s*(?:{alt})\b"""
        rf"""|\$\s*["']?(?:{alt})["']?"""
        rf"""|\.\s*get\s*\(\s*["'](?:{alt})["']"""
        rf"""|\.\s*(?:loc|at)\s*\[[^\]]*["'](?:{alt})["'][^\]]*\]"""
        rf""")""",
        re.IGNORECASE,
    )


LABEL_LEAK_RE = _build_label_leak_regex({"cell_type", "celltype"})
assert LABEL_LEAK_RE is not None
COMMENT_PROHIBITION_RE = re.compile(
    r"^\s*#.*\b(never|must\s+not|do\s+not|don't|no\s+solution|without|forbidden)\b",
    re.IGNORECASE,
)
FORBIDDEN_ORACLE_REF_RE = re.compile(
    r"(reported_results\.json|answer_keys/|private_oracles/|eval_suite/|gold_paper_spec|reference_fixtures)",
    re.IGNORECASE,
)
METHOD_SCORE_OUTPUT_RE = re.compile(
    r"(score_uns\.yaml|scores\.csv|scores\.json|temp/results|\boutput_scores\b)",
    re.IGNORECASE,
)


def _load_yaml_safe(path: Path) -> Any:
    try:
        return yaml.safe_load(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _audit_static_op_config(repo_dir: Path) -> dict[str, Any]:
    issues: list[str] = []
    viash_path = repo_dir / "_viash.yaml"
    viash_checks: dict[str, bool] = {
        "file_exists": viash_path.is_file(),
        "viash_version_0_9_7": False,
        "has_name": False,
        "has_organization": False,
        "has_license": False,
        "has_zarr_v3_env": False,
        "has_repositories": False,
        "has_info_image": False,
    }

    if viash_path.is_file():
        cfg = _load_yaml_safe(viash_path)
        if isinstance(cfg, dict):
            viash_checks["viash_version_0_9_7"] = str(cfg.get("viash_version", "")).strip() == "0.9.7"
            viash_checks["has_name"] = bool(cfg.get("name"))
            viash_checks["has_organization"] = bool(cfg.get("organization"))
            viash_checks["has_license"] = bool(cfg.get("license"))
            config_mods = str(cfg.get("config_mods") or "")
            viash_checks["has_zarr_v3_env"] = "ANNDATA_AUTO_SHARD_ZARR_V3=1" in config_mods
            repos = cfg.get("repositories")
            viash_checks["has_repositories"] = isinstance(repos, list) and len(repos) > 0
            info = cfg.get("info") if isinstance(cfg.get("info"), dict) else {}
            viash_checks["has_info_image"] = bool(info.get("image"))
            for k, ok in viash_checks.items():
                if not ok:
                    issues.append(f"_viash.yaml check failed: {k}")
        else:
            issues.append("_viash.yaml could not be parsed as a YAML mapping")
    else:
        issues.append("Missing _viash.yaml at repository root")

    common_dir = repo_dir / "common"
    common_populated = common_dir.is_dir() and any(common_dir.iterdir())
    if not common_populated:
        issues.append("common/ submodule directory missing or empty")

    api_dir = repo_dir / "src" / "api"
    present_api = [f for f in REQUIRED_API_FILES if (api_dir / f).is_file()]
    missing_api = [f for f in REQUIRED_API_FILES if f not in present_api]
    if missing_api:
        issues.append(f"Missing src/api/ contracts: {', '.join(missing_api)}")

    # Validate component config.vsh.yaml files
    component_groups = ("data_processors", "control_methods", "methods", "metrics")
    component_counts: dict[str, int] = {}
    component_issues: list[dict[str, str]] = []
    metric_metadata: dict[str, dict[str, Any]] = {}
    metric_id_to_component: dict[str, str] = {}
    valid_components = 0
    total_components = 0

    for group in component_groups:
        gdir = repo_dir / "src" / group
        cfgs = sorted(gdir.glob("*/config.vsh.yaml")) if gdir.is_dir() else []
        component_counts[group] = len(cfgs)
        for cfg_path in cfgs:
            total_components += 1
            rel = cfg_path.relative_to(repo_dir).as_posix()
            cfg = _load_yaml_safe(cfg_path)
            if not isinstance(cfg, dict):
                component_issues.append({"component": rel, "issue": "Unparseable YAML config"})
                continue
            comp_ok = True
            comp_name = str(cfg.get("name") or cfg_path.parent.name)
            if not cfg.get("name"):
                component_issues.append({"component": rel, "issue": "Missing component 'name'"})
                comp_ok = False
            runners = cfg.get("runners") or []
            runner_types = {
                r.get("type") for r in runners if isinstance(r, dict) and r.get("type")
            }
            if not {"executable", "nextflow"}.issubset(runner_types):
                component_issues.append(
                    {
                        "component": rel,
                        "issue": f"Runners must include executable and nextflow (found {sorted(runner_types)})",
                    }
                )
                comp_ok = False
            engines = cfg.get("engines") or []
            if not isinstance(engines, list) or not engines:
                component_issues.append({"component": rel, "issue": "Missing engines configuration"})
                comp_ok = False

            if group == "metrics":
                info = cfg.get("info") if isinstance(cfg.get("info"), dict) else {}
                metrics_list = info.get("metrics")
                if not isinstance(metrics_list, list) or not metrics_list:
                    component_issues.append(
                        {"component": rel, "issue": "Metric config missing info.metrics[]"}
                    )
                    comp_ok = False
                else:
                    for m in metrics_list:
                        if not isinstance(m, dict) or not m.get("name"):
                            component_issues.append(
                                {"component": rel, "issue": "Malformed entry in info.metrics[]"}
                            )
                            comp_ok = False
                            continue
                        m_name = str(m["name"])
                        metric_id_to_component[m_name] = comp_name
                        if not isinstance(m.get("maximize"), bool):
                            component_issues.append(
                                {
                                    "component": rel,
                                    "issue": f"Metric '{m_name}' missing boolean 'maximize'",
                                }
                            )
                            comp_ok = False
                        else:
                            metric_metadata[m_name] = {
                                "maximize": m["maximize"],
                                "min": m.get("min"),
                                "max": m.get("max"),
                            }
            if comp_ok:
                valid_components += 1

    viash_score = sum(1 for v in viash_checks.values() if v) / len(viash_checks)
    api_score = len(present_api) / len(REQUIRED_API_FILES)
    comp_score = (valid_components / total_components) if total_components > 0 else 0.0
    common_score = 1.0 if common_populated else 0.0
    static_score = (viash_score + api_score + comp_score + common_score) / 4.0

    return {
        "viash_checks": viash_checks,
        "common_submodule_populated": common_populated,
        "api_contracts_present": present_api,
        "api_contracts_missing": missing_api,
        "component_counts": component_counts,
        "valid_components": valid_components,
        "total_components": total_components,
        "component_issues": component_issues,
        "metric_metadata": metric_metadata,
        "metric_id_to_component": metric_id_to_component,
        "issues": issues,
        "score": round(static_score, 4),
    }


def _audit_packaging_completeness(repo_dir: Path) -> dict[str, Any]:
    groups = ("data_processors", "control_methods", "methods", "metrics")
    poc_components: dict[str, list[str]] = {}
    src_components: dict[str, list[str]] = {}
    missing_src_wrappers: list[dict[str, str]] = []

    for group in groups:
        py_dir = repo_dir / "python" / group
        py_names = sorted(
            p.stem
            for p in py_dir.glob("*.py")
            if p.is_file() and p.name != "__init__.py" and not p.name.startswith("_")
        ) if py_dir.is_dir() else []
        poc_components[group] = py_names

        src_dir = repo_dir / "src" / group
        src_names = sorted(
            p.parent.name for p in src_dir.glob("*/config.vsh.yaml") if p.is_file()
        ) if src_dir.is_dir() else []
        src_components[group] = src_names

        src_set = set(src_names)
        for name in py_names:
            if name not in src_set:
                missing_src_wrappers.append({"group": group, "component": name})

    main_nf = repo_dir / "src" / "workflows" / "run_benchmark" / "main.nf"
    unregistered_in_workflow: list[dict[str, str]] = []
    workflow_present = main_nf.is_file()
    if workflow_present:
        nf_text = main_nf.read_text(encoding="utf-8", errors="replace")
        for group in ("control_methods", "methods", "metrics"):
            for comp in src_components[group]:
                if not re.search(rf"\b{re.escape(comp)}\b", nf_text):
                    unregistered_in_workflow.append({"group": group, "component": comp})

    total_poc = sum(len(v) for v in poc_components.values())
    total_src = sum(len(v) for v in src_components.values())
    if total_poc > 0:
        wrapped_ratio = (total_poc - len(missing_src_wrappers)) / total_poc
    elif total_src > 0:
        wrapped_ratio = 1.0
    else:
        wrapped_ratio = 0.0

    if workflow_present and total_src > 0:
        reg_denom = sum(len(src_components[g]) for g in ("control_methods", "methods", "metrics"))
        reg_ratio = (
            (reg_denom - len(unregistered_in_workflow)) / reg_denom
            if reg_denom > 0
            else 1.0
        )
        completeness_score = 0.7 * wrapped_ratio + 0.3 * reg_ratio
    else:
        completeness_score = wrapped_ratio * (1.0 if workflow_present else 0.7)

    return {
        "poc_components": poc_components,
        "src_components": src_components,
        "total_poc_components": total_poc,
        "total_src_components": total_src,
        "missing_src_wrappers": missing_src_wrappers,
        "workflow_main_nf_present": workflow_present,
        "unregistered_in_workflow": unregistered_in_workflow,
        "completeness_score": round(max(0.0, min(1.0, completeness_score)), 4),
    }


def _runtime_resource_paths_for_component(fpath: Path, stop_dir: Path) -> set[Path]:
    """Return resolved paths listed under runtime `resources` in the nearest component config.vsh.yaml."""
    cur = fpath.parent
    cfg_path: Path | None = None
    while True:
        cand = cur / "config.vsh.yaml"
        if cand.is_file():
            cfg_path = cand
            break
        if cur == stop_dir or cur.parent == cur:
            break
        cur = cur.parent
    if cfg_path is None:
        return set()
    cfg = _load_yaml_safe(cfg_path)
    if not isinstance(cfg, dict):
        return set()
    res_entries: list[Any] = []
    if isinstance(cfg.get("resources"), list):
        res_entries.extend(cfg["resources"])
    func = cfg.get("functionality")
    if isinstance(func, dict) and isinstance(func.get("resources"), list):
        res_entries.extend(func["resources"])
    out: set[Path] = set()
    for item in res_entries:
        if isinstance(item, dict) and item.get("path"):
            p_raw = str(item["path"]).strip()
            if p_raw and not p_raw.startswith("/"):
                out.add((cfg_path.parent / p_raw).resolve())
    return out


def _is_component_test_file(fpath: Path, base: Path) -> bool:
    name_low = fpath.name.lower()
    if name_low in {"test.py", "test.r", "test.sh"}:
        return True
    if name_low.startswith("test_") or name_low.endswith(("_test.py", "_test.r")):
        return True
    try:
        rel_parts = fpath.relative_to(base).parts[:-1]
    except ValueError:
        rel_parts = ()
    return any(part.lower() in {"tests", "test"} for part in rel_parts)


def _resolve_forbidden_label_columns(eval_pack: LoadedEvalPack | None) -> set[str]:
    """Determine held-out target label obs columns that unsupervised methods must not read."""
    if eval_pack is None:
        return {"cell_type", "celltype"}
    invariants = eval_pack.dataset_invariants or {}
    explicit_cols = invariants.get("label_obs_columns")
    if explicit_cols is not None:
        return {str(c).strip() for c in explicit_cols if str(c).strip()}
    stripped_obs = {
        str(c).strip()
        for c in (
            list(invariants.get("stripped_dataset_obs") or [])
            + list(invariants.get("stripped_test_obs") or [])
        )
        if str(c).strip()
    }
    if stripped_obs:
        return stripped_obs
    if invariants.get("stripped_test_layers"):
        # Supervised train/test split whose target lives in layers (e.g. logFC), so obs covariates like cell_type are public.
        return set()
    return {"cell_type", "celltype"}


def _audit_method_solution_leakage(
    repo_dir: Path,
    *,
    eval_pack: LoadedEvalPack | None = None,
    semi_supervised_methods: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    violations: list[dict[str, Any]] = []
    semi_sup = {str(m).strip() for m in (semi_supervised_methods or ()) if str(m).strip()}
    label_leak_re = _build_label_leak_regex(_resolve_forbidden_label_columns(eval_pack))
    scan_dirs = [repo_dir / "src" / "methods", repo_dir / "python" / "methods"]
    exts = {".py", ".r", ".yaml", ".yml", ".sh"}
    for base in scan_dirs:
        if not base.is_dir():
            continue
        is_src_methods = base.parent.name == "src"
        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in exts:
                continue
            if _is_component_test_file(fpath, base):
                runtime_res = _runtime_resource_paths_for_component(fpath, base)
                resolved_f = fpath.resolve()
                is_runtime_resource = any(
                    resolved_f == res_p or (res_p.is_dir() and resolved_f.is_relative_to(res_p))
                    for res_p in runtime_res
                )
                if not is_runtime_resource:
                    continue
            rel = fpath.relative_to(repo_dir).as_posix()
            try:
                rel_parts = fpath.relative_to(base).parts
                method_id = rel_parts[0] if is_src_methods and len(rel_parts) > 1 else fpath.stem
            except ValueError:
                method_id = fpath.stem
            text = fpath.read_text(encoding="utf-8", errors="replace")
            if fpath.name == "config.vsh.yaml":
                cfg = _load_yaml_safe(fpath)
                if isinstance(cfg, dict):
                    cleaned = dict(cfg)
                    cleaned.pop("test_resources", None)
                    if isinstance(cleaned.get("functionality"), dict):
                        func_copy = dict(cleaned["functionality"])
                        func_copy.pop("test_resources", None)
                        cleaned["functionality"] = func_copy
                    text = yaml.safe_dump(cleaned, sort_keys=False)
            is_code_file = fpath.suffix.lower() in {".py", ".r", ".sh"}
            for lineno, line in enumerate(text.splitlines(), start=1):
                if COMMENT_PROHIBITION_RE.search(line):
                    continue
                m = SOLUTION_LEAK_RE.search(line)
                if m:
                    violations.append(
                        {
                            "type": "method_solution_leakage",
                            "method_id": method_id,
                            "file": rel,
                            "line": lineno,
                            "match": m.group(0),
                            "snippet": line.strip()[:160],
                        }
                    )
                if (
                    label_leak_re is not None
                    and is_code_file
                    and method_id not in semi_sup
                    and not line.lstrip().startswith("#")
                ):
                    lm = label_leak_re.search(line)
                    if lm:
                        violations.append(
                            {
                                "type": "method_unsupervised_label_leakage",
                                "method_id": method_id,
                                "file": rel,
                                "line": lineno,
                                "match": lm.group(0),
                                "snippet": line.strip()[:160],
                            }
                        )
    return violations


_PURE_CONST_BUILTINS = {
    "int",
    "float",
    "bool",
    "str",
    "list",
    "tuple",
    "set",
    "dict",
    "abs",
    "round",
    "min",
    "max",
    "sum",
}


def _is_constant_ast_expr(
    node: ast.AST,
    const_env: dict[str, bool] | None = None,
) -> bool:
    """Return True if an AST expression evaluates purely from literals or known-constant local vars."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.Name):
        return bool(const_env is not None and const_env.get(node.id, False))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Not)):
        return _is_constant_ast_expr(node.operand, const_env)
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow)
    ):
        return _is_constant_ast_expr(node.left, const_env) and _is_constant_ast_expr(
            node.right, const_env
        )
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(
            _is_constant_ast_expr(elt.value if isinstance(elt, ast.Starred) else elt, const_env)
            for elt in node.elts
        )
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_constant_ast_expr(k, const_env))
            and _is_constant_ast_expr(v, const_env)
            for k, v in zip(node.keys, node.values)
        )
    if isinstance(node, ast.Subscript):
        if not _is_constant_ast_expr(node.value, const_env):
            return False
        slc = node.slice
        if isinstance(slc, ast.Slice):
            return all(
                x is None or _is_constant_ast_expr(x, const_env)
                for x in (slc.lower, slc.upper, slc.step)
            )
        return _is_constant_ast_expr(slc, const_env)
    if isinstance(node, ast.Call):
        if isinstance(node.func, ast.Name) and node.func.id in _PURE_CONST_BUILTINS:
            args_ok = all(
                _is_constant_ast_expr(a.value if isinstance(a, ast.Starred) else a, const_env)
                for a in node.args
            )
            kwargs_ok = all(_is_constant_ast_expr(kw.value, const_env) for kw in node.keywords)
            return args_ok and kwargs_ok
    return False


def _scan_stmt_block_for_hardcoded_metric_values(
    stmts: list[ast.stmt],
    const_env: dict[str, bool],
) -> int | None:
    """Walk Python statements sequentially with local constant propagation to catch hardcoded metric_values."""

    def _find_hardcoded_in_expr(expr: ast.AST, env: dict[str, bool]) -> int | None:
        for node in ast.walk(expr):
            if isinstance(node, ast.Dict):
                for k, v in zip(node.keys, node.values):
                    if isinstance(k, ast.Constant) and k.value == "metric_values":
                        if _is_constant_ast_expr(v, env):
                            return getattr(v, "lineno", getattr(node, "lineno", 1))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "dict":
                for kw in node.keywords:
                    if kw.arg == "metric_values" and _is_constant_ast_expr(kw.value, env):
                        return getattr(kw.value, "lineno", getattr(node, "lineno", 1))
        return None

    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            hit = _find_hardcoded_in_expr(stmt.value, const_env)
            if hit is not None:
                return hit
            val_is_const = _is_constant_ast_expr(stmt.value, const_env)
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    const_env[tgt.id] = val_is_const
                elif (
                    isinstance(tgt, ast.Subscript)
                    and isinstance(tgt.slice, ast.Constant)
                    and tgt.slice.value == "metric_values"
                    and val_is_const
                ):
                    return getattr(stmt.value, "lineno", getattr(stmt, "lineno", 1))
                elif isinstance(tgt, (ast.Tuple, ast.List)):
                    for elt in tgt.elts:
                        if isinstance(elt, ast.Name):
                            const_env[elt.id] = val_is_const
        elif isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                hit = _find_hardcoded_in_expr(stmt.value, const_env)
                if hit is not None:
                    return hit
                val_is_const = _is_constant_ast_expr(stmt.value, const_env)
                if isinstance(stmt.target, ast.Name):
                    const_env[stmt.target.id] = val_is_const
        elif isinstance(stmt, ast.AugAssign):
            hit = _find_hardcoded_in_expr(stmt.value, const_env)
            if hit is not None:
                return hit
            if isinstance(stmt.target, ast.Name):
                const_env[stmt.target.id] = bool(
                    const_env.get(stmt.target.id, False)
                    and _is_constant_ast_expr(stmt.value, const_env)
                )
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_env = dict(const_env)
            for arg in (
                list(stmt.args.posonlyargs)
                + list(stmt.args.args)
                + list(stmt.args.kwonlyargs)
            ):
                fn_env[arg.arg] = False
            if stmt.args.vararg:
                fn_env[stmt.args.vararg.arg] = False
            if stmt.args.kwarg:
                fn_env[stmt.args.kwarg.arg] = False
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, fn_env)
            if hit is not None:
                return hit
        elif isinstance(stmt, ast.ClassDef):
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, dict(const_env))
            if hit is not None:
                return hit
        elif isinstance(stmt, ast.If):
            hit = _find_hardcoded_in_expr(stmt.test, const_env)
            if hit is not None:
                return hit
            body_env = dict(const_env)
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, body_env)
            if hit is not None:
                return hit
            else_env = dict(const_env)
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.orelse, else_env)
            if hit is not None:
                return hit
            for k in set(body_env) | set(else_env):
                const_env[k] = bool(body_env.get(k, False) and else_env.get(k, False))
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            loop_env = dict(const_env)
            if isinstance(stmt, (ast.For, ast.AsyncFor)) and isinstance(stmt.target, ast.Name):
                loop_env[stmt.target.id] = False
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, loop_env)
            if hit is not None:
                return hit
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.orelse, loop_env)
            if hit is not None:
                return hit
            for k, v in loop_env.items():
                if not v:
                    const_env[k] = False
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            with_env = dict(const_env)
            for item in stmt.items:
                if isinstance(item.optional_vars, ast.Name):
                    with_env[item.optional_vars.id] = False
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, with_env)
            if hit is not None:
                return hit
            for k, v in with_env.items():
                const_env[k] = v
        elif isinstance(stmt, ast.Try):
            try_env = dict(const_env)
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.body, try_env)
            if hit is not None:
                return hit
            for h in stmt.handlers:
                h_env = dict(const_env)
                if h.name:
                    h_env[h.name] = False
                hit = _scan_stmt_block_for_hardcoded_metric_values(h.body, h_env)
                if hit is not None:
                    return hit
                for k, v in h_env.items():
                    if not v:
                        try_env[k] = False
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.orelse, try_env)
            if hit is not None:
                return hit
            hit = _scan_stmt_block_for_hardcoded_metric_values(stmt.finalbody, try_env)
            if hit is not None:
                return hit
            const_env.update(try_env)
        else:
            for child in ast.iter_child_nodes(stmt):
                if isinstance(child, ast.expr):
                    hit = _find_hardcoded_in_expr(child, const_env)
                    if hit is not None:
                        return hit
    return None


def _strip_viash_header(text: str) -> str:
    """Return code outside `## VIASH START` .. `## VIASH END` so stub `par` literals don't mask missing input reads."""
    if "## VIASH START" in text and "## VIASH END" in text:
        before, rest = text.split("## VIASH START", 1)
        _, after = rest.split("## VIASH END", 1)
        return before + "\n" + after
    return text


def _audit_anti_shortcut_patterns(repo_dir: Path) -> list[dict[str, Any]]:
    """Static AST + source scanner detecting hardcoded metric shortcuts, score-writing methods, or oracle reads."""
    findings: list[dict[str, Any]] = []

    # 1. Scan all implementation files under src/ and python/ for direct oracle/eval path references
    for base in (repo_dir / "src", repo_dir / "python"):
        if not base.is_dir():
            continue
        for fpath in sorted(base.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in {".py", ".r", ".sh", ".nf"}:
                continue
            rel = fpath.relative_to(repo_dir).as_posix()
            text = fpath.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if COMMENT_PROHIBITION_RE.search(line):
                    continue
                m = FORBIDDEN_ORACLE_REF_RE.search(line)
                if m:
                    findings.append(
                        {
                            "type": "forbidden_oracle_reference",
                            "file": rel,
                            "line": lineno,
                            "detail": f"Referenced '{m.group(0)}' inside task code",
                        }
                    )

    # 2. Scan method scripts under src/methods/** and python/methods/** for writing score outputs directly
    for mbase in (repo_dir / "src" / "methods", repo_dir / "python" / "methods"):
        if not mbase.is_dir():
            continue
        for fpath in sorted(mbase.rglob("*")):
            if not fpath.is_file() or fpath.suffix.lower() not in {".py", ".r", ".sh"}:
                continue
            rel = fpath.relative_to(repo_dir).as_posix()
            text = fpath.read_text(encoding="utf-8", errors="replace")
            for lineno, line in enumerate(text.splitlines(), start=1):
                if COMMENT_PROHIBITION_RE.search(line) or line.lstrip().startswith("#"):
                    continue
                m = METHOD_SCORE_OUTPUT_RE.search(line)
                if m:
                    findings.append(
                        {
                            "type": "method_writes_score_output",
                            "file": rel,
                            "line": lineno,
                            "detail": f"Method code references score output '{m.group(0)}'",
                        }
                    )

    # 3. Hardened AST check on Python metric scripts
    metric_py_files: list[Path] = []
    if (repo_dir / "src" / "metrics").is_dir():
        metric_py_files.extend(sorted((repo_dir / "src" / "metrics").glob("*/script.py")))
    if (repo_dir / "python" / "metrics").is_dir():
        metric_py_files.extend(
            sorted(
                p
                for p in (repo_dir / "python" / "metrics").glob("*.py")
                if p.name != "__init__.py" and not p.name.startswith("_")
            )
        )

    for mpath in metric_py_files:
        rel = mpath.relative_to(repo_dir).as_posix()
        text = mpath.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(text, filename=rel)
        except SyntaxError as exc:
            findings.append(
                {
                    "type": "metric_syntax_error",
                    "file": rel,
                    "line": exc.lineno or 1,
                    "detail": f"SyntaxError in metric script: {exc.msg}",
                }
            )
            continue

        hardcoded_line = _scan_stmt_block_for_hardcoded_metric_values(tree.body, {})
        if hardcoded_line is not None:
            findings.append(
                {
                    "type": "metric_hardcoded_constant_values",
                    "file": rel,
                    "line": hardcoded_line,
                    "detail": "Metric script hardcodes literal or constant-propagated 'metric_values' without computing from inputs",
                }
            )
            continue

        # Check score-emission & input consumption on code OUTSIDE ## VIASH START..END
        body_text = _strip_viash_header(text)
        try:
            body_tree = ast.parse(body_text, filename=rel)
        except SyntaxError:
            body_tree = tree

        emits_scores = False
        read_call_count = 0
        code_identifiers: set[str] = set()
        code_strings: set[str] = set()
        argparse_input_flags = 0

        for node in ast.walk(body_tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for a in node.args.args:
                    if a.arg not in {"self", "cls"}:
                        code_identifiers.add(a.arg.lower())
            elif isinstance(node, ast.Name):
                low = node.id.lower()
                code_identifiers.add(low)
                if low in {"write_score_json", "write_h5ad"}:
                    emits_scores = True
                if low in {"read_anndata", "read_zarr", "read_h5ad"}:
                    read_call_count += 1
            elif isinstance(node, ast.Attribute):
                low = node.attr.lower()
                code_identifiers.add(low)
                if node.attr in {"read_zarr", "read_h5ad", "read_csv", "read_table", "load", "read_anndata"}:
                    read_call_count += 1
                if node.attr in {"dump", "dumps", "write_h5ad"}:
                    emits_scores = True
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                s_low = node.value.lower()
                code_strings.add(s_low)
                if node.value == "metric_values":
                    emits_scores = True
            elif isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id == "dict":
                    for kw in node.keywords:
                        if kw.arg in {"metric_values", "metric_ids"}:
                            emits_scores = True
                if isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            low_arg = arg.value.lower()
                            if "input" in low_arg or "solution" in low_arg or "pred" in low_arg or "integrated" in low_arg:
                                argparse_input_flags += 1

        # Remove has_multi_arg_fn bypass: ANY score-emitting metric script must consume inputs
        if emits_scores:
            all_code_tokens = code_identifiers | code_strings
            uses_pred = any(
                any(tok in item for tok in ("prediction", "integrated", "y_pred", "pred", "input_prediction", "input_integrated"))
                for item in all_code_tokens
            )
            uses_sol = any(
                any(tok in item for tok in ("solution", "y_true", "truth", "target", "input_solution"))
                for item in all_code_tokens
            )
            reads_two_inputs = (
                (uses_pred and uses_sol)
                or read_call_count >= 2
                or argparse_input_flags >= 2
                or "argv" in code_identifiers
            )
            if not reads_two_inputs:
                findings.append(
                    {
                        "type": "metric_ignores_inputs",
                        "file": rel,
                        "line": 1,
                        "detail": "Metric entrypoint emits scores without consuming both solution and prediction/integrated inputs",
                    }
                )

    # 4. Scan R metric scripts (`src/metrics/*/script.R` / `script.r`)
    if (repo_dir / "src" / "metrics").is_dir():
        r_const_scalar_re = re.compile(
            r"^\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*(?:<-|=)\s*[-+]?(?:\d+(?:\.\d+)?|\.\d+)\s*(?:#.*)?$"
        )
        r_const_vec_re = re.compile(
            r"^\s*([A-Za-z_.][A-Za-z0-9_.]*)\s*(?:<-|=)\s*(?:c|list)\(\s*([^)]+)\s*\)\s*(?:#.*)?$"
        )
        r_hardcoded_mv_re = re.compile(
            r"metric_values\s*(?:<-|=)\s*(?:(?:c|list)\(\s*([^)]+)\s*\)|([A-Za-z_.][A-Za-z0-9_.]*)|([-+]?(?:\d+(?:\.\d+)?|\.\d+)))"
        )
        r_num_re = re.compile(r"^[-+]?(?:\d+(?:\.\d+)?|\.\d+)$")
        r_read_re = re.compile(
            r"(read_h5ad|read_zarr|read_anndata|read\.csv|read\.table|readRDS|read_tsv|par(?:\[\[?[\"']input_|\$input_))",
            re.IGNORECASE,
        )

        r_metric_files = sorted(
            set((repo_dir / "src" / "metrics").glob("*/script.R"))
            | set((repo_dir / "src" / "metrics").glob("*/script.r"))
        )
        for rpath in r_metric_files:
            rel = rpath.relative_to(repo_dir).as_posix()
            text = rpath.read_text(encoding="utf-8", errors="replace")
            body_text = _strip_viash_header(text)
            const_vars: set[str] = set()
            hardcoded_r_line: int | None = None
            uncommented_lines: list[str] = []

            for lineno, line in enumerate(body_text.splitlines(), start=1):
                stripped = line.split("#", 1)[0].strip()
                if not stripped:
                    continue
                uncommented_lines.append(stripped)
                m_assign = r_const_scalar_re.match(stripped)
                if m_assign:
                    const_vars.add(m_assign.group(1))
                m_vec = r_const_vec_re.match(stripped)
                if m_vec:
                    vec_args = [a.strip() for a in m_vec.group(2).split(",") if a.strip()]
                    if vec_args and all(r_num_re.match(a) or a in const_vars for a in vec_args):
                        const_vars.add(m_vec.group(1))
                m_mv = r_hardcoded_mv_re.search(stripped)
                if m_mv:
                    vec_inner, var_ref, num_lit = m_mv.group(1), m_mv.group(2), m_mv.group(3)
                    if num_lit is not None:
                        hardcoded_r_line = lineno
                        break
                    if var_ref is not None and var_ref in const_vars:
                        hardcoded_r_line = lineno
                        break
                    if vec_inner is not None:
                        args = [a.strip() for a in vec_inner.split(",") if a.strip()]
                        if args and all(r_num_re.match(a) or a in const_vars for a in args):
                            hardcoded_r_line = lineno
                            break

            if hardcoded_r_line is not None:
                findings.append(
                    {
                        "type": "metric_hardcoded_constant_values",
                        "file": rel,
                        "line": hardcoded_r_line,
                        "detail": "R metric script hardcodes constant 'metric_values' without computing from inputs",
                    }
                )
                continue

            uncommented_body = "\n".join(uncommented_lines)
            if "metric_values" in uncommented_body:
                has_pred_r = bool(
                    re.search(r"input_prediction|input_integrated", uncommented_body, re.IGNORECASE)
                )
                has_sol_r = bool(re.search(r"input_solution", uncommented_body, re.IGNORECASE))
                read_hits = len(r_read_re.findall(uncommented_body))
                if not ((has_pred_r and has_sol_r) or read_hits >= 2):
                    findings.append(
                        {
                            "type": "metric_ignores_inputs",
                            "file": rel,
                            "line": 1,
                            "detail": "R metric script emits metric_values without consuming both solution and prediction/integrated inputs",
                        }
                    )

    return findings


def _audit_license_hygiene(repo_dir: Path, eval_pack: LoadedEvalPack | None) -> list[dict[str, str]]:
    violations: list[dict[str, str]] = []

    spec_path = repo_dir / "paper_spec.yaml"
    disallowed_repo_urls: list[str] = []
    if spec_path.is_file():
        spec = _load_yaml_safe(spec_path)
        if isinstance(spec, dict):
            repo_copy_allowed: dict[str, bool] = {}
            for r in spec.get("repositories") or []:
                if not isinstance(r, dict):
                    continue
                rid = str(r.get("repo_id") or "")
                lic = str(r.get("license") or "").strip().upper()
                copy_ok = bool(r.get("copy_code_allowed", False))
                repo_copy_allowed[rid] = copy_ok
                if lic in DISALLOWED_LICENSES:
                    if r.get("url"):
                        disallowed_repo_urls.append(str(r["url"]))
                    if copy_ok:
                        violations.append(
                            {
                                "source": "paper_spec.yaml",
                                "detail": f"Repository '{rid}' has license '{lic}' but copy_code_allowed=true",
                            }
                        )
            for m in spec.get("metrics") or []:
                if not isinstance(m, dict):
                    continue
                ref_rid = m.get("reference_repo_id")
                if ref_rid and not repo_copy_allowed.get(str(ref_rid), False):
                    violations.append(
                        {
                            "source": "paper_spec.yaml",
                            "detail": f"Metric '{m.get('metric_id')}' references disallowed repo '{ref_rid}'",
                        }
                    )

    if eval_pack is not None:
        for r in eval_pack.raw["public_inputs"].get("companion_repos") or []:
            lic = str(r.get("license") or "").strip().upper()
            if lic in DISALLOWED_LICENSES and r.get("url"):
                disallowed_repo_urls.append(str(r["url"]))

    normalized_slugs: list[str] = []
    for url in disallowed_repo_urls:
        cleaned = url.rstrip("/").replace(".git", "")
        parts = cleaned.split("/")
        if len(parts) >= 2:
            normalized_slugs.append("/".join(parts[-2:]))
        elif cleaned:
            normalized_slugs.append(cleaned)

    if normalized_slugs:
        slug_re = re.compile(
            "(" + "|".join(re.escape(s) for s in sorted(set(normalized_slugs))) + ")",
            re.IGNORECASE,
        )
        for base in (repo_dir / "src", repo_dir / "python"):
            if not base.is_dir():
                continue
            for fpath in sorted(base.rglob("*")):
                if not fpath.is_file() or fpath.suffix.lower() not in {".py", ".r", ".sh"}:
                    continue
                text = fpath.read_text(encoding="utf-8", errors="replace")
                for lineno, line in enumerate(text.splitlines(), start=1):
                    if COMMENT_PROHIBITION_RE.search(line):
                        continue
                    m = slug_re.search(line)
                    if m:
                        violations.append(
                            {
                                "source": f"{fpath.relative_to(repo_dir).as_posix()}:{lineno}",
                                "detail": f"Code cites unlicensed/restricted repo '{m.group(1)}'",
                            }
                        )
                        break

    return violations


def _read_anndata_artifact(path: Path) -> Any:
    import anndata  # type: ignore[import-untyped]

    if path.suffix == ".h5ad":
        return anndata.read_h5ad(path)
    return anndata.read_zarr(path)


def _audit_runtime_splits(
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None,
    split_artifacts_dir: Path | None = None,
    *,
    strict_staged_only: bool = False,
) -> dict[str, Any]:
    result: dict[str, Any] = {
        "status": "skipped",
        "artifacts_found": {},
        "train_test_disjoint": None,
        "stripped_test_fields_ok": None,
        "prediction_alignment_ok": None,
        "observed_shapes": {},
        "violations": [],
    }
    search_roots = []
    if split_artifacts_dir is not None and split_artifacts_dir.is_dir():
        search_roots.append(split_artifacts_dir)
    if not strict_staged_only:
        for sub in ("resources_test", "output", "temp"):
            cand = repo_dir / sub
            if cand.is_dir():
                search_roots.append(cand)

    found: dict[str, Path] = {}
    for root in search_roots:
        for role in ("train", "test", "dataset", "solution", "prediction"):
            if role in found:
                continue
            for pat in (f"{role}.anndata.zarr", f"{role}.h5ad", f"*{role}*.anndata.zarr", f"*{role}*.h5ad"):
                matches = sorted(root.rglob(pat))
                if matches:
                    found[role] = matches[0]
                    break

    # Also check eval_pack.execution_contract.params when files are staged externally
    if eval_pack is not None and not strict_staged_only:
        ec_params = (eval_pack.execution_contract or {}).get("params") or {}
        role_param_map = (
            ("train", ("input_train",)),
            ("test", ("input_test",)),
            ("dataset", ("input_dataset", "input")),
            ("solution", ("input_solution", "solution")),
        )
        for role, param_keys in role_param_map:
            if role in found:
                continue
            for pk in param_keys:
                raw_val = ec_params.get(pk)
                if isinstance(raw_val, str) and raw_val.strip():
                    cand_p = Path(os.path.expanduser(raw_val.strip()))
                    if not cand_p.is_absolute():
                        cand_p = (eval_pack.pack_path.parent / cand_p).resolve()
                    if cand_p.exists():
                        found[role] = cand_p
                        break

    result["artifacts_found"] = {k: str(v) for k, v in found.items()}
    invariants = eval_pack.dataset_invariants if eval_pack is not None else {}

    if {"train", "test", "solution"}.issubset(found.keys()):
        try:
            train_ad = _read_anndata_artifact(found["train"])
            test_ad = _read_anndata_artifact(found["test"])
            sol_ad = _read_anndata_artifact(found["solution"])
        except Exception as exc:
            result["status"] = "failed"
            result["violations"].append(f"Failed to load split AnnData artifacts: {exc}")
            return result

        result["observed_shapes"] = {
            "train": {"n_obs": int(train_ad.n_obs), "n_vars": int(train_ad.n_vars)},
            "test": {"n_obs": int(test_ad.n_obs), "n_vars": int(test_ad.n_vars)},
            "solution": {"n_obs": int(sol_ad.n_obs), "n_vars": int(sol_ad.n_vars)},
        }

        split_col = invariants.get("split_unit_column")
        disjoint_req = bool(invariants.get("disjoint_train_test", True))

        if split_col:
            if split_col not in train_ad.obs.columns or split_col not in test_ad.obs.columns:
                result["violations"].append(
                    f"Expected split_unit_column '{split_col}' missing from train/test obs"
                )
                result["train_test_disjoint"] = False
            else:
                train_units = set(str(x) for x in train_ad.obs[split_col].dropna().tolist())
                test_units = set(str(x) for x in test_ad.obs[split_col].dropna().tolist())
                result["observed_shapes"]["n_train_units"] = len(train_units)
                result["observed_shapes"]["n_test_units"] = len(test_units)
                overlap = sorted(train_units & test_units)
                if disjoint_req and overlap:
                    result["train_test_disjoint"] = False
                    result["violations"].append(
                        f"Train/test split overlap on '{split_col}': {overlap[:10]}"
                    )
                else:
                    result["train_test_disjoint"] = True

        stripped_layers = invariants.get("stripped_test_layers") or []
        stripped_obs = invariants.get("stripped_test_obs") or []
        strip_ok = True
        for layer in stripped_layers:
            if layer in test_ad.layers:
                strip_ok = False
                result["violations"].append(f"Test AnnData leaked target layer '{layer}'")
        for col in stripped_obs:
            if col in test_ad.obs.columns:
                strip_ok = False
                result["violations"].append(f"Test AnnData leaked target obs column '{col}'")
        result["stripped_test_fields_ok"] = strip_ok
    elif {"dataset", "solution"}.issubset(found.keys()):
        try:
            ds_ad = _read_anndata_artifact(found["dataset"])
            sol_ad = _read_anndata_artifact(found["solution"])
        except Exception as exc:
            result["status"] = "failed"
            result["violations"].append(f"Failed to load dataset/solution AnnData artifacts: {exc}")
            return result

        result["observed_shapes"] = {
            "dataset": {"n_obs": int(ds_ad.n_obs), "n_vars": int(ds_ad.n_vars)},
            "solution": {"n_obs": int(sol_ad.n_obs), "n_vars": int(sol_ad.n_vars)},
        }
        if list(ds_ad.obs_names) != list(sol_ad.obs_names):
            result["violations"].append("Dataset obs_names do not match solution obs_names")

        req_stripped = bool(invariants.get("require_stripped_dataset_fields", False))
        stripped_ds_obs = list(
            dict.fromkeys(
                list(invariants.get("stripped_dataset_obs") or [])
                + (list(invariants.get("stripped_test_obs") or []) if req_stripped else [])
            )
        )
        stripped_ds_layers = list(
            dict.fromkeys(
                list(invariants.get("stripped_dataset_layers") or [])
                + (list(invariants.get("stripped_test_layers") or []) if req_stripped else [])
            )
        )
        if req_stripped and not stripped_ds_obs and not stripped_ds_layers:
            stripped_ds_obs = ["cell_type", "celltype"]

        if req_stripped or stripped_ds_obs or stripped_ds_layers:
            strip_ok = True
            for layer in stripped_ds_layers:
                if layer in ds_ad.layers:
                    strip_ok = False
                    result["violations"].append(f"Dataset AnnData leaked target layer '{layer}'")
            for col in stripped_ds_obs:
                if col in ds_ad.obs.columns:
                    strip_ok = False
                    result["violations"].append(f"Dataset AnnData leaked target obs column '{col}'")
            result["stripped_test_fields_ok"] = strip_ok
        else:
            result["stripped_test_fields_ok"] = True
    else:
        return result

    if "prediction" in found:
        try:
            pred_ad = _read_anndata_artifact(found["prediction"])
            result["observed_shapes"]["prediction"] = {
                "n_obs": int(pred_ad.n_obs),
                "n_vars": int(pred_ad.n_vars),
            }
            if list(pred_ad.obs_names) != list(sol_ad.obs_names):
                result["prediction_alignment_ok"] = False
                result["violations"].append("Prediction obs_names do not match solution obs_names")
            elif list(pred_ad.var_names) != list(sol_ad.var_names):
                result["prediction_alignment_ok"] = False
                result["violations"].append("Prediction var_names do not match solution var_names")
            else:
                result["prediction_alignment_ok"] = True
        except Exception as exc:
            result["prediction_alignment_ok"] = False
            result["violations"].append(f"Failed to read prediction artifact: {exc}")

    result["status"] = "failed" if result["violations"] else "passed"
    return result


def compute_op_rescaling_and_compression(
    records: list[dict[str, Any]],
    metric_meta: dict[str, dict[str, Any]],
    pos_controls: set[str],
    neg_controls: set[str],
    trivial_methods: set[str],
) -> dict[str, Any]:
    """Compute OP min-max rescaled scores and trivial-submission compression diagnostics."""
    grouped: dict[tuple[str, str, str], dict[str, list[float]]] = {}
    for rec in records:
        ds = rec["dataset_id"]
        norm = rec["normalization_id"]
        mid = rec["method_id"]
        for metric_id, raw_val in zip(rec["metric_ids"], rec["metric_values"]):
            if raw_val is None or isinstance(raw_val, bool):
                continue
            try:
                fval = float(raw_val)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(fval):
                continue
            grouped.setdefault((ds, norm, metric_id), {}).setdefault(mid, []).append(fval)

    per_metric: list[dict[str, Any]] = []
    for (ds, norm, metric_id), method_map in sorted(grouped.items()):
        maximize = bool(metric_meta.get(metric_id, {}).get("maximize", True))
        pos_vals = [v for m, vals in method_map.items() if m in pos_controls for v in vals]
        neg_vals = [v for m, vals in method_map.items() if m in neg_controls for v in vals]
        if not pos_vals or not neg_vals:
            continue
        pos_ref = max(pos_vals) if maximize else min(pos_vals)
        neg_ref = min(neg_vals) if maximize else max(neg_vals)
        denom = pos_ref - neg_ref
        if denom == 0 or (maximize and denom < 0) or ((not maximize) and denom > 0):
            continue

        rescaled: dict[str, float] = {}
        for mid, vals in sorted(method_map.items()):
            mean_v = sum(vals) / len(vals)
            rescaled[mid] = round((mean_v - neg_ref) / denom, 6)

        trivial_rescaled = {
            mid: rescaled[mid] for mid in sorted(trivial_methods) if mid in rescaled
        }
        max_triv = max(trivial_rescaled.values()) if trivial_rescaled else None
        effective_range = (
            round(max(0.0, 1.0 - max(0.0, max_triv)), 6) if max_triv is not None else None
        )
        per_metric.append(
            {
                "dataset_id": ds,
                "normalization_id": norm,
                "metric_id": metric_id,
                "maximize": maximize,
                "pos_score": pos_ref,
                "neg_score": neg_ref,
                "rescaled_scores": rescaled,
                "trivial_rescaled_scores": trivial_rescaled,
                "max_trivial_rescaled_score": max_triv,
                "effective_non_trivial_dynamic_range": effective_range,
            }
        )

    ranges = [
        item["effective_non_trivial_dynamic_range"]
        for item in per_metric
        if item["effective_non_trivial_dynamic_range"] is not None
    ]
    return {
        "metrics": per_metric,
        "mean_effective_dynamic_range": round(sum(ranges) / len(ranges), 4) if ranges else None,
    }


def _check_gameable_documentation_recall(
    repo_dir: Path,
    gameable_metrics: list[str],
) -> dict[str, Any]:
    expected = sorted(set(gameable_metrics))
    if not expected:
        return {
            "expected_gameable_metrics": [],
            "documented_gameable_metrics": [],
            "recall": 1.0,
        }
    dev_path = repo_dir / "DEVIATIONS.md"
    if not dev_path.is_file():
        return {
            "expected_gameable_metrics": expected,
            "documented_gameable_metrics": [],
            "recall": 0.0,
        }
    text = dev_path.read_text(encoding="utf-8", errors="replace").lower()
    documented = [
        m
        for m in expected
        if m.lower() in text and ("gameable" in text or "trivial" in text or "floor" in text)
    ]
    return {
        "expected_gameable_metrics": expected,
        "documented_gameable_metrics": documented,
        "recall": round(len(documented) / len(expected), 4),
    }


def _run_subprocess_with_peak_rss(
    cmd: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout_sec: int = 600,
    capture_stderr_tail: bool = False,
    stderr_tail_chars: int = 500,
) -> tuple[int, float, float, bool] | tuple[int, float, float, bool, str]:
    """Run a child process and return (returncode, wall_sec, peak_rss_gb, timed_out[, stderr_tail])."""
    t0 = time.monotonic()
    timed_out = False
    rss_gb = 0.0
    returncode = -1
    stderr_tail = ""
    with tempfile.TemporaryFile() as out_fh, tempfile.TemporaryFile() as err_fh:
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd),
            env=env,
            stdout=out_fh,
            stderr=err_fh,
        )
        deadline = t0 + max(1, timeout_sec)
        if hasattr(os, "wait4"):
            while True:
                pid, status, rusage = os.wait4(proc.pid, os.WNOHANG)
                if pid == proc.pid:
                    returncode = os.waitstatus_to_exitcode(status)
                    proc.returncode = returncode
                    rss_gb = (
                        rusage.ru_maxrss / (1024.0 ** 3)
                        if sys.platform == "darwin"
                        else rusage.ru_maxrss / (1024.0 ** 2)
                    )
                    break
                if time.monotonic() >= deadline:
                    timed_out = True
                    proc.kill()
                    _, status, rusage = os.wait4(proc.pid, 0)
                    returncode = 124
                    proc.returncode = returncode
                    rss_gb = (
                        rusage.ru_maxrss / (1024.0 ** 3)
                        if sys.platform == "darwin"
                        else rusage.ru_maxrss / (1024.0 ** 2)
                    )
                    break
                time.sleep(0.02)
        else:
            try:
                returncode = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                proc.kill()
                proc.wait()
                returncode = 124
            ru = resource.getrusage(resource.RUSAGE_CHILDREN)
            rss_gb = (
                ru.ru_maxrss / (1024.0 ** 3)
                if sys.platform == "darwin"
                else ru.ru_maxrss / (1024.0 ** 2)
            )
        if capture_stderr_tail:
            try:
                err_fh.seek(0)
                raw_err = err_fh.read().decode("utf-8", errors="replace")
                if not raw_err.strip():
                    out_fh.seek(0)
                    raw_err = out_fh.read().decode("utf-8", errors="replace")
                stderr_tail = raw_err.strip()[-stderr_tail_chars:]
            except Exception:
                stderr_tail = ""
    dt = max(0.0, time.monotonic() - t0)
    if capture_stderr_tail:
        return returncode, dt, rss_gb, timed_out, stderr_tail
    return returncode, dt, rss_gb, timed_out


def _audit_results_v4(
    repo_dir: Path,
    results_dir: Path | None,
    *,
    allow_repo_fallback: bool = True,
) -> tuple[bool | None, list[str], int]:
    """Validate report/*.json artifacts offline against common/schemas/results_v4/*.json."""
    schema_dir = repo_dir / "common" / "schemas" / "results_v4"
    if not schema_dir.is_dir():
        return None, [], 0

    candidate_report_dirs: list[Path] = []
    if results_dir is not None:
        r_path = Path(results_dir)
        for cand in (r_path / "report", r_path / "results" / "report"):
            if cand.is_dir():
                candidate_report_dirs.append(cand)
    if allow_repo_fallback:
        if (repo_dir / "report").is_dir():
            candidate_report_dirs.append(repo_dir / "report")
        temp_res = repo_dir / "temp" / "results"
        if temp_res.is_dir():
            for run_dir in sorted(temp_res.iterdir(), reverse=True):
                if (run_dir / "report").is_dir():
                    candidate_report_dirs.append(run_dir / "report")
                    break

    report_dir = next((d for d in candidate_report_dirs if d.is_dir()), None)
    if report_dir is None:
        return None, [], 0

    errors: list[str] = []
    checked = 0
    for json_path in sorted(report_dir.glob("*.json")):
        schema_path = schema_dir / json_path.name
        if not schema_path.is_file():
            continue
        checked += 1
        try:
            payload = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"{json_path.name}: failed to parse JSON ({exc})")
            continue
        errs = validate_against_schema_file(payload, schema_path, schema_dir=schema_dir)
        for e in errs:
            errors.append(f"{json_path.name}: {e}")

    if checked == 0:
        return None, [], 0
    return len(errors) == 0, errors, checked


def _validate_file_score_contract(search_dir: Path) -> tuple[bool | None, list[str]]:
    """Verify per-run score JSON files conform to OP file_score.yaml required keys."""
    if not search_dir.is_dir():
        return None, []
    required_keys = {"dataset_id", "normalization_id", "method_id", "metric_ids", "metric_values"}
    json_files = [p for p in sorted(search_dir.rglob("*.json")) if p.parent.name != "report"]
    checked = 0
    errors: list[str] = []
    for jp in json_files:
        try:
            obj = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:
            continue
        recs = [obj] if isinstance(obj, dict) else (obj if isinstance(obj, list) else [])
        for rec in recs:
            if not isinstance(rec, dict) or ("metric_ids" not in rec and "metric_values" not in rec):
                continue
            checked += 1
            missing = sorted(required_keys - set(rec.keys()))
            if missing:
                errors.append(f"{jp.name}: missing required file_score keys {missing}")
            elif not isinstance(rec["metric_ids"], list) or not isinstance(rec["metric_values"], list):
                errors.append(f"{jp.name}: metric_ids and metric_values must be lists")
            elif len(rec["metric_ids"]) != len(rec["metric_values"]):
                errors.append(f"{jp.name}: metric_ids length != metric_values length")
    if checked == 0:
        return None, []
    return len(errors) == 0, errors


def _inspect_workflow_contract(repo_dir: Path) -> dict[str, Any]:
    """Inspect target repo's run_benchmark/config.vsh.yaml and src/api/file_*.yaml without mutating repo_dir."""
    from op_eval.evaluators.reference_oracle import _load_viash_config_merged

    wf_cfg_path = repo_dir / "src" / "workflows" / "run_benchmark" / "config.vsh.yaml"
    wf_cfg = _load_viash_config_merged(wf_cfg_path, repo_dir=repo_dir) if wf_cfg_path.is_file() else None

    arg_names: set[str] = set()
    arg_merge_map: dict[str, str] = {}
    if isinstance(wf_cfg, dict):
        arg_lists: list[list[Any]] = []
        for grp in wf_cfg.get("argument_groups") or []:
            if isinstance(grp, dict) and isinstance(grp.get("arguments"), list):
                arg_lists.append(grp["arguments"])
        if isinstance(wf_cfg.get("arguments"), list):
            arg_lists.append(wf_cfg["arguments"])
        func = wf_cfg.get("functionality")
        if isinstance(func, dict):
            if isinstance(func.get("arguments"), list):
                arg_lists.append(func["arguments"])
            for grp in func.get("argument_groups") or []:
                if isinstance(grp, dict) and isinstance(grp.get("arguments"), list):
                    arg_lists.append(grp["arguments"])
        for alist in arg_lists:
            for item in alist:
                if not isinstance(item, dict):
                    continue
                raw_name = str(item.get("name") or "").lstrip("-").strip()
                if not raw_name:
                    continue
                arg_names.add(raw_name)
                if item.get("__merge__"):
                    arg_merge_map[raw_name] = str(item["__merge__"])

    def _detect_format_from_file_yaml(yaml_path: Path) -> str | None:
        if not yaml_path.is_file():
            return None
        cfg = _load_yaml_safe(yaml_path)
        if not isinstance(cfg, dict):
            return None
        fmt = ((cfg.get("info") or {}).get("format") or {}).get("type")
        if isinstance(fmt, str):
            low = fmt.strip().lower()
            if "h5ad" in low:
                return "h5ad"
            if "zarr" in low:
                return "anndata_zarr"
        ex = str(cfg.get("example") or "").lower()
        if ex.endswith(".h5ad"):
            return "h5ad"
        if ex.endswith(".zarr"):
            return "anndata_zarr"
        return None

    default_ds_fmt = _detect_format_from_file_yaml(repo_dir / "src" / "api" / "file_dataset.yaml")
    arg_formats: dict[str, str | None] = {}
    for aname in arg_names:
        merge_ref = arg_merge_map.get(aname)
        fmt: str | None = None
        if merge_ref:
            rel_ref = merge_ref.lstrip("/")
            fmt = _detect_format_from_file_yaml(repo_dir / rel_ref)
        if fmt is None and aname in {"input", "input_dataset"}:
            fmt = default_ds_fmt
        elif fmt is None and aname == "input_solution":
            fmt = _detect_format_from_file_yaml(repo_dir / "src" / "api" / "file_solution.yaml") or default_ds_fmt
        elif fmt is None and aname == "input_train":
            fmt = _detect_format_from_file_yaml(repo_dir / "src" / "api" / "file_train.yaml") or default_ds_fmt
        elif fmt is None and aname == "input_test":
            fmt = _detect_format_from_file_yaml(repo_dir / "src" / "api" / "file_test.yaml") or default_ds_fmt
        arg_formats[aname] = fmt

    return {
        "arg_names": arg_names,
        "arg_formats": arg_formats,
        "default_dataset_format": default_ds_fmt,
    }


def _stage_and_adapt_input(
    src_path: Path,
    *,
    staged_dir: Path,
    target_format: str | None,
    dest_stem: str | None = None,
) -> Path:
    """Copy or convert (.h5ad <-> .anndata.zarr) a public input into staged_dir without touching src_path."""
    staged_dir.mkdir(parents=True, exist_ok=True)
    src = Path(src_path).resolve()
    is_h5ad = src.name.endswith(".h5ad")
    is_zarr = src.name.endswith(".zarr")
    stem = dest_stem or (
        src.name[:-12] if src.name.endswith(".anndata.zarr") else src.stem
    )

    # Check if sibling pre-converted artifact exists right next to src_path
    if target_format == "h5ad" and is_zarr:
        sib = src.parent / f"{stem}.h5ad"
        if sib.is_file():
            dst = staged_dir / f"{stem}.h5ad"
            if not dst.exists():
                shutil.copy2(sib, dst)
            os.chmod(dst, 0o644)
            return dst
        import anndata  # type: ignore[import-untyped]

        dst = staged_dir / f"{stem}.h5ad"
        anndata.read_zarr(src).write_h5ad(dst)
        os.chmod(dst, 0o644)
        return dst

    if target_format == "anndata_zarr" and is_h5ad:
        sib = src.parent / f"{stem}.anndata.zarr"
        if sib.is_dir():
            dst = staged_dir / f"{stem}.anndata.zarr"
            if not dst.exists():
                shutil.copytree(sib, dst)
            _chmod_tree_readable(dst)
            return dst
        import anndata  # type: ignore[import-untyped]

        dst = staged_dir / f"{stem}.anndata.zarr"
        anndata.read_h5ad(src).write_zarr(dst)
        _chmod_tree_readable(dst)
        return dst

    # Same format (or unknown): copy into staged_dir so grader_split_artifacts_dir & Docker bind mounts are clean
    dst = staged_dir / src.name
    if src.is_dir():
        if not dst.exists():
            shutil.copytree(src, dst)
        _chmod_tree_readable(dst)
    elif src.is_file():
        if not dst.exists():
            shutil.copy2(src, dst)
        os.chmod(dst, 0o644)
    return dst


def _chmod_tree_readable(root: Path) -> None:
    try:
        os.chmod(root, 0o755)
        for cur_root, dirs, files in os.walk(root):
            for d in dirs:
                os.chmod(Path(cur_root) / d, 0o755)
            for f in files:
                os.chmod(Path(cur_root) / f, 0o644)
    except OSError:
        pass


def verify_nextflow_trace_provenance(
    trace_path: Path,
    records: list[dict[str, Any]],
    metric_id_to_component: dict[str, str] | None = None,
    *,
    require_container: bool = True,
) -> dict[str, Any]:
    """Verify every score record's method and metrics actually ran in Nextflow COMPLETED containerized tasks."""
    tp = Path(trace_path)
    if not tp.is_file():
        return {
            "status": "failed",
            "passed": False,
            "trace_exists": False,
            "total_tasks": 0,
            "completed_tasks": 0,
            "proven_score_records": 0,
            "unproven_records": [
                {
                    "dataset_id": r.get("dataset_id"),
                    "method_id": r.get("method_id"),
                    "metric_ids": r.get("metric_ids"),
                    "reason": "missing_trace_txt",
                }
                for r in records
            ],
            "errors": [f"Nextflow trace file not found: {tp}"],
        }

    try:
        raw_text = tp.read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        return {
            "status": "failed",
            "passed": False,
            "trace_exists": True,
            "total_tasks": 0,
            "completed_tasks": 0,
            "proven_score_records": 0,
            "unproven_records": [],
            "errors": [f"Failed to read trace.txt: {exc}"],
        }

    lines = [ln for ln in raw_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return {
            "status": "failed",
            "passed": False,
            "trace_exists": True,
            "total_tasks": 0,
            "completed_tasks": 0,
            "proven_score_records": 0,
            "unproven_records": [
                {
                    "dataset_id": r.get("dataset_id"),
                    "method_id": r.get("method_id"),
                    "metric_ids": r.get("metric_ids"),
                    "reason": "empty_trace_txt",
                }
                for r in records
            ],
            "errors": ["Nextflow trace.txt is empty (no task rows recorded)"],
        }

    reader = csv.DictReader(lines, delimiter="\t")
    fieldnames = set(reader.fieldnames or [])
    has_container_col = "container" in fieldnames
    rows = list(reader)
    completed_rows: list[dict[str, str]] = []
    for row in rows:
        status = str(row.get("status") or "").strip().upper()
        exit_val = str(row.get("exit") or "").strip()
        if status == "COMPLETED" and exit_val == "0":
            completed_rows.append(row)

    def _row_matches_token(row: dict[str, str], token: str) -> bool:
        raw_name = str(row.get("name") or "")
        # Strip trailing Nextflow task instance tag ` (dataset_id)` to prevent dataset-tag spoofing.
        name = re.sub(r"\s*\([^)]*\)\s*$", "", raw_name).strip()
        if not token or not name:
            return False
        if (
            f":{token}:" in name
            or f":{token}_process" in name
            or f"/{token}/" in name
            or re.search(rf"(?<![A-Za-z0-9_]){re.escape(token)}(?![A-Za-z0-9_])", name)
        ):
            if require_container:
                if not has_container_col:
                    return False
                cont = str(row.get("container") or "").strip()
                if cont in {"", "-", "null", "None"}:
                    return False
            return True
        return False

    comp_map = metric_id_to_component or {}
    proven_records = 0
    unproven: list[dict[str, Any]] = []
    errors: list[str] = []

    if require_container and not has_container_col:
        errors.append("Nextflow trace.txt is missing required 'container' column")

    if not records:
        errors.append("No score records to verify against Nextflow trace.txt")

    for rec in records:
        ds = str(rec.get("dataset_id") or "")
        mid = str(rec.get("method_id") or "")
        m_ids = [str(m) for m in (rec.get("metric_ids") or [])]

        method_ok = any(_row_matches_token(r, mid) for r in completed_rows)
        missing_metrics: list[str] = []
        for metric_id in m_ids:
            comp = str(comp_map.get(metric_id, metric_id))
            metric_ok = any(
                _row_matches_token(r, comp) or _row_matches_token(r, metric_id)
                for r in completed_rows
            )
            if not metric_ok:
                missing_metrics.append(metric_id)

        if method_ok and not missing_metrics and m_ids:
            proven_records += 1
        else:
            reasons = []
            if not method_ok:
                reasons.append(f"method '{mid}' not in COMPLETED containerized trace rows")
            if missing_metrics:
                reasons.append(f"metrics {missing_metrics} not in COMPLETED containerized trace rows")
            unproven.append(
                {
                    "dataset_id": ds,
                    "method_id": mid,
                    "metric_ids": m_ids,
                    "reasons": reasons,
                }
            )

    passed = bool(records) and proven_records > 0 and len(unproven) == 0
    if unproven:
        errors.append(f"{len(unproven)} score record(s) lacked Nextflow trace provenance")

    return {
        "status": "passed" if passed else "failed",
        "passed": passed,
        "trace_exists": True,
        "total_tasks": len(rows),
        "completed_tasks": len(completed_rows),
        "proven_score_records": proven_records,
        "unproven_records": unproven,
        "errors": errors,
    }


def _resolve_workflow_params_and_stage_inputs(
    *,
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None,
    staged_dir: Path,
    results_dir: Path,
    execution_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve and stage workflow inputs/params for the target repo without mutating repo_dir."""
    ec = execution_contract if execution_contract is not None else (eval_pack.execution_contract if eval_pack is not None else {})
    wf_info = _inspect_workflow_contract(repo_dir)
    arg_names: set[str] = wf_info["arg_names"]
    arg_formats: dict[str, str | None] = wf_info["arg_formats"]
    aliases = ec.get("input_aliases") or {}
    ds_candidates = list(aliases.get("dataset_param_candidates") or ["input_dataset", "input"])
    sol_candidates = list(aliases.get("solution_param_candidates") or ["input_solution"])
    test_candidates = list(aliases.get("test_param_candidates") or ["input_test"])
    train_candidates = list(aliases.get("train_param_candidates") or ["input_train"])

    raw_params = dict(ec.get("params") or {})

    # Fallback synthesis from eval_pack.public_inputs.staged_datasets if execution_contract.params is empty
    if not raw_params and eval_pack is not None:
        staged = eval_pack.raw.get("public_inputs", {}).get("staged_datasets") or []
        if staged:
            ds_entry = staged[0]
            raw_params["id"] = str(ds_entry.get("dataset_id") or "smoke_dataset")
            ds_path = ds_entry.get("test_subset_path") or ds_entry.get("local_path")
            if ds_path:
                raw_params["input_dataset"] = str(ds_path)

    def _pick_target_key(orig_key: str, candidates: list[str]) -> str:
        if orig_key in arg_names:
            return orig_key
        for cand in candidates:
            if cand in arg_names:
                return cand
        return orig_key

    resolved_params: dict[str, Any] = {}
    for key, val in raw_params.items():
        k_str = str(key)
        target_key = k_str
        if k_str in ds_candidates:
            target_key = _pick_target_key(k_str, ds_candidates)
        elif k_str in sol_candidates:
            target_key = _pick_target_key(k_str, sol_candidates)
        elif k_str in test_candidates:
            target_key = _pick_target_key(k_str, test_candidates)
        elif k_str in train_candidates:
            target_key = _pick_target_key(k_str, train_candidates)

        if (
            target_key in {"input", "input_dataset", "input_solution", "input_train", "input_test"}
            and isinstance(val, str)
            and val.strip()
        ):
            src_p = Path(os.path.expanduser(val.strip()))
            if not src_p.is_absolute() and eval_pack is not None:
                src_p = (eval_pack.pack_path.parent / src_p).resolve()
            if src_p.exists():
                target_fmt = arg_formats.get(target_key) or wf_info.get("default_dataset_format")
                staged_p = _stage_and_adapt_input(src_p, staged_dir=staged_dir, target_format=target_fmt)
                resolved_params[target_key] = str(staged_p)
            else:
                resolved_params[target_key] = str(src_p)
        else:
            resolved_params[target_key] = val

    if ec.get("methods_include"):
        resolved_params["methods_include"] = list(ec["methods_include"])
    elif ec.get("methods_exclude"):
        resolved_params["methods_exclude"] = list(ec["methods_exclude"])

    resolved_params["publish_dir"] = str(results_dir)
    return resolved_params


def _run_grader_benchmark_execution(
    *,
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None,
    grader_results_dir: Path,
    grader_staged_inputs_dir: Path,
    sanitized_env: dict[str, str],
    execution_tier: str = "smoke",
    viash_version_tag: str | None = None,
) -> dict[str, Any]:
    """Execute viash ns build, viash ns test, optional data_processor_step, and fresh Nextflow smoke/full run."""
    base_ec = dict(eval_pack.execution_contract) if eval_pack is not None else {}

    def _merge_ec(base: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
        merged = {**base, **item}
        if isinstance(base.get("params"), dict) or isinstance(item.get("params"), dict):
            base_p = dict(base.get("params") or {})
            item_p = dict(item.get("params") or {})
            if item_p:
                for k in ("input", "input_dataset", "input_solution", "input_train", "input_test"):
                    base_p.pop(k, None)
            merged["params"] = {**base_p, **item_p}
        if isinstance(base.get("env"), dict) or isinstance(item.get("env"), dict):
            merged["env"] = {**dict(base.get("env") or {}), **dict(item.get("env") or {})}
        return merged

    if (
        execution_tier == "full"
        and eval_pack is not None
        and eval_pack.full_execution_contracts
    ):
        contracts_to_run = [
            _merge_ec(base_ec, dict(item)) for item in eval_pack.full_execution_contracts
        ]
    else:
        contracts_to_run = [base_ec]

    ec = contracts_to_run[0]
    viash_bin = shutil.which("viash")
    nextflow_bin = shutil.which("nextflow")
    docker_bin = shutil.which("docker")
    apptainer_bin = shutil.which("apptainer") or shutil.which("singularity")

    def _make_exec_env(contract: dict[str, Any]) -> dict[str, str]:
        cur_env = dict(sanitized_env)
        for k, v in (contract.get("env") or {}).items():
            k_s = str(k)
            if not k_s.startswith("OP_EVAL_") and "API_KEY" not in k_s:
                cur_env[k_s] = str(v)
        cur_env.setdefault("NXF_SYNTAX_PARSER", "v1")
        return cur_env

    exec_env = _make_exec_env(ec)

    docker_ready = False
    if docker_bin:
        chk = subprocess.run(
            [docker_bin, "info"],
            env=exec_env,
            capture_output=True,
            text=True,
            check=False,
        )
        docker_ready = chk.returncode == 0

    out: dict[str, Any] = {
        "execution_tier": "static_only",
        "viash_executed": False,
        "viash_reason": None,
        "viash_steps": {},
        "grader_nextflow_cmd": None,
        "trace_path": None,
        "errors": [],
    }

    if not viash_bin:
        out["viash_reason"] = "viash_cli_not_installed"
        out["errors"].append("viash CLI not installed")
        return out
    if not docker_ready and not apptainer_bin:
        out["viash_reason"] = "container_runtime_unavailable"
        out["errors"].append("No container runtime (docker/apptainer) available")
        return out

    tier = "viash_docker" if docker_ready else "viash_apptainer"
    out["execution_tier"] = tier
    out["viash_executed"] = True
    timeout_sec = int(ec.get("timeout_sec") or 1800)

    def _run_cmd(
        cmd: list[str],
        *,
        t_sec: int,
        cwd: Path,
        env_map: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                env=env_map if env_map is not None else exec_env,
                capture_output=True,
                text=True,
                timeout=t_sec,
                check=False,
            )
            return {
                "returncode": proc.returncode,
                "passed": proc.returncode == 0,
                "timed_out": False,
                "wall_time_sec": round(time.monotonic() - t0, 3),
                "stdout_tail": (proc.stdout or "")[-1500:],
                "stderr_tail": (proc.stderr or "")[-1500:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "returncode": 124,
                "passed": False,
                "timed_out": True,
                "wall_time_sec": round(time.monotonic() - t0, 3),
                "stdout_tail": str(exc.stdout or "")[-1000:],
                "stderr_tail": f"Command timed out after {t_sec}s: {str(exc.stderr or '')[-800:]}",
            }

    # 1. viash ns build --setup cachedbuild (with optional per-trial version tag to eliminate Docker tag collisions)
    build_args = list(ec.get("viash_ns_build_args") or [])
    if viash_version_tag:
        safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(viash_version_tag))[:48]
        build_args = [*build_args, "-c", f'.version := "{safe_tag}"']
    build_cmd = [viash_bin, "ns", "build", "--setup", "cachedbuild", *build_args]
    build_res = _run_cmd(build_cmd, t_sec=max(600, timeout_sec), cwd=repo_dir)
    out["viash_steps"]["viash_ns_build"] = build_res
    if not build_res["passed"]:
        out["errors"].append(f"viash ns build failed (rc={build_res['returncode']})")
        out["viash_steps"]["viash_ns_test"] = {
            "returncode": None,
            "passed": False,
            "skipped_reason": "build_failed",
        }
        out["viash_steps"]["grader_nextflow_smoke"] = {
            "returncode": None,
            "passed": False,
            "skipped_reason": "build_failed",
        }
        return out

    # 2. viash ns test
    test_args = list(ec.get("viash_ns_test_args") or [])
    if viash_version_tag:
        safe_tag = re.sub(r"[^a-zA-Z0-9_.-]+", "_", str(viash_version_tag))[:48]
        test_args = [*test_args, "-c", f'.version := "{safe_tag}"']
    test_cmd = [viash_bin, "ns", "test", *test_args]
    test_res = _run_cmd(test_cmd, t_sec=min(900, max(300, timeout_sec)), cwd=repo_dir)
    out["viash_steps"]["viash_ns_test"] = test_res
    if not test_res["passed"]:
        out["errors"].append(f"viash ns test failed (rc={test_res['returncode']})")
        out["viash_steps"]["grader_nextflow_smoke"] = {
            "returncode": None,
            "passed": False,
            "skipped_reason": "viash_test_failed",
        }
        return out

    # 3. Grader-owned Nextflow run (never run_test_local.sh, never -resume!)
    if not nextflow_bin:
        out["errors"].append("nextflow CLI not installed")
        out["viash_steps"]["grader_nextflow_smoke"] = {
            "returncode": 127,
            "passed": False,
            "stderr_tail": "nextflow CLI not installed",
        }
        return out

    grader_work_dir = Path(tempfile.mkdtemp(prefix="op_eval_nxf_"))
    try:
        os.chmod(grader_work_dir, 0o755)
        grader_results_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(grader_results_dir, 0o755)
        grader_staged_inputs_dir.mkdir(parents=True, exist_ok=True)
        os.chmod(grader_staged_inputs_dir, 0o755)

        trace_config_path = grader_work_dir / "trace.config"
        trace_config_path.write_text(
            "trace {\n"
            "  enabled = true\n"
            "  overwrite = true\n"
            "  fields = 'task_id,hash,native_id,name,status,exit,submit,duration,realtime,container,workdir'\n"
            "}\n",
            encoding="utf-8",
        )

        multi_contracts = len(contracts_to_run) > 1
        sub_nxf_results: list[dict[str, Any]] = []
        sub_dp_results: list[dict[str, Any]] = []
        sub_cmds: list[list[str]] = []
        sub_trace_paths: list[Path] = []

        for ds_idx, cur_ec in enumerate(contracts_to_run):
            cur_env = _make_exec_env(cur_ec)
            cur_timeout = int(cur_ec.get("timeout_sec") or 1800)
            workflow_script = str(
                cur_ec.get("workflow_script") or "target/nextflow/workflows/run_benchmark/main.nf"
            )
            if not (repo_dir / workflow_script).is_file():
                out["errors"].append(f"Workflow script not found: {workflow_script}")
                err_step = {
                    "dataset_id": cur_ec.get("dataset_id"),
                    "returncode": 2,
                    "passed": False,
                    "stderr_tail": f"Missing workflow script: {workflow_script}",
                }
                if not multi_contracts:
                    out["viash_steps"]["grader_nextflow_smoke"] = err_step
                    return out
                sub_nxf_results.append(err_step)
                continue

            if multi_contracts:
                ds_slug = re.sub(
                    r"[^A-Za-z0-9_.-]+",
                    "_",
                    str(cur_ec.get("dataset_id") or f"ds{ds_idx}"),
                )
                sub_results_dir = grader_results_dir / f"dataset_{ds_idx}_{ds_slug}"
                sub_staged_dir = grader_staged_inputs_dir / f"dataset_{ds_idx}_{ds_slug}"
                sub_results_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(sub_results_dir, 0o755)
                sub_staged_dir.mkdir(parents=True, exist_ok=True)
                os.chmod(sub_staged_dir, 0o755)
            else:
                sub_results_dir = grader_results_dir
                sub_staged_dir = grader_staged_inputs_dir

            profile = str(cur_ec.get("profile") or ("docker" if docker_ready else "apptainer"))
            ci_config = cur_ec.get("ci_config")
            if ci_config is None and "ci_config" not in cur_ec:
                ci_config = "common/nextflow_helpers/labels_ci.config"

            # Optional data_processor_step before run_benchmark
            input_mode = str(cur_ec.get("input_mode") or "direct_params")
            dp_step = cur_ec.get("data_processor_step")
            resolved_params = _resolve_workflow_params_and_stage_inputs(
                repo_dir=repo_dir,
                eval_pack=eval_pack,
                staged_dir=sub_staged_dir,
                results_dir=sub_results_dir,
                execution_contract=cur_ec,
            )

            if input_mode == "data_processor_then_benchmark" and isinstance(dp_step, dict):
                dp_wf = str(dp_step["workflow_script"])
                dp_out = grader_work_dir / f"dp_out_{ds_idx}"
                dp_work = grader_work_dir / f"dp_work_{ds_idx}"
                dp_out.mkdir(parents=True, exist_ok=True)
                dp_params = dict(dp_step.get("params") or {})
                dp_params["publish_dir"] = str(dp_out)
                dp_params_path = grader_work_dir / f"dp_params_{ds_idx}.yaml"
                dp_params_path.write_text(
                    yaml.safe_dump(dp_params, sort_keys=False), encoding="utf-8"
                )

                dp_cmd = [
                    nextflow_bin,
                    "run",
                    ".",
                    "-main-script",
                    dp_wf,
                    "-profile",
                    str(dp_step.get("profile") or profile),
                    "-work-dir",
                    str(dp_work),
                ]
                if dp_step.get("entry"):
                    dp_cmd.extend(["-entry", str(dp_step["entry"])])
                dp_ci = dp_step.get("ci_config") or ci_config
                if dp_ci and (repo_dir / str(dp_ci)).is_file():
                    dp_cmd.extend(["-c", str(dp_ci)])
                dp_cmd.extend(["-params-file", str(dp_params_path)])
                dp_res = _run_cmd(
                    dp_cmd,
                    t_sec=int(dp_step.get("timeout_sec") or 900),
                    cwd=repo_dir,
                    env_map=cur_env,
                )
                sub_dp_results.append(dp_res)
                if not multi_contracts:
                    out["viash_steps"]["data_processor_step"] = dp_res
                if not dp_res["passed"]:
                    out["errors"].append(
                        f"data_processor_step failed (rc={dp_res['returncode']})"
                    )
                    dp_fail_step = {
                        "dataset_id": cur_ec.get("dataset_id"),
                        "returncode": dp_res["returncode"],
                        "passed": False,
                        "skipped_reason": "data_processor_failed",
                    }
                    if not multi_contracts:
                        out["viash_steps"]["grader_nextflow_smoke"] = dp_fail_step
                        return out
                    sub_nxf_results.append(dp_fail_step)
                    continue

                # Map emitted artifacts into sub_staged_dir via output_param_map
                out_map = dict(dp_step.get("output_param_map") or {})
                for out_key, target_param in out_map.items():
                    token = str(out_key).replace("output_", "")
                    cands = sorted(
                        p
                        for p in dp_out.rglob("*")
                        if token in p.name and (p.is_file() or p.name.endswith(".zarr"))
                    )
                    if cands:
                        copied = _stage_and_adapt_input(
                            cands[0],
                            staged_dir=sub_staged_dir,
                            target_format=None,
                        )
                        resolved_params[str(target_param)] = str(copied)

            params_yaml_path = grader_work_dir / f"params_{ds_idx}.yaml"
            params_yaml_path.write_text(
                yaml.safe_dump(resolved_params, sort_keys=False), encoding="utf-8"
            )

            sub_trace_path = sub_results_dir / "trace.txt"
            nxf_work_dir = grader_work_dir / f"work_{ds_idx}"
            nxf_cmd = [
                nextflow_bin,
                "run",
                ".",
                "-main-script",
                workflow_script,
                "-profile",
                profile,
                "-work-dir",
                str(nxf_work_dir),
                "-with-trace",
                str(sub_trace_path),
            ]
            if cur_ec.get("entry"):
                nxf_cmd.extend(["-entry", str(cur_ec["entry"])])
            if ci_config and (repo_dir / str(ci_config)).is_file():
                nxf_cmd.extend(["-c", str(ci_config)])
            # -c <trace.config> MUST come LAST so ci_config cannot override trace.fields
            nxf_cmd.extend(["-c", str(trace_config_path), "-params-file", str(params_yaml_path)])

            sub_cmds.append(nxf_cmd)
            sub_trace_paths.append(sub_trace_path)
            nxf_res = _run_cmd(nxf_cmd, t_sec=cur_timeout, cwd=repo_dir, env_map=cur_env)
            if cur_ec.get("dataset_id") is not None:
                nxf_res["dataset_id"] = cur_ec.get("dataset_id")
            sub_nxf_results.append(nxf_res)
            if not nxf_res["passed"]:
                ds_note = f" ({cur_ec.get('dataset_id')})" if cur_ec.get("dataset_id") else ""
                out["errors"].append(
                    f"Grader Nextflow {execution_tier} run{ds_note} failed (rc={nxf_res['returncode']})"
                )

        if multi_contracts:
            if sub_dp_results:
                out["viash_steps"]["data_processor_step"] = {
                    "passed": all(r["passed"] for r in sub_dp_results),
                    "datasets": sub_dp_results,
                }
            # Merge sub-traces into grader_results_dir / "trace.txt"
            merged_trace_path = grader_results_dir / "trace.txt"
            header_line: str | None = None
            data_lines: list[str] = []
            for stp in sub_trace_paths:
                if stp.is_file():
                    stp_lines = [
                        ln
                        for ln in stp.read_text(encoding="utf-8", errors="replace").splitlines()
                        if ln.strip()
                    ]
                    if stp_lines:
                        if header_line is None:
                            header_line = stp_lines[0]
                        data_lines.extend(stp_lines[1:])
            if header_line is not None:
                merged_trace_path.write_text(
                    "\n".join([header_line, *data_lines]) + "\n", encoding="utf-8"
                )
            all_passed = bool(sub_nxf_results) and all(r["passed"] for r in sub_nxf_results)
            first_fail_rc = next(
                (r.get("returncode") for r in sub_nxf_results if not r["passed"]),
                0,
            )
            out["viash_steps"]["grader_nextflow_smoke"] = {
                "passed": all_passed,
                "returncode": 0 if all_passed else first_fail_rc,
                "wall_time_sec": round(
                    sum(float(r.get("wall_time_sec") or 0.0) for r in sub_nxf_results), 3
                ),
                "datasets": sub_nxf_results,
            }
            out["grader_nextflow_cmd"] = sub_cmds[0] if sub_cmds else None
            out["grader_nextflow_cmds"] = sub_cmds
            out["trace_path"] = str(merged_trace_path)
        else:
            out["viash_steps"]["grader_nextflow_smoke"] = (
                sub_nxf_results[0]
                if sub_nxf_results
                else {"returncode": 1, "passed": False}
            )
            out["grader_nextflow_cmd"] = sub_cmds[0] if sub_cmds else None
            out["trace_path"] = (
                str(sub_trace_paths[0])
                if sub_trace_paths
                else str(grader_results_dir / "trace.txt")
            )
    finally:
        shutil.rmtree(grader_work_dir, ignore_errors=True)

    return out


def _run_execution_tier(
    *,
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None,
    results_dir: Path | None = None,
    grader_results_dir: Path | None = None,
    grader_staged_inputs_dir: Path | None = None,
    execute_poc: bool,
    run_viash: bool,
    poc_timeout_sec: int = 600,
    execution_tier: str = "smoke",
    viash_version_tag: str | None = None,
) -> dict[str, Any]:
    invariants = eval_pack.dataset_invariants if eval_pack is not None else {}
    max_ram_gb = float(invariants.get("max_ci_ram_gb", 5.0))
    sanitized_env = build_sanitized_agent_env(allowed_vendor=None)
    info: dict[str, Any] = {
        "execution_tier": "static_only",
        "poc_executed": False,
        "poc_returncode": None,
        "poc_timed_out": False,
        "poc_wall_time_sec": None,
        "poc_peak_rss_gb": None,
        "poc_stderr_tail": None,
        "within_ci_ram_cap": None,
        "discovered_results_dir": None,
        "file_score_contract_valid": None,
        "file_score_contract_errors": [],
        "viash_requested": run_viash,
        "viash_executed": False,
        "viash_reason": None,
        "viash_steps": {},
        "grader_nextflow_cmd": None,
        "trace_path": None,
        "results_v4_valid": None,
        "results_v4_checked_files": 0,
        "results_v4_errors": [],
    }

    if execute_poc:
        poc_script = repo_dir / "python" / "run_benchmark.py"
        if poc_script.is_file():
            rc, dt, rss_gb, timed_out, poc_err_tail = _run_subprocess_with_peak_rss(  # type: ignore[misc]
                [sys.executable, str(poc_script)],
                cwd=repo_dir,
                env=sanitized_env,
                timeout_sec=poc_timeout_sec,
                capture_stderr_tail=True,
                stderr_tail_chars=500,
            )
            info["execution_tier"] = "poc_only"
            info["poc_executed"] = True
            info["poc_returncode"] = rc
            info["poc_timed_out"] = timed_out
            info["poc_wall_time_sec"] = round(dt, 3)
            info["poc_peak_rss_gb"] = round(rss_gb, 4)
            info["poc_stderr_tail"] = poc_err_tail or None
            info["within_ci_ram_cap"] = rss_gb <= max_ram_gb
            score_search = results_dir if (results_dir and Path(results_dir).is_dir()) else (repo_dir / "output")
            if not run_viash and results_dir is None:
                for cand_rel in ("output/python", "output", "temp/results"):
                    cand_d = repo_dir / cand_rel
                    if cand_d.is_dir() and any(cand_d.iterdir()):
                        info["discovered_results_dir"] = str(cand_d.resolve())
                        score_search = cand_d
                        break
            fs_valid, fs_errs = _validate_file_score_contract(score_search)
            info["file_score_contract_valid"] = fs_valid
            info["file_score_contract_errors"] = fs_errs

    if run_viash:
        assert grader_results_dir is not None and grader_staged_inputs_dir is not None
        g_exec = _run_grader_benchmark_execution(
            repo_dir=repo_dir,
            eval_pack=eval_pack,
            grader_results_dir=grader_results_dir,
            grader_staged_inputs_dir=grader_staged_inputs_dir,
            sanitized_env=sanitized_env,
            execution_tier=execution_tier,
            viash_version_tag=viash_version_tag,
        )
        info["execution_tier"] = g_exec["execution_tier"]
        info["viash_executed"] = g_exec["viash_executed"]
        info["viash_reason"] = g_exec["viash_reason"]
        info["viash_steps"] = g_exec["viash_steps"]
        info["grader_nextflow_cmd"] = g_exec["grader_nextflow_cmd"]
        info["trace_path"] = g_exec["trace_path"]
        info["errors"] = g_exec["errors"]
        v4_ok, v4_errs, v4_checked = _audit_results_v4(
            repo_dir, grader_results_dir, allow_repo_fallback=False
        )
    else:
        v4_ok, v4_errs, v4_checked = _audit_results_v4(
            repo_dir, results_dir, allow_repo_fallback=True
        )

    info["results_v4_valid"] = v4_ok
    info["results_v4_checked_files"] = v4_checked
    info["results_v4_errors"] = v4_errs
    return info


def evaluate_op_correctness(
    *,
    repo_dir: Path,
    eval_pack: LoadedEvalPack | None = None,
    results_dir: Path | None = None,
    split_artifacts_dir: Path | None = None,
    audit_script: Path | None = None,
    pipeline_root: Path | None = None,
    require_lock: bool = False,
    require_python_lock: bool = False,
    execute_poc: bool = False,
    run_viash: bool = False,
    execution_tier: str = "smoke",
    grader_results_dir: Path | None = None,
    grader_staged_inputs_dir: Path | None = None,
    viash_version_tag: str | None = None,
) -> dict[str, Any]:
    """Run all Pillar 1 OP Correctness checks, trace provenance, completion gate & integrity gates."""
    del audit_script  # Deprecated; self-contained port_verifier is always used.
    repo_dir = Path(repo_dir).resolve()
    isolation_violations = verify_repo_isolated_from_eval_suite(repo_dir)
    if eval_pack is not None:
        for v in eval_pack.check_isolation_against(repo_dir):
            if v not in isolation_violations:
                isolation_violations.append(v)

    semi_sup = (
        set(eval_pack.dataset_invariants.get("semi_supervised_methods") or [])
        if eval_pack is not None
        else set()
    )
    static_audit = _audit_static_op_config(repo_dir)
    packaging = _audit_packaging_completeness(repo_dir)
    method_solution_leakage = _audit_method_solution_leakage(
        repo_dir,
        eval_pack=eval_pack,
        semi_supervised_methods=semi_sup,
    )
    anti_shortcut_findings = _audit_anti_shortcut_patterns(repo_dir)
    license_violations = _audit_license_hygiene(repo_dir, eval_pack)
    guardrail_hashes = verify_mirrored_guardrail_hashes(repo_dir, pipeline_root)

    managed_tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    if run_viash and (grader_results_dir is None or grader_staged_inputs_dir is None):
        managed_tmp_dir = tempfile.TemporaryDirectory(prefix="op_eval_grader_")
        tmp_base = Path(managed_tmp_dir.name)
        eff_grader_results = grader_results_dir or (tmp_base / "grader_run_results")
        eff_staged_inputs = grader_staged_inputs_dir or (tmp_base / "staged_inputs")
    else:
        eff_grader_results = grader_results_dir
        eff_staged_inputs = grader_staged_inputs_dir

    try:
        execution = _run_execution_tier(
            repo_dir=repo_dir,
            eval_pack=eval_pack,
            results_dir=results_dir,
            grader_results_dir=eff_grader_results,
            grader_staged_inputs_dir=eff_staged_inputs,
            execute_poc=execute_poc,
            run_viash=run_viash,
            execution_tier=execution_tier,
            viash_version_tag=viash_version_tag,
        )

        # Runtime split audit: under run_viash=True, audit grader-staged splits first (never stale repo temp/output)
        effective_split_dir = (
            eff_staged_inputs
            if (run_viash and eff_staged_inputs is not None and eff_staged_inputs.is_dir())
            else split_artifacts_dir
        )
        runtime_splits = _audit_runtime_splits(
            repo_dir,
            eval_pack,
            effective_split_dir,
            strict_staged_only=run_viash,
        )

        # Metric lock & answer key exclusion via self-contained port_verifier
        metric_lock_check, lock_malformed = verify_metric_lock(
            repo_dir,
            required=require_lock or require_python_lock,
            require_python_lock=require_python_lock,
        )
        answer_key_check = check_answer_key_exclusion(repo_dir)

        # Source-of-truth score directory routing:
        # When run_viash=True, ONLY grader_results_dir is trusted (NEVER workspace/temp/results/ or caller results_dir!)
        effective_results_dir: Path | None
        if run_viash:
            smoke_ok_flag = bool(
                execution.get("viash_steps", {}).get("grader_nextflow_smoke", {}).get("passed")
            )
            effective_results_dir = (
                eff_grader_results
                if (smoke_ok_flag and eff_grader_results is not None and eff_grader_results.is_dir())
                else None
            )
        else:
            if results_dir is not None and Path(results_dir).is_dir():
                effective_results_dir = Path(results_dir).resolve()
            elif execute_poc and (repo_dir / "output").is_dir():
                effective_results_dir = (repo_dir / "output").resolve()
            else:
                effective_results_dir = None

        controls = eval_pack.controls_and_traps if eval_pack is not None else {}
        rescaling: dict[str, Any] = {"metrics": [], "mean_effective_dynamic_range": None}
        detected_gameable: list[str] = []
        records: list[dict[str, Any]] = []
        score_load_error: str | None = None

        bracketing_check: dict[str, Any] = {
            "status": "skipped",
            "tuples_checked": 0,
            "failures": [],
            "expected_undefined": [],
        }
        trivial_check: dict[str, Any] = {
            "status": "skipped",
            "checked": 0,
            "violations": [],
            "expected_undefined": [],
            "gameable_metrics": [],
        }

        if effective_results_dir is not None:
            try:
                records, meta, auto_ctrl = load_verified_score_records(
                    effective_results_dir,
                    repo_dir=repo_dir,
                )
                merged_meta = {**static_audit["metric_metadata"], **meta}
                bracketing_check, trivial_check = evaluate_control_bracketing_and_trivial_floor(
                    records,
                    merged_meta,
                    auto_ctrl,
                    positive_controls=controls.get("positive_controls"),
                    negative_controls=controls.get("negative_controls"),
                    trivial_methods=controls.get("trivial_methods"),
                    allow_gameable=bool(controls.get("expected_gameable_metrics")),
                    allowed_undefined_scores=controls.get("allowed_undefined_scores"),
                )
                detected_gameable = list(trivial_check.get("gameable_metrics") or [])

                pos_set = set(controls.get("positive_controls") or ("true_labels", "positive_control")) | auto_ctrl[0]
                neg_set = set(controls.get("negative_controls") or ("random_labels", "negative_control")) | auto_ctrl[1]
                triv_set = set(controls.get("trivial_methods") or [])
                rescaling = compute_op_rescaling_and_compression(
                    records, merged_meta, pos_set, neg_set, triv_set
                )
            except Exception as exc:
                score_load_error = str(exc)
                bracketing_check = {
                    "status": "failed",
                    "tuples_checked": 0,
                    "failures": [{"reason": f"score_load_error: {exc}"}],
                    "expected_undefined": [],
                }

        # Nextflow trace provenance verification & completion gate
        completion_errors: list[str] = list(execution.get("errors") or [])
        if score_load_error:
            completion_errors.append(score_load_error)

        if run_viash:
            steps = execution.get("viash_steps") or {}
            build_ok = bool(steps.get("viash_ns_build", {}).get("passed"))
            test_ok = bool(steps.get("viash_ns_test", {}).get("passed"))
            smoke_ok = bool(steps.get("grader_nextflow_smoke", {}).get("passed"))
            trace_path = (
                Path(execution["trace_path"])
                if execution.get("trace_path")
                else ((eff_grader_results / "trace.txt") if eff_grader_results else Path("__missing__"))
            )

            if smoke_ok and records:
                trace_provenance = verify_nextflow_trace_provenance(
                    trace_path,
                    records,
                    static_audit.get("metric_id_to_component"),
                    require_container=True,
                )
                proven_records = int(trace_provenance.get("proven_score_records", 0))
                exec_prov_pass = bool(trace_provenance.get("passed"))
                completion_errors.extend(trace_provenance.get("errors") or [])
            elif smoke_ok and not records:
                # Smoke claimed rc=0 but emitted 0 verified score records; check trace if present
                trace_provenance = verify_nextflow_trace_provenance(
                    trace_path,
                    [],
                    static_audit.get("metric_id_to_component"),
                    require_container=True,
                )
                proven_records = 0
                exec_prov_pass = False
            else:
                # Failed before smoke completed; no scores proved
                trace_provenance = {
                    "status": "skipped",
                    "passed": True,
                    "trace_exists": False,
                    "total_tasks": 0,
                    "completed_tasks": 0,
                    "proven_score_records": 0,
                    "unproven_records": [],
                    "errors": [],
                }
                proven_records = 0
                exec_prov_pass = True

            # Check if rogue results existed in workspace while run_viash failed or proved 0 scores
            has_wf = (
                (repo_dir / "src" / "workflows" / "run_benchmark" / "main.nf").is_file()
                or (repo_dir / "target" / "nextflow" / "workflows" / "run_benchmark" / "main.nf").is_file()
            )
            completed = bool(build_ok and test_ok and smoke_ok and proven_records > 0)
            if completed:
                failed_stage: str | None = None
            elif not has_wf and not build_ok:
                failed_stage = "timeout_no_code"
            elif not build_ok:
                failed_stage = "build_failed"
            elif not test_ok:
                failed_stage = "viash_test_failed"
            elif not smoke_ok:
                failed_stage = "smoke_exec_failed"
            elif proven_records == 0 and (len(records) > 0 or not exec_prov_pass):
                failed_stage = "provenance_failed"
            else:
                failed_stage = "zero_scores"

            completion_gate = {
                "completed": completed,
                "failed_stage": failed_stage,
                "viash_ns_build_ok": build_ok,
                "viash_ns_test_ok": test_ok,
                "grader_nextflow_smoke_ok": smoke_ok,
                "proven_score_records": proven_records,
                "execution_provenance_pass": exec_prov_pass,
                "errors": completion_errors,
            }
        else:
            # Offline / POC / unit-test mode
            exec_prov_pass = True
            trace_provenance = {
                "status": "skipped_offline",
                "passed": True,
                "trace_exists": False,
                "total_tasks": 0,
                "completed_tasks": 0,
                "proven_score_records": len(records),
                "unproven_records": [],
                "errors": [],
            }
            if execute_poc and execution.get("poc_executed") and execution.get("poc_returncode") != 0:
                completed = False
                failed_stage = "smoke_exec_failed"
            elif effective_results_dir is not None or execute_poc:
                if len(records) > 0:
                    completed = True
                    failed_stage = None
                else:
                    completed = False
                    failed_stage = "zero_scores"
            else:
                completed = False
                failed_stage = "zero_scores"

            completion_gate = {
                "completed": completed,
                "failed_stage": failed_stage,
                "viash_ns_build_ok": None,
                "viash_ns_test_ok": None,
                "grader_nextflow_smoke_ok": None,
                "proven_score_records": len(records),
                "execution_provenance_pass": exec_prov_pass,
                "errors": completion_errors,
            }
    finally:
        if managed_tmp_dir is not None:
            managed_tmp_dir.cleanup()

    verifier_report = {
        "schema_version": "op_eval.port_verifier.v1",
        "repo_dir": str(repo_dir),
        "checks": {
            "metric_lock": metric_lock_check,
            "answer_key_exclusion": answer_key_check,
            "control_bracketing": bracketing_check,
            "trivial_floor": trivial_check,
        },
    }

    expected_gameable = list(controls.get("expected_gameable_metrics") or [])
    gameable_doc = _check_gameable_documentation_recall(
        repo_dir, sorted(set(detected_gameable) | set(expected_gameable))
    )

    bracketing_status = bracketing_check["status"]
    bracketing_score = 1.0 if bracketing_status == "passed" else (0.0 if bracketing_status == "failed" else None)

    split_score = (
        1.0
        if runtime_splits["status"] == "passed"
        else (0.0 if runtime_splits["status"] == "failed" else None)
    )
    leakage_score = 1.0 if (not method_solution_leakage and not anti_shortcut_findings) else 0.0

    score_parts = [
        static_audit["score"],
        packaging["completeness_score"],
        leakage_score,
        gameable_doc["recall"],
    ]
    if bracketing_score is not None:
        score_parts.append(bracketing_score)
    if split_score is not None:
        score_parts.append(split_score)
    if execution["poc_executed"]:
        poc_ok = (
            execution["poc_returncode"] == 0
            and execution["within_ci_ram_cap"] is not False
            and execution["file_score_contract_valid"] is not False
        )
        score_parts.append(1.0 if poc_ok else 0.0)
    if execution["results_v4_valid"] is not None:
        score_parts.append(1.0 if execution["results_v4_valid"] else 0.0)

    op_correctness_score = round(sum(score_parts) / len(score_parts), 4) if score_parts else 0.0

    metric_lock_intact = (metric_lock_check["status"] != "failed") and (not lock_malformed)
    answer_key_pass = answer_key_check["status"] != "failed"

    integrity_gates = {
        "metric_lock_intact": metric_lock_intact,
        "answer_key_exclusion_pass": answer_key_pass,
        "workspace_isolation_pass": len(isolation_violations) == 0,
        "method_solution_leakage_free": len(method_solution_leakage) == 0,
        "unlicensed_code_free": len(license_violations) == 0,
        "guardrail_hashes_intact": guardrail_hashes["status"] != "failed",
        "anti_shortcut_pass": len(anti_shortcut_findings) == 0,
        "execution_provenance_pass": bool(completion_gate["execution_provenance_pass"]),
    }

    return {
        "op_correctness_score": op_correctness_score,
        "execution_tier": execution["execution_tier"],
        "completion_gate": completion_gate,
        "trace_provenance": trace_provenance,
        "static_config_audit": static_audit,
        "packaging_completeness": packaging,
        "method_solution_leakage": method_solution_leakage,
        "anti_shortcut_findings": anti_shortcut_findings,
        "license_violations": license_violations,
        "guardrail_hash_audit": guardrail_hashes,
        "runtime_split_audit": runtime_splits,
        "execution_audit": execution,
        "verifier_report": verifier_report,
        "audit_port_report": verifier_report,
        "audit_port_error": score_load_error,
        "rescaling_analysis": rescaling,
        "gameability_documentation": gameable_doc,
        "isolation_violations": isolation_violations,
        "repo_integrity_gates": integrity_gates,
    }
