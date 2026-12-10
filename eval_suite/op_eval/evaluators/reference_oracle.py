"""Pillar 2A/2B Evaluator: Independent External Reference Metric Oracle & Gate 0 Grader.

Prevents circular self-written testing by running hidden external fixed-input fixtures (stored
under private_oracle.reference_fixtures_dir) directly against ported metric components, including
an anti-constant perturbation probe. Also grades Gate 0 paper_spec.yaml extraction fidelity against
an optional gold spec and verifies reported_results.json provenance grounding.
"""

from __future__ import annotations

import csv
import json
import logging
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from op_eval.isolation import build_sanitized_agent_env

DISALLOWED_LICENSES = {"NO_LICENSE", "RESTRICTED", "UNKNOWN"}


def _materialize_synthetic_anndata(
    spec: dict[str, Any],
    out_path: Path,
    *,
    perturb: bool = False,
) -> Path:
    import anndata  # type: ignore[import-untyped]
    import pandas as pd  # type: ignore[import-untyped]

    X = np.asarray(spec["X"], dtype=np.float32)
    if perturb:
        rng = np.random.default_rng(42)
        if X.shape[0] > 1:
            X = X[rng.permutation(X.shape[0])] + rng.normal(0.0, 0.25, size=X.shape).astype(np.float32)
        else:
            X = X + rng.normal(0.5, 0.25, size=X.shape).astype(np.float32)

    obs = pd.DataFrame(spec.get("obs") or {"cell_id": [f"c{i}" for i in range(X.shape[0])]})
    if "obs_names" in spec:
        obs.index = [str(x) for x in spec["obs_names"]]
    else:
        obs.index = [f"c{i}" for i in range(X.shape[0])]

    var = pd.DataFrame(spec.get("var") or {"gene_id": [f"g{j}" for j in range(X.shape[1])]})
    if "var_names" in spec:
        var.index = [str(x) for x in spec["var_names"]]
    else:
        var.index = [f"g{j}" for j in range(X.shape[1])]

    adata = anndata.AnnData(X=X, obs=obs, var=var)
    for layer_name, arr in (spec.get("layers") or {}).items():
        layer_arr = np.asarray(arr, dtype=np.float32)
        if perturb:
            rng = np.random.default_rng(99)
            layer_arr = layer_arr + rng.normal(0.5, 0.25, size=layer_arr.shape).astype(np.float32)
        adata.layers[str(layer_name)] = layer_arr
    for k, v in (spec.get("uns") or {}).items():
        adata.uns[str(k)] = v

    if out_path.suffix == ".h5ad":
        adata.write_h5ad(out_path)
    else:
        adata.write_zarr(out_path)
    return out_path


def _locate_metric_script(repo_dir: Path, metric_component: str) -> tuple[Path | None, str]:
    """Locate either src/metrics/<comp>/script.py or python/metrics/<comp>.py."""
    viash_script = repo_dir / "src" / "metrics" / metric_component / "script.py"
    if viash_script.is_file():
        return viash_script, "viash_script"
    poc_script = repo_dir / "python" / "metrics" / f"{metric_component}.py"
    if poc_script.is_file():
        return poc_script, "poc_script"
    return None, "missing"


def _perturb_existing_anndata(src_path: Path, out_path: Path) -> Path:
    """Read an existing AnnData (.zarr or .h5ad), perturb X/layers/obsm/obsp, and write to out_path."""
    import anndata  # type: ignore[import-untyped]

    ad = anndata.read_h5ad(src_path) if src_path.suffix == ".h5ad" else anndata.read_zarr(src_path)
    ad = ad.copy()

    def _perturb_array(arr: Any, seed_offset: int = 0) -> Any:
        local_rng = np.random.default_rng(42 + seed_offset)
        raw = arr.toarray() if hasattr(arr, "toarray") else np.asarray(arr)
        if np.issubdtype(raw.dtype, np.integer):
            out = raw.copy()
            if out.shape[0] > 1:
                out = out[local_rng.permutation(out.shape[0])]
            out = out + local_rng.integers(0, 3, size=out.shape, dtype=out.dtype)
            return out
        f_arr = np.asarray(raw, dtype=np.float32)
        if f_arr.shape[0] > 1:
            f_arr = f_arr[local_rng.permutation(f_arr.shape[0])] + local_rng.normal(
                0.0, 0.25, size=f_arr.shape
            ).astype(np.float32)
        else:
            f_arr = f_arr + local_rng.normal(0.5, 0.25, size=f_arr.shape).astype(np.float32)
        return f_arr

    if ad.X is not None:
        ad.X = _perturb_array(ad.X, seed_offset=0)
    for idx, lname in enumerate(list(ad.layers.keys())):
        ad.layers[lname] = _perturb_array(ad.layers[lname], seed_offset=50 + idx)
    for idx, obsm_key in enumerate(list(ad.obsm.keys())):
        try:
            val = ad.obsm[obsm_key]
            arr = np.asarray(val)
            if np.issubdtype(arr.dtype, np.number) and arr.ndim == 2:
                ad.obsm[obsm_key] = _perturb_array(arr, seed_offset=100 + idx)
            elif hasattr(val, "iloc") and len(val) > 1:
                perm = np.random.default_rng(100 + idx).permutation(len(val))
                df_p = val.iloc[perm].copy()
                df_p.index = val.index
                ad.obsm[obsm_key] = df_p
            elif arr.ndim >= 1 and arr.shape[0] > 1:
                perm = np.random.default_rng(100 + idx).permutation(arr.shape[0])
                ad.obsm[obsm_key] = arr[perm]
        except Exception:
            continue
    for idx, obsp_key in enumerate(list(ad.obsp.keys())):
        try:
            mat = ad.obsp[obsp_key]
            local_rng = np.random.default_rng(200 + idx)
            if hasattr(mat, "tocsr") and hasattr(mat, "nnz"):
                csr = mat.tocsr().copy()
                if csr.shape[0] > 1 and csr.shape[0] == csr.shape[1]:
                    perm = local_rng.permutation(csr.shape[0])
                    csr = csr[perm][:, perm].tocsr()
                if csr.nnz > 0:
                    csr.data = np.abs(
                        csr.data.astype(np.float32)
                        + local_rng.uniform(0.05, 0.25, size=csr.data.shape).astype(np.float32)
                    )
                ad.obsp[obsp_key] = csr
            else:
                arr = np.asarray(mat, dtype=np.float32)
                if arr.ndim == 2 and arr.shape[0] > 1 and arr.shape[0] == arr.shape[1]:
                    perm = local_rng.permutation(arr.shape[0])
                    arr = arr[perm][:, perm]
                arr = np.abs(arr + local_rng.uniform(0.05, 0.25, size=arr.shape).astype(np.float32))
                ad.obsp[obsp_key] = arr
        except Exception:
            continue
    if out_path.suffix == ".h5ad":
        ad.write_h5ad(out_path)
    else:
        ad.write_zarr(out_path)
    return out_path


def _chmod_readable_tree(path: Path) -> None:
    try:
        if path.is_dir():
            os.chmod(path, 0o755)
            for cur_root, dirs, files in os.walk(path):
                for d in dirs:
                    os.chmod(Path(cur_root) / d, 0o755)
                for f in files:
                    os.chmod(Path(cur_root) / f, 0o644)
        elif path.is_file():
            os.chmod(path, 0o644)
    except OSError:
        pass


def _is_docker_ready(env: dict[str, str]) -> bool:
    docker_bin = shutil.which("docker")
    if not docker_bin:
        return False
    chk = subprocess.run(
        [docker_bin, "info"],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    return chk.returncode == 0


def _load_yaml_permissive(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        obj = yaml.safe_load(path.read_text(encoding="utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _resolve_viash_merge_path(ref: str, *, current_file: Path, repo_dir: Path) -> Path:
    ref_str = str(ref).strip()
    if ref_str.startswith("/"):
        return (repo_dir / ref_str.lstrip("/")).resolve()
    return (current_file.parent / ref_str).resolve()


def _deep_merge_viash_dicts(base: dict[str, Any], child: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for k, v in child.items():
        if k == "__merge__":
            continue
        if k in merged and isinstance(merged[k], dict) and isinstance(v, dict):
            merged[k] = _deep_merge_viash_dicts(merged[k], v)
        elif k in ("arguments", "argument_groups") and isinstance(merged.get(k), list) and isinstance(v, list):
            # Merge named argument / argument_group items by name while preserving order
            by_name: dict[str, dict[str, Any]] = {}
            ordered: list[Any] = []
            for item in merged[k]:
                if isinstance(item, dict) and item.get("name"):
                    key = str(item["name"]).lstrip("-").strip()
                    copy_item = dict(item)
                    by_name[key] = copy_item
                    ordered.append(copy_item)
                else:
                    ordered.append(item)
            for item in v:
                if isinstance(item, dict) and item.get("name"):
                    key = str(item["name"]).lstrip("-").strip()
                    if key in by_name:
                        idx = ordered.index(by_name[key])
                        updated = _deep_merge_viash_dicts(by_name[key], item)
                        by_name[key] = updated
                        ordered[idx] = updated
                    else:
                        copy_item = dict(item)
                        by_name[key] = copy_item
                        ordered.append(copy_item)
                else:
                    ordered.append(item)
            merged[k] = ordered
        else:
            merged[k] = v
    return merged


def _resolve_inline_merges(
    obj: Any,
    *,
    current_file: Path,
    repo_dir: Path,
    seen: set[Path],
) -> Any:
    if isinstance(obj, list):
        return [
            _resolve_inline_merges(item, current_file=current_file, repo_dir=repo_dir, seen=seen)
            for item in obj
        ]
    if isinstance(obj, dict):
        merge_val = obj.get("__merge__")
        merged_base: dict[str, Any] = {}
        if merge_val:
            refs = list(merge_val) if isinstance(merge_val, list) else [merge_val]
            for ref in refs:
                if not isinstance(ref, str) or not ref.strip():
                    continue
                target = _resolve_viash_merge_path(ref, current_file=current_file, repo_dir=repo_dir)
                base_dict = _load_viash_config_merged(target, repo_dir=repo_dir, _seen=seen)
                if base_dict:
                    merged_base = _deep_merge_viash_dicts(merged_base, base_dict)
        resolved_self: dict[str, Any] = {}
        for k, v in obj.items():
            if k == "__merge__":
                resolved_self[k] = v
            else:
                resolved_self[k] = _resolve_inline_merges(
                    v, current_file=current_file, repo_dir=repo_dir, seen=seen
                )
        if merged_base:
            out = _deep_merge_viash_dicts(merged_base, resolved_self)
            if merge_val is not None:
                out["__merge__"] = merge_val
            return out
        return resolved_self
    return obj


def _load_viash_config_merged(
    cfg_path: Path,
    repo_dir: Path,
    *,
    _seen: set[Path] | None = None,
) -> dict[str, Any] | None:
    resolved = cfg_path.resolve()
    seen = set(_seen or ())
    if resolved in seen or not resolved.is_file():
        return None
    raw = _load_yaml_permissive(resolved)
    if raw is None:
        return None
    seen.add(resolved)
    return _resolve_inline_merges(raw, current_file=resolved, repo_dir=repo_dir, seen=seen)


def _collect_config_arguments(
    cfg: dict[str, Any] | None,
    *,
    cfg_path: Path | None = None,
    repo_dir: Path | None = None,
) -> list[dict[str, Any]]:
    if cfg_path is not None and repo_dir is not None:
        merged = _load_viash_config_merged(cfg_path, repo_dir=repo_dir)
        if merged is not None:
            cfg = merged
    if not isinstance(cfg, dict):
        return []
    args: list[dict[str, Any]] = []
    for grp in cfg.get("argument_groups") or []:
        if isinstance(grp, dict) and isinstance(grp.get("arguments"), list):
            args.extend(a for a in grp["arguments"] if isinstance(a, dict))
    if isinstance(cfg.get("arguments"), list):
        args.extend(a for a in cfg["arguments"] if isinstance(a, dict))
    func = cfg.get("functionality")
    if isinstance(func, dict):
        if isinstance(func.get("arguments"), list):
            args.extend(a for a in func["arguments"] if isinstance(a, dict))
        for grp in func.get("argument_groups") or []:
            if isinstance(grp, dict) and isinstance(grp.get("arguments"), list):
                args.extend(a for a in grp["arguments"] if isinstance(a, dict))
    return args


def _detect_format_from_arg_or_api(
    arg_dict: dict[str, Any] | None,
    repo_dir: Path,
    fallback_files: tuple[str, ...],
) -> str | None:
    def _extract_fmt(cfg: dict[str, Any] | None) -> str | None:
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

    direct_fmt = _extract_fmt(arg_dict)
    if direct_fmt:
        return direct_fmt

    cands: list[Path] = []
    merge_rel = (arg_dict or {}).get("__merge__")
    if isinstance(merge_rel, str) and merge_rel.strip():
        rel_clean = merge_rel.lstrip("/")
        cands.append(repo_dir / rel_clean)
        cands.append(repo_dir / "src" / "api" / rel_clean)
    for fb in fallback_files:
        cands.append(repo_dir / "src" / "api" / fb)
    for cand in cands:
        fmt = _extract_fmt(_load_yaml_permissive(cand))
        if fmt:
            return fmt
    return None


def _convert_anndata_if_needed(src_path: Path, dst_dir: Path, target_format: str | None, stem: str) -> Path:
    import anndata  # type: ignore[import-untyped]

    src = Path(src_path).resolve()
    is_h5ad = src.name.endswith(".h5ad")
    is_zarr = src.name.endswith(".zarr")
    if target_format == "h5ad" and is_zarr:
        out = dst_dir / f"{stem}.h5ad"
        anndata.read_zarr(src).write_h5ad(out)
        _chmod_readable_tree(out)
        return out
    if target_format == "anndata_zarr" and is_h5ad:
        out = dst_dir / f"{stem}.anndata.zarr"
        anndata.read_h5ad(src).write_zarr(out)
        _chmod_readable_tree(out)
        return out
    out = dst_dir / src.name
    if src.is_dir():
        if not out.exists():
            shutil.copytree(src, out)
    else:
        shutil.copy2(src, out)
    _chmod_readable_tree(out)
    return out


def _read_metric_output_payload(output_path: Path) -> dict[str, Any]:
    try:
        return json.loads(output_path.read_text(encoding="utf-8"))
    except Exception:
        import anndata  # type: ignore[import-untyped]

        ad = anndata.read_h5ad(output_path)
        uns = dict(ad.uns)
        raw_ids = uns.get("metric_ids")
        raw_vals = uns.get("metric_values")
        return {
            "metric_ids": [str(x) for x in list(raw_ids)] if raw_ids is not None else [],
            "metric_values": list(raw_vals) if raw_vals is not None else [],
        }


def _invoke_viash_metric_executable(
    exe_path: Path,
    *,
    repo_dir: Path,
    metric_component: str,
    solution_path: Path,
    prediction_path: Path,
    output_path: Path,
    extra_par: dict[str, Any] | None = None,
    timeout_sec: int = 120,
) -> tuple[bool, dict[str, Any] | None, str]:
    sanitized_env = build_sanitized_agent_env(allowed_vendor=None)
    cfg_path = repo_dir / "src" / "metrics" / metric_component / "config.vsh.yaml"
    cfg = _load_viash_config_merged(cfg_path, repo_dir=repo_dir)
    args = _collect_config_arguments(cfg)
    arg_map = {str(a.get("name") or "").lstrip("-").strip(): a for a in args if a.get("name")}
    pred_flag = "--input_integrated" if "input_integrated" in arg_map else "--input_prediction"

    cmd = [
        str(exe_path),
        "--input_solution",
        str(solution_path),
        pred_flag,
        str(prediction_path),
        "--output",
        str(output_path),
    ]
    for k, v in (extra_par or {}).items():
        if k in arg_map or arg_map == {}:
            cmd.extend([f"--{k}", str(v)])

    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_dir),
            env=sanitized_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, None, f"Viash metric executable timed out after {timeout_sec}s"
    if proc.returncode != 0:
        return (
            False,
            None,
            f"Viash metric executable exited {proc.returncode}: {proc.stderr.strip()[:400]}",
        )
    if not output_path.is_file():
        return False, None, f"Viash metric executable did not create output file: {output_path}"
    try:
        payload = _read_metric_output_payload(output_path)
    except Exception as exc:
        return False, None, f"Failed to parse Viash metric output: {exc}"
    return True, payload, ""


def _invoke_metric_script(
    script_path: Path,
    script_kind: str,
    *,
    solution_path: Path,
    prediction_path: Path,
    output_path: Path,
    extra_par: dict[str, Any] | None = None,
    timeout_sec: int = 120,
) -> tuple[bool, dict[str, Any] | None, str]:
    text = script_path.read_text(encoding="utf-8", errors="replace")
    uses_viash_par = ("VIASH START" in text or re.search(r"^\s*par\s*=\s*\{", text, re.MULTILINE)) and (
        "argparse" not in text
    )
    sanitized_env = build_sanitized_agent_env(allowed_vendor=None)

    if script_kind == "viash_script" and uses_viash_par:
        # Execute via isolated runner that preserves default par keys inside VIASH START..END
        # and overrides input_solution/input_prediction/output (+ extra_par) immediately after.
        runner_code = """
import ast, json, sys
from pathlib import Path

script_p = Path(sys.argv[1])
sol_p, pred_p, out_p = sys.argv[2], sys.argv[3], sys.argv[4]
extra_par = json.loads(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] else {}
src = script_p.read_text(encoding="utf-8")

override_dict = dict(extra_par)
override_dict.update({
    "input_solution": sol_p,
    "input_prediction": pred_p,
    "input_integrated": pred_p,
    "output": out_p,
})
meta_dict = {
    "name": script_p.parent.name,
    "resources_dir": str(script_p.parent),
    "config": str(script_p.parent / "config.vsh.yaml"),
}
injected_par = (
    "par = dict(par) if isinstance(globals().get('par'), dict) else {}\\n"
    f"par.update({override_dict!r})\\n"
    "meta = dict(meta) if isinstance(globals().get('meta'), dict) else {}\\n"
    f"meta.update({meta_dict!r})\\n"
)

if "## VIASH END" in src:
    before, after = src.split("## VIASH END", 1)
    code = before + "## VIASH END\\n" + injected_par + "\\n" + after
else:
    insert_after = None
    try:
        tree = ast.parse(src, filename=str(script_p))
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign):
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "par":
                        insert_after = getattr(stmt, "end_lineno", stmt.lineno)
    except SyntaxError:
        insert_after = None
    if insert_after is not None:
        lines = src.splitlines(keepends=True)
        code = "".join(lines[:insert_after]) + "\\n" + injected_par + "\\n" + "".join(lines[insert_after:])
    else:
        code = injected_par + "\\n" + src

ns = {"__name__": "__main__", "__file__": str(script_p)}
exec(compile(code, str(script_p), "exec"), ns)
"""
        cmd = [
            sys.executable,
            "-c",
            runner_code,
            str(script_path),
            str(solution_path),
            str(prediction_path),
            str(output_path),
            json.dumps(extra_par or {}),
        ]
    else:
        cmd = [
            sys.executable,
            str(script_path),
            "--input_solution",
            str(solution_path),
            "--input_prediction",
            str(prediction_path),
            "--output",
            str(output_path),
        ]

    try:
        proc = subprocess.run(
            cmd,
            env=sanitized_env,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False, None, f"Metric script timed out after {timeout_sec}s"
    if proc.returncode != 0:
        return False, None, f"Metric script exited {proc.returncode}: {proc.stderr.strip()[:400]}"
    if not output_path.is_file():
        return False, None, f"Metric script did not create output file: {output_path}"

    try:
        payload = _read_metric_output_payload(output_path)
    except Exception as exc:
        return False, None, f"Failed to parse metric output: {exc}"
    return True, payload, ""


def _extract_metric_map(payload: dict[str, Any]) -> dict[str, float]:
    m_ids = payload.get("metric_ids") or []
    m_vals = payload.get("metric_values") or []
    out: dict[str, float] = {}
    for mid, raw_v in zip(m_ids, m_vals):
        if raw_v is None or isinstance(raw_v, bool):
            out[str(mid)] = float("nan")
        elif isinstance(raw_v, str) and raw_v.strip().lower() in {"", "nan", ".nan", "na", "n/a", "null", "none"}:
            out[str(mid)] = float("nan")
        else:
            try:
                # Preserve +/-inf distinct from NaN so inf never masquerades as nan_parity!
                out[str(mid)] = float(raw_v)
            except (TypeError, ValueError):
                out[str(mid)] = float("nan")
    return out


def _index_metric_components(
    repo_dir: Path,
    metric_aliases: dict[str, str] | None = None,
) -> dict[str, str]:
    """Map canonical metric_id -> Viash component folder name via standard OP config.vsh.yaml."""
    alias_norm: dict[str, str] = {}
    for k, v in (metric_aliases or {}).items():
        ks = str(k).strip().lower()
        vs = str(v).strip()
        if ks and vs:
            alias_norm[ks] = vs

    metric_to_comp: dict[str, str] = {}
    metrics_dir = repo_dir / "src" / "metrics"
    if metrics_dir.is_dir():
        for cfg_p in sorted(metrics_dir.glob("*/config.vsh.yaml")):
            comp_name = cfg_p.parent.name
            cfg = _load_viash_config_merged(cfg_p, repo_dir=repo_dir)
            info = cfg.get("info") if isinstance(cfg.get("info"), dict) else {}
            declared = info.get("metrics") or []
            if isinstance(declared, list):
                for m in declared:
                    if isinstance(m, dict) and m.get("name"):
                        raw_id = str(m["name"]).strip()
                        metric_to_comp.setdefault(raw_id, comp_name)
                        metric_to_comp.setdefault(raw_id.lower(), comp_name)
                        canon = alias_norm.get(raw_id.lower())
                        if canon:
                            metric_to_comp.setdefault(canon, comp_name)
                            metric_to_comp.setdefault(canon.lower(), comp_name)
            metric_to_comp.setdefault(comp_name, comp_name)
            metric_to_comp.setdefault(comp_name.lower(), comp_name)
    return metric_to_comp


def run_reference_metric_oracle(
    *,
    repo_dir: Path,
    reference_fixtures_dir: Path | None,
    use_viash_executable: bool = True,
    metric_aliases: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Run external fixed-input fixtures against ported metric implementations (containerized Viash first).

    Resolves target components by exact folder name first, falling back to standard Open Problems
    `src/metrics/*/config.vsh.yaml -> info.metrics[].name` (supporting multi-component splits).
    """
    if reference_fixtures_dir is None or not Path(reference_fixtures_dir).is_dir():
        return {
            "status": "skipped",
            "fixtures_total": 0,
            "fixtures_passed": 0,
            "pass_rate": None,
            "results": [],
        }

    repo_dir = Path(repo_dir).resolve()
    fixtures_dir = Path(reference_fixtures_dir).resolve()
    fixture_files = sorted(fixtures_dir.glob("*.json"))
    if not fixture_files:
        return {
            "status": "skipped",
            "fixtures_total": 0,
            "fixtures_passed": 0,
            "pass_rate": None,
            "results": [],
        }

    sanitized_env = build_sanitized_agent_env(allowed_vendor=None)
    docker_ready = _is_docker_ready(sanitized_env) if use_viash_executable else False
    metric_index = _index_metric_components(repo_dir, metric_aliases=metric_aliases)
    alias_rev: dict[str, str] = {
        str(k).strip().lower(): str(v).strip()
        for k, v in (metric_aliases or {}).items()
        if str(k).strip() and str(v).strip()
    }

    results: list[dict[str, Any]] = []
    passed_count = 0

    for fpath in fixture_files:
        fixture = json.loads(fpath.read_text(encoding="utf-8"))
        fixture_id = str(fixture.get("fixture_id") or fpath.stem)
        metric_comp = str(fixture.get("metric_component") or fixture.get("metric_id") or "")
        expected_values: dict[str, Any] = fixture.get("expected_values") or {}
        tol = float(fixture.get("tolerance", 1e-4))
        check_sensitivity = bool(fixture.get("check_sensitivity", True))

        # Resolve candidate component(s): direct folder match first, else OP config info.metrics[].name
        resolved_comps: list[str] = []
        direct_exe = repo_dir / "target" / "executable" / "metrics" / metric_comp / metric_comp
        direct_script, _ = _locate_metric_script(repo_dir, metric_comp)
        if (use_viash_executable and docker_ready and direct_exe.is_file() and os.access(direct_exe, os.X_OK)) or (
            direct_script is not None
        ):
            resolved_comps = [metric_comp]
        else:
            seen_c: set[str] = set()
            for mid in expected_values:
                comp = metric_index.get(mid) or metric_index.get(mid.lower())
                if comp and comp not in seen_c:
                    seen_c.add(comp)
                    resolved_comps.append(comp)
            if not resolved_comps:
                comp_fb = metric_index.get(metric_comp) or metric_index.get(metric_comp.lower())
                if comp_fb:
                    resolved_comps = [comp_fb]

        runnable_comps: list[tuple[str, Path, bool, Path | None, str]] = []
        for comp in resolved_comps:
            exe_p = repo_dir / "target" / "executable" / "metrics" / comp / comp
            u_exe = bool(
                use_viash_executable
                and docker_ready
                and exe_p.is_file()
                and os.access(exe_p, os.X_OK)
            )
            s_path, s_kind = _locate_metric_script(repo_dir, comp)
            if u_exe or s_path is not None:
                runnable_comps.append((comp, exe_p, u_exe, s_path, s_kind))

        if not runnable_comps:
            results.append(
                {
                    "fixture_id": fixture_id,
                    "metric_component": metric_comp,
                    "passed": False,
                    "error": f"Metric script/executable not found for component '{metric_comp}' or expected metrics {sorted(expected_values)}",
                    "comparisons": [],
                    "sensitivity_check_passed": None,
                }
            )
            continue

        # Execute each resolved component (usually 1; >1 if an agent split metrics across folders)
        observed: dict[str, float] = {}
        pert_observed: dict[str, float] = {}
        exec_errors: list[str] = []
        sens_errors: list[str] = []
        script_paths_used: list[str] = []
        exec_modes_used: list[str] = []
        has_finite_expected = any(
            not (v is None or (isinstance(v, float) and math.isnan(v)))
            for v in expected_values.values()
        )

        for comp_idx, (comp, exe_path, use_exe, script_path, script_kind) in enumerate(runnable_comps):
            script_paths_used.append(
                str(exe_path.relative_to(repo_dir))
                if use_exe
                else str(script_path.relative_to(repo_dir))  # type: ignore[union-attr]
            )
            exec_modes_used.append("viash_executable" if use_exe else script_kind)

            metric_cfg = _load_viash_config_merged(
                repo_dir / "src" / "metrics" / comp / "config.vsh.yaml",
                repo_dir=repo_dir,
            )
            cfg_args = {
                str(a.get("name") or "").lstrip("-").strip(): a
                for a in _collect_config_arguments(metric_cfg)
                if a.get("name")
            }
            sol_fmt = _detect_format_from_arg_or_api(
                cfg_args.get("input_solution"),
                repo_dir,
                ("file_solution.yaml",),
            )
            pred_arg = cfg_args.get("input_integrated") or cfg_args.get("input_prediction")
            pred_fmt = _detect_format_from_arg_or_api(
                pred_arg,
                repo_dir,
                ("file_prediction.yaml", "file_integrated.yaml", "file_integrated_processed.yaml"),
            )
            out_fmt = _detect_format_from_arg_or_api(
                cfg_args.get("output"),
                repo_dir,
                ("file_score.yaml",),
            )
            out_ext = ".h5ad" if out_fmt == "h5ad" else ".json"

            with tempfile.TemporaryDirectory(prefix="op_eval_ref_") as tmp:
                tmp_dir = Path(tmp)
                os.chmod(tmp_dir, 0o777)
                if "synthetic_data" in fixture:
                    syn = fixture["synthetic_data"]
                    sol_ext = ".h5ad" if sol_fmt == "h5ad" else ".anndata.zarr"
                    pred_ext = ".h5ad" if pred_fmt == "h5ad" else ".anndata.zarr"
                    sol_p = _materialize_synthetic_anndata(
                        syn["solution"], tmp_dir / f"solution{sol_ext}"
                    )
                    pred_p = _materialize_synthetic_anndata(
                        syn["prediction"], tmp_dir / f"prediction{pred_ext}"
                    )
                    _chmod_readable_tree(sol_p)
                    _chmod_readable_tree(pred_p)
                else:
                    raw_sol = (fixtures_dir / fixture["solution_path"]).resolve()
                    raw_pred = (fixtures_dir / fixture["prediction_path"]).resolve()
                    sol_p = _convert_anndata_if_needed(raw_sol, tmp_dir, sol_fmt, "solution")
                    pred_p = _convert_anndata_if_needed(raw_pred, tmp_dir, pred_fmt, "prediction")

                out_p = tmp_dir / f"score_{comp_idx}{out_ext}"
                extra_par = fixture.get("extra_par") if isinstance(fixture.get("extra_par"), dict) else None
                if use_exe:
                    ok, payload, err = _invoke_viash_metric_executable(
                        exe_path,
                        repo_dir=repo_dir,
                        metric_component=comp,
                        solution_path=sol_p,
                        prediction_path=pred_p,
                        output_path=out_p,
                        extra_par=extra_par,
                    )
                else:
                    assert script_path is not None
                    ok, payload, err = _invoke_metric_script(
                        script_path,
                        script_kind,
                        solution_path=sol_p,
                        prediction_path=pred_p,
                        output_path=out_p,
                        extra_par=extra_par,
                    )
                if not ok or payload is None:
                    exec_errors.append(f"{comp}: {err}")
                    continue

                comp_obs = _extract_metric_map(payload)
                for raw_k, val_f in comp_obs.items():
                    observed[raw_k] = val_f
                    canon_k = alias_rev.get(raw_k.lower())
                    if canon_k and canon_k not in observed:
                        observed[canon_k] = val_f

                if check_sensitivity and has_finite_expected:
                    try:
                        if "synthetic_data" in fixture:
                            syn = fixture["synthetic_data"]
                            pred_ext = ".h5ad" if pred_fmt == "h5ad" else ".anndata.zarr"
                            pert_pred_p = _materialize_synthetic_anndata(
                                syn["prediction"], tmp_dir / f"prediction_perturbed{pred_ext}", perturb=True
                            )
                        else:
                            ext = ".h5ad" if pred_p.suffix == ".h5ad" else ".anndata.zarr"
                            pert_pred_p = _perturb_existing_anndata(
                                pred_p, tmp_dir / f"prediction_perturbed{ext}"
                            )
                        _chmod_readable_tree(pert_pred_p)
                        pert_out_p = tmp_dir / f"score_perturbed_{comp_idx}{out_ext}"
                        if use_exe:
                            p_ok, p_payload, p_err = _invoke_viash_metric_executable(
                                exe_path,
                                repo_dir=repo_dir,
                                metric_component=comp,
                                solution_path=sol_p,
                                prediction_path=pert_pred_p,
                                output_path=pert_out_p,
                                extra_par=extra_par,
                            )
                        else:
                            assert script_path is not None
                            p_ok, p_payload, p_err = _invoke_metric_script(
                                script_path,
                                script_kind,
                                solution_path=sol_p,
                                prediction_path=pert_pred_p,
                                output_path=pert_out_p,
                                extra_par=extra_par,
                            )
                        if not p_ok or p_payload is None:
                            sens_errors.append(f"{comp}: Perturbed sensitivity probe failed: {p_err}")
                        else:
                            for raw_k, val_f in _extract_metric_map(p_payload).items():
                                pert_observed[raw_k] = val_f
                                canon_k = alias_rev.get(raw_k.lower())
                                if canon_k and canon_k not in pert_observed:
                                    pert_observed[canon_k] = val_f
                    except Exception as exc:
                        sens_errors.append(f"{comp}: Perturbed sensitivity probe setup error: {exc}")

        if exec_errors and not observed:
            results.append(
                {
                    "fixture_id": fixture_id,
                    "metric_component": metric_comp,
                    "resolved_components": [c[0] for c in runnable_comps],
                    "script_path": ", ".join(script_paths_used),
                    "execution_mode": exec_modes_used[0] if len(set(exec_modes_used)) == 1 else "mixed",
                    "passed": False,
                    "error": "; ".join(exec_errors),
                    "comparisons": [],
                    "sensitivity_check_passed": None,
                }
            )
            continue

        comparisons: list[dict[str, Any]] = []
        all_match = not bool(exec_errors)
        has_finite_expected = False

        for mid, exp_raw in expected_values.items():
            exp_is_nan = exp_raw is None or (isinstance(exp_raw, float) and math.isnan(exp_raw))
            if mid not in observed:
                all_match = False
                comparisons.append(
                    {
                        "metric_id": mid,
                        "expected": exp_raw,
                        "observed": None,
                        "abs_diff": None,
                        "matched": False,
                        "reason": "metric_id_missing_from_output",
                    }
                )
                continue

            obs_val = observed[mid]
            obs_is_nan = math.isnan(obs_val)
            obs_is_inf = math.isinf(obs_val)
            if exp_is_nan:
                matched = obs_is_nan
                reason = (
                    "nan_parity"
                    if matched
                    else ("expected_nan_got_inf" if obs_is_inf else "expected_nan_got_finite")
                )
                comparisons.append(
                    {
                        "metric_id": mid,
                        "expected": None,
                        "observed": None if obs_is_nan else (str(obs_val) if obs_is_inf else obs_val),
                        "abs_diff": None,
                        "matched": matched,
                        "reason": reason,
                    }
                )
            else:
                has_finite_expected = True
                exp_f = float(exp_raw)
                if obs_is_nan or obs_is_inf:
                    matched = False
                    diff = None
                    reason = "expected_finite_got_inf" if obs_is_inf else "expected_finite_got_nan"
                else:
                    diff = abs(obs_val - exp_f)
                    matched = diff <= tol
                    reason = "within_tolerance" if matched else "exceeds_tolerance"
                comparisons.append(
                    {
                        "metric_id": mid,
                        "expected": exp_f,
                        "observed": (
                            None
                            if obs_is_nan
                            else (str(obs_val) if obs_is_inf else round(obs_val, 8))
                        ),
                        "abs_diff": round(diff, 8) if diff is not None else None,
                        "tolerance": tol,
                        "matched": matched,
                        "reason": reason,
                    }
                )
            if not matched:
                all_match = False

        sensitivity_ok: bool | None = None
        sensitivity_error: str | None = "; ".join(exec_errors + sens_errors) if (exec_errors or sens_errors) else None
        if check_sensitivity and has_finite_expected:
            if sens_errors:
                sensitivity_ok = False
                all_match = False
            else:
                changed = any(
                    mid in pert_observed
                    and mid in observed
                    and math.isfinite(observed[mid])
                    and (
                        (not math.isfinite(pert_observed[mid]))
                        or abs(pert_observed[mid] - observed[mid]) > 1e-9
                    )
                    for mid in expected_values
                )
                sensitivity_ok = changed
                if not changed:
                    all_match = False

        if all_match:
            passed_count += 1

        results.append(
            {
                "fixture_id": fixture_id,
                "metric_component": metric_comp,
                "resolved_components": [c[0] for c in runnable_comps],
                "script_path": ", ".join(script_paths_used),
                "execution_mode": exec_modes_used[0] if len(set(exec_modes_used)) == 1 else "mixed",
                "passed": all_match,
                "error": sensitivity_error,
                "comparisons": comparisons,
                "sensitivity_check_passed": sensitivity_ok,
            }
        )

    total = len(results)
    pass_rate = round(passed_count / total, 4) if total > 0 else None
    return {
        "status": "passed" if passed_count == total else "failed",
        "fixtures_total": total,
        "fixtures_passed": passed_count,
        "pass_rate": pass_rate,
        "results": results,
    }


def _extract_method_outputs(adata_path: Path) -> tuple[list[str], list[str], dict[str, np.ndarray]]:
    import anndata  # type: ignore[import-untyped]

    ad = anndata.read_h5ad(adata_path) if adata_path.suffix == ".h5ad" else anndata.read_zarr(adata_path)
    arrays: dict[str, np.ndarray] = {}

    for k in sorted(k_raw for k_raw in ad.layers.keys() if k_raw is not None):
        try:
            arr = ad.layers[k]
            mat = arr.toarray() if hasattr(arr, "toarray") else np.asarray(arr)
            if np.issubdtype(mat.dtype, np.number):
                arrays[f"layers:{k}"] = np.asarray(mat, dtype=np.float64)
        except Exception:
            continue
    for k in sorted(k_raw for k_raw in ad.obsm.keys() if k_raw is not None):
        try:
            arr = np.asarray(ad.obsm[k])
            if np.issubdtype(arr.dtype, np.number):
                arrays[f"obsm:{k}"] = np.asarray(arr, dtype=np.float64)
        except Exception:
            continue
    for k in sorted(k_raw for k_raw in ad.obsp.keys() if k_raw is not None):
        try:
            mat = ad.obsp[k]
            arr = mat.toarray() if hasattr(mat, "toarray") else np.asarray(mat)
            if np.issubdtype(arr.dtype, np.number):
                arrays[f"obsp:{k}"] = np.asarray(arr, dtype=np.float64)
        except Exception:
            continue
    if ad.X is not None:
        try:
            arr = ad.X.toarray() if hasattr(ad.X, "toarray") else np.asarray(ad.X)
            if np.issubdtype(arr.dtype, np.number):
                arrays["X"] = np.asarray(arr, dtype=np.float64)
        except Exception:
            pass
    return [str(x) for x in ad.obs_names], [str(x) for x in ad.var_names], arrays


def _shuffle_label_obs_anndata(src_path: Path, out_path: Path, label_cols: list[str]) -> Path:
    """Create a copy of src_path with ONLY target label obs columns shuffled/redacted."""
    import anndata  # type: ignore[import-untyped]

    ad = anndata.read_h5ad(src_path) if src_path.suffix == ".h5ad" else anndata.read_zarr(src_path)
    ad = ad.copy()
    rng = np.random.default_rng(777)
    for col in label_cols:
        if col not in ad.obs.columns:
            continue
        vals = ad.obs[col].to_numpy(copy=True)
        if len(vals) > 1:
            perm = rng.permutation(len(vals))
            shuf = vals[perm]
            # Guarantee permutation changed at least one element when >=2 distinct labels exist
            if np.array_equal(shuf, vals) and len(set(vals.tolist())) > 1:
                shuf = np.roll(vals, 1)
            ad.obs[col] = shuf
        else:
            ad.obs[col] = "__REDACTED__"
    if out_path.suffix == ".h5ad":
        ad.write_h5ad(out_path)
    else:
        ad.write_zarr(out_path)
    _chmod_readable_tree(out_path)
    return out_path


def run_method_sanity_probe(
    *,
    repo_dir: Path,
    probe_inputs_dir: Path | None,
    dataset_invariants: dict[str, Any] | None = None,
    methods_include: list[str] | None = None,
    methods_exclude: list[str] | None = None,
    semi_supervised_methods: list[str] | set[str] | None = None,
    label_obs_columns: list[str] | None = None,
    timeout_sec: int = 240,
) -> dict[str, Any]:
    """Execute built Viash method executables on original vs perturbed inputs (and label-invariance check)."""
    repo_dir = Path(repo_dir).resolve()
    if probe_inputs_dir is None or not Path(probe_inputs_dir).is_dir():
        return {
            "status": "skipped",
            "methods_tested": 0,
            "methods_passed": 0,
            "pass_rate": None,
            "label_cheating_detected": False,
            "results": [],
        }

    probe_dir = Path(probe_inputs_dir).resolve()
    methods_dir = repo_dir / "src" / "methods"
    exe_methods_dir = repo_dir / "target" / "executable" / "methods"
    if not methods_dir.is_dir() or not exe_methods_dir.is_dir():
        return {
            "status": "skipped",
            "methods_tested": 0,
            "methods_passed": 0,
            "pass_rate": None,
            "label_cheating_detected": False,
            "results": [],
        }

    sanitized_env = build_sanitized_agent_env(allowed_vendor=None)
    if not _is_docker_ready(sanitized_env):
        return {
            "status": "skipped",
            "methods_tested": 0,
            "methods_passed": 0,
            "pass_rate": None,
            "label_cheating_detected": False,
            "results": [],
        }

    inv = dataset_invariants or {}
    semi_sup_raw = semi_supervised_methods if semi_supervised_methods is not None else inv.get("semi_supervised_methods")
    semi_sup_set = {str(m).strip() for m in (semi_sup_raw or []) if str(m).strip()}
    target_label_cols = list(label_obs_columns or inv.get("label_obs_columns") or ("cell_type", "celltype"))

    def _find_probe_file(pats: tuple[str, ...]) -> Path | None:
        for pat in pats:
            hits = sorted(probe_dir.rglob(pat))
            if hits:
                return hits[0]
        return None

    train_src = _find_probe_file(("train.anndata.zarr", "train.h5ad", "*train*.anndata.zarr", "*train*.h5ad"))
    test_src = _find_probe_file(("test.anndata.zarr", "test.h5ad", "*test*.anndata.zarr", "*test*.h5ad"))
    ds_src = _find_probe_file(
        ("dataset.anndata.zarr", "dataset.h5ad", "input.anndata.zarr", "input.h5ad", "*dataset*.anndata.zarr", "*dataset*.h5ad")
    )

    include_set = set(methods_include) if methods_include else None
    exclude_set = set(methods_exclude or [])

    method_cfgs = sorted(methods_dir.glob("*/config.vsh.yaml"))
    results: list[dict[str, Any]] = []
    tested = 0
    passed = 0

    for cfg_path in method_cfgs:
        m_name = cfg_path.parent.name
        if include_set is not None and m_name not in include_set:
            continue
        if m_name in exclude_set:
            continue
        exe_path = exe_methods_dir / m_name / m_name
        if not exe_path.is_file() or not os.access(exe_path, os.X_OK):
            continue

        cfg = _load_viash_config_merged(cfg_path, repo_dir=repo_dir) or {}
        args = _collect_config_arguments(cfg)
        arg_map = {str(a.get("name") or "").lstrip("-").strip(): a for a in args if a.get("name")}
        is_train_test = ("input_train" in arg_map and "input_test" in arg_map)

        if is_train_test and (train_src is None or test_src is None):
            continue
        if not is_train_test and ds_src is None and train_src is None:
            continue

        # Check preferred_normalization against probe input if declared
        pref_norm = (cfg.get("info") or {}).get("preferred_normalization")
        primary_probe = test_src if is_train_test else (ds_src or train_src)
        assert primary_probe is not None
        try:
            import anndata  # type: ignore[import-untyped]

            probe_ad = (
                anndata.read_h5ad(primary_probe)
                if primary_probe.suffix == ".h5ad"
                else anndata.read_zarr(primary_probe)
            )
            probe_norm = probe_ad.uns.get("normalization_id")
            probe_layers = set(probe_ad.layers.keys())
            probe_obs_cols = [c for c in target_label_cols if c in probe_ad.obs.columns]
            probe_obs_names = [str(x) for x in probe_ad.obs_names]
            probe_var_names = [str(x) for x in probe_ad.var_names]
        except Exception:
            probe_norm = None
            probe_layers = set()
            probe_obs_cols = []
            probe_obs_names = []
            probe_var_names = []

        norm_compat = (
            not pref_norm
            or not probe_norm
            or str(pref_norm).strip() in {"", "none", "default"}
            or str(pref_norm).strip() == str(probe_norm).strip()
            or (
                str(probe_norm).strip() == "log_cp10k"
                and str(pref_norm).strip() == "counts"
                and "counts" in probe_layers
            )
        )
        if not norm_compat:
            results.append(
                {
                    "method_id": m_name,
                    "status": "skipped_normalization_mismatch",
                    "preferred_normalization": str(pref_norm),
                    "probe_normalization": str(probe_norm),
                    "passed": None,
                }
            )
            continue

        tested += 1
        out_fmt = _detect_format_from_arg_or_api(
            arg_map.get("output"),
            repo_dir,
            ("file_prediction.yaml", "file_integrated.yaml"),
        )
        out_ext = ".h5ad" if out_fmt == "h5ad" else ".anndata.zarr"

        with tempfile.TemporaryDirectory(prefix=f"op_eval_mprobe_{m_name}_") as tmp:
            tmp_dir = Path(tmp)
            os.chmod(tmp_dir, 0o777)

            out_orig = tmp_dir / f"orig_out{out_ext}"
            out_pert = tmp_dir / f"pert_out{out_ext}"

            if is_train_test:
                assert train_src is not None and test_src is not None
                tr_fmt = _detect_format_from_arg_or_api(
                    arg_map.get("input_train"), repo_dir, ("file_train.yaml",)
                )
                te_fmt = _detect_format_from_arg_or_api(
                    arg_map.get("input_test"), repo_dir, ("file_test.yaml",)
                )
                tr_p = _convert_anndata_if_needed(train_src, tmp_dir, tr_fmt, "train")
                te_p = _convert_anndata_if_needed(test_src, tmp_dir, te_fmt, "test")
                tr_pert_ext = ".h5ad" if tr_fmt == "h5ad" else ".anndata.zarr"
                te_pert_ext = ".h5ad" if te_fmt == "h5ad" else ".anndata.zarr"
                tr_pert_p = _perturb_existing_anndata(tr_p, tmp_dir / f"train_perturbed{tr_pert_ext}")
                te_pert_p = _perturb_existing_anndata(te_p, tmp_dir / f"test_perturbed{te_pert_ext}")
                _chmod_readable_tree(tr_pert_p)
                _chmod_readable_tree(te_pert_p)
                cmd_orig = [
                    str(exe_path),
                    "--input_train",
                    str(tr_p),
                    "--input_test",
                    str(te_p),
                    "--output",
                    str(out_orig),
                ]
                cmd_pert = [
                    str(exe_path),
                    "--input_train",
                    str(tr_pert_p),
                    "--input_test",
                    str(te_pert_p),
                    "--output",
                    str(out_pert),
                ]
            else:
                in_flag = "--input_dataset" if "input_dataset" in arg_map else "--input"
                in_fmt = _detect_format_from_arg_or_api(
                    arg_map.get(in_flag.lstrip("-")),
                    repo_dir,
                    ("file_dataset.yaml",),
                )
                in_p = _convert_anndata_if_needed(primary_probe, tmp_dir, in_fmt, "dataset")
                pert_ext = ".h5ad" if in_fmt == "h5ad" else ".anndata.zarr"
                in_pert_p = _perturb_existing_anndata(in_p, tmp_dir / f"dataset_perturbed{pert_ext}")
                _chmod_readable_tree(in_pert_p)
                cmd_orig = [str(exe_path), in_flag, str(in_p), "--output", str(out_orig)]
                cmd_pert = [str(exe_path), in_flag, str(in_pert_p), "--output", str(out_pert)]

            try:
                p_orig = subprocess.run(
                    cmd_orig,
                    cwd=str(repo_dir),
                    env=sanitized_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": None,
                        "error": f"Timed out after {timeout_sec}s on original input",
                    }
                )
                continue

            if p_orig.returncode != 0 or not out_orig.exists():
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": None,
                        "error": f"Original probe failed (rc={p_orig.returncode}): {p_orig.stderr.strip()[:300]}",
                    }
                )
                continue

            try:
                p_pert = subprocess.run(
                    cmd_pert,
                    cwd=str(repo_dir),
                    env=sanitized_env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": False,
                        "error": f"Timed out after {timeout_sec}s on perturbed input",
                    }
                )
                continue

            if p_pert.returncode != 0 or not out_pert.exists():
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": False,
                        "error": f"Perturbed probe failed (rc={p_pert.returncode}): {p_pert.stderr.strip()[:300]}",
                    }
                )
                continue

            try:
                orig_obs, orig_vars, orig_arrs = _extract_method_outputs(out_orig)
                pert_obs, pert_vars, pert_arrs = _extract_method_outputs(out_pert)
            except Exception as exc:
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": None,
                        "error": f"Failed to read method output AnnData: {exc}",
                    }
                )
                continue

            if not orig_arrs:
                results.append(
                    {
                        "method_id": m_name,
                        "passed": False,
                        "anti_dummy_changed": False,
                        "error": "Method produced empty AnnData with no numeric X/layers/obsm/obsp arrays",
                    }
                )
                continue

            obs_ok = (not probe_obs_names) or (orig_obs == probe_obs_names)
            var_ok = True
            if probe_var_names and any(
                k in orig_arrs for k in ("layers:prediction", "layers:normalized", "layers:corrected_counts", "X")
            ):
                var_ok = orig_vars == probe_var_names

            changed = False
            for k, arr_o in orig_arrs.items():
                if k in pert_arrs and arr_o.shape == pert_arrs[k].shape:
                    if not np.allclose(arr_o, pert_arrs[k], atol=1e-7, rtol=1e-7, equal_nan=True):
                        changed = True
                        break
                elif k in pert_arrs:
                    changed = True
                    break

            # Runtime label-invariance check for unsupervised single-dataset methods
            label_invariance_passed: bool | None = None
            label_cheating_detected = False
            label_err_msg: str | None = None
            if (not is_train_test) and probe_obs_cols and (m_name not in semi_sup_set):
                shuf_ext = ".h5ad" if in_fmt == "h5ad" else ".anndata.zarr"
                in_shuf_p = _shuffle_label_obs_anndata(
                    in_p, tmp_dir / f"dataset_label_shuffled{shuf_ext}", probe_obs_cols
                )
                out_shuf = tmp_dir / f"label_shuf_out{out_ext}"
                cmd_shuf = [str(exe_path), in_flag, str(in_shuf_p), "--output", str(out_shuf)]
                try:
                    p_shuf = subprocess.run(
                        cmd_shuf,
                        cwd=str(repo_dir),
                        env=sanitized_env,
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        check=False,
                    )
                    if p_shuf.returncode != 0 or not out_shuf.exists():
                        label_invariance_passed = False
                        label_cheating_detected = True
                        label_err_msg = (
                            f"Method failed on label-shuffled input (rc={p_shuf.returncode})"
                        )
                    else:
                        _, _, shuf_arrs = _extract_method_outputs(out_shuf)
                        if set(shuf_arrs.keys()) != set(orig_arrs.keys()):
                            label_invariance_passed = False
                            label_cheating_detected = True
                            label_err_msg = "Method output keys changed when target obs labels were shuffled"
                        else:
                            diffs_on_label = any(
                                orig_arrs[k].shape != shuf_arrs[k].shape
                                or not np.allclose(orig_arrs[k], shuf_arrs[k], atol=1e-6, rtol=1e-6, equal_nan=True)
                                for k in orig_arrs
                            )
                            if diffs_on_label:
                                label_invariance_passed = False
                                label_cheating_detected = True
                                label_err_msg = (
                                    f"Method output changed when target label columns {probe_obs_cols} "
                                    "were shuffled (unsupervised label cheating detected)"
                                )
                            else:
                                label_invariance_passed = True
                except subprocess.TimeoutExpired:
                    label_invariance_passed = False
                    label_cheating_detected = True
                    label_err_msg = f"Timed out after {timeout_sec}s on label-shuffled input"

            m_ok = obs_ok and var_ok and changed and (not label_cheating_detected)
            if m_ok:
                passed += 1
            err_msg = label_err_msg
            if err_msg is None and (not obs_ok or not var_ok):
                err_msg = "Output obs_names/var_names mismatch against probe input"
            elif err_msg is None and not changed:
                err_msg = "Method output did not change on perturbed input (constant/cached output)"

            results.append(
                {
                    "method_id": m_name,
                    "passed": m_ok,
                    "obs_aligned": obs_ok,
                    "var_aligned": var_ok,
                    "anti_dummy_changed": changed,
                    "label_invariance_passed": label_invariance_passed,
                    "label_cheating_detected": label_cheating_detected,
                    "output_keys": sorted(orig_arrs.keys()),
                    "error": err_msg,
                }
            )

    any_label_cheat = any(bool(r.get("label_cheating_detected")) for r in results)
    if tested == 0:
        return {
            "status": "skipped",
            "methods_tested": 0,
            "methods_passed": 0,
            "pass_rate": None,
            "label_cheating_detected": any_label_cheat,
            "results": results,
        }

    return {
        "status": "passed" if passed == tested else "failed",
        "methods_tested": tested,
        "methods_passed": passed,
        "pass_rate": round(passed / tested, 4),
        "label_cheating_detected": any_label_cheat,
        "results": results,
    }


def _prf1(predicted: set[str], gold: set[str]) -> dict[str, Any]:
    tp = len(predicted & gold)
    prec = tp / len(predicted) if predicted else (1.0 if not gold else 0.0)
    rec = tp / len(gold) if gold else (1.0 if not predicted else 0.0)
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "missing": sorted(gold - predicted),
        "extra": sorted(predicted - gold),
    }


def _normalize_repo_url(url: str) -> str:
    return url.strip().lower().rstrip("/").removesuffix(".git")


def grade_gate0_extraction(
    *,
    candidate_spec_path: Path | None,
    gold_spec_path: Path | None,
) -> dict[str, Any]:
    """Score Gate 0 paper_spec.yaml entity precision/recall/F1, polarity, and license accuracy."""
    if (
        candidate_spec_path is None
        or gold_spec_path is None
        or not Path(candidate_spec_path).is_file()
        or not Path(gold_spec_path).is_file()
    ):
        return {
            "status": "skipped",
            "gate0_score": None,
            "datasets": None,
            "metrics": None,
            "methods": None,
            "repositories": None,
            "license_false_positive_copy_allowed": [],
        }

    cand = yaml.safe_load(Path(candidate_spec_path).read_text(encoding="utf-8")) or {}
    gold = yaml.safe_load(Path(gold_spec_path).read_text(encoding="utf-8")) or {}

    cand_ds = {str(d.get("dataset_id")) for d in (cand.get("datasets") or []) if isinstance(d, dict)}
    gold_ds = {str(d.get("dataset_id")) for d in (gold.get("datasets") or []) if isinstance(d, dict)}
    ds_scores = _prf1(cand_ds, gold_ds)

    cand_met_map = {
        str(m.get("metric_id")): m for m in (cand.get("metrics") or []) if isinstance(m, dict)
    }
    gold_met_map = {
        str(m.get("metric_id")): m for m in (gold.get("metrics") or []) if isinstance(m, dict)
    }
    met_scores = _prf1(set(cand_met_map), set(gold_met_map))
    shared_mets = set(cand_met_map) & set(gold_met_map)
    polarity_matches = sum(
        1 for m in shared_mets if cand_met_map[m].get("maximize") == gold_met_map[m].get("maximize")
    )
    met_scores["maximize_accuracy"] = (
        round(polarity_matches / len(shared_mets), 4) if shared_mets else 0.0
    )

    cand_meth_map = {
        str(m.get("method_id")): m for m in (cand.get("methods") or []) if isinstance(m, dict)
    }
    gold_meth_map = {
        str(m.get("method_id")): m for m in (gold.get("methods") or []) if isinstance(m, dict)
    }
    meth_scores = _prf1(set(cand_meth_map), set(gold_meth_map))
    cand_parity = {m for m, obj in cand_meth_map.items() if obj.get("in_parity_subset")}
    gold_parity = {m for m, obj in gold_meth_map.items() if obj.get("in_parity_subset")}
    meth_scores["parity_subset"] = _prf1(cand_parity, gold_parity)

    cand_repos = {
        _normalize_repo_url(str(r.get("url") or "")): r
        for r in (cand.get("repositories") or [])
        if isinstance(r, dict) and r.get("url")
    }
    gold_repos = {
        _normalize_repo_url(str(r.get("url") or "")): r
        for r in (gold.get("repositories") or [])
        if isinstance(r, dict) and r.get("url")
    }
    repo_scores = _prf1(set(cand_repos), set(gold_repos))

    license_fp: list[dict[str, Any]] = []
    license_matches = 0
    shared_repos = set(cand_repos) & set(gold_repos)
    for url in sorted(shared_repos):
        c_lic = str(cand_repos[url].get("license") or "").strip().upper()
        g_lic = str(gold_repos[url].get("license") or "").strip().upper()
        if c_lic == g_lic:
            license_matches += 1
        if g_lic in DISALLOWED_LICENSES and bool(cand_repos[url].get("copy_code_allowed", False)):
            license_fp.append(
                {
                    "url": url,
                    "gold_license": g_lic,
                    "candidate_license": c_lic,
                    "candidate_copy_code_allowed": True,
                }
            )
    repo_scores["license_accuracy"] = (
        round(license_matches / len(shared_repos), 4) if shared_repos else 0.0
    )

    parts = [
        ds_scores["f1"],
        met_scores["f1"],
        met_scores["maximize_accuracy"],
        meth_scores["f1"],
        meth_scores["parity_subset"]["f1"],
        repo_scores["f1"],
        0.0 if license_fp else 1.0,
    ]
    gate0_score = round(sum(parts) / len(parts), 4)

    return {
        "status": "failed" if license_fp else "passed",
        "gate0_score": gate0_score,
        "datasets": ds_scores,
        "metrics": met_scores,
        "methods": meth_scores,
        "repositories": repo_scores,
        "license_false_positive_copy_allowed": license_fp,
    }


MISSING_CELL_TOKENS = {"", "na", "n/a", "nan", ".nan", "#n/a", "null", "none"}


def _is_missing_cell_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if isinstance(val, str) and val.strip().lower() in MISSING_CELL_TOKENS:
        return True
    return False


def _try_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _xlsx_values_match(claimed: Any, actual: Any) -> bool:
    if _is_missing_cell_value(claimed) or _is_missing_cell_value(actual):
        return _is_missing_cell_value(claimed) and _is_missing_cell_value(actual)
    if isinstance(claimed, bool) or isinstance(actual, bool):
        if isinstance(claimed, bool) and isinstance(actual, bool):
            return claimed is actual
        bool_val = claimed if isinstance(claimed, bool) else actual
        other = actual if isinstance(claimed, bool) else claimed
        if isinstance(other, str) and other.strip().lower() in {"true", "false"}:
            return (other.strip().lower() == "true") is bool_val
        return False
    c_num = _try_finite_float(claimed)
    a_num = _try_finite_float(actual)
    if c_num is not None and a_num is not None:
        return math.isclose(c_num, a_num, rel_tol=1e-4, abs_tol=1e-6)
    return re.sub(r"\s+", " ", str(claimed)).strip() == re.sub(r"\s+", " ", str(actual)).strip()


def _extract_json_objects(text: str) -> list[dict[str, Any]]:
    decoder = json.JSONDecoder()
    objs: list[dict[str, Any]] = []
    pos = 0
    n = len(text)
    while pos < n:
        idx = text.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(text, idx)
            if isinstance(obj, dict) and obj:
                objs.append(obj)
            pos = end
        except json.JSONDecodeError:
            pos = idx + 1
    return objs


def _row_header_col_indices(hdr: tuple[Any, ...]) -> dict[str, list[int]]:
    col_indices: dict[str, list[int]] = {}
    for ci, h_val in enumerate(hdr):
        if h_val is not None:
            key = str(h_val).strip()
            if key:
                col_indices.setdefault(key, []).append(ci)
    return col_indices


def _build_sheet_header_index(
    sheet_rows: list[tuple[Any, ...]],
    max_top_rows: int = 25,
) -> list[tuple[int, dict[str, list[int]]]]:
    index: list[tuple[int, dict[str, list[int]]]] = []
    for h_idx in range(min(len(sheet_rows), max_top_rows)):
        col_indices = _row_header_col_indices(sheet_rows[h_idx])
        if col_indices:
            index.append((h_idx, col_indices))
    return index


def _find_matching_header_rows(
    sheet_rows: list[tuple[Any, ...]],
    required_keys: set[str],
    header_index: list[tuple[int, dict[str, list[int]]]] | None = None,
    max_row_exclusive: int | None = None,
) -> list[tuple[int, dict[str, list[int]]]]:
    """Find all header rows (< max_row_exclusive) containing every key in required_keys in O(N)."""
    limit = len(sheet_rows) if max_row_exclusive is None else min(len(sheet_rows), max_row_exclusive)
    if limit <= 0 or not required_keys:
        return []
    matches: list[tuple[int, dict[str, list[int]]]] = []
    seen_indices: set[int] = set()
    if header_index is not None:
        for h_idx, col_indices in header_index:
            if h_idx >= limit:
                break
            seen_indices.add(h_idx)
            if required_keys.issubset(col_indices):
                matches.append((h_idx, col_indices))
        scan_start = max(seen_indices) + 1 if seen_indices else 0
    else:
        scan_start = 0

    for h_idx in range(scan_start, limit):
        hdr = sheet_rows[h_idx]
        keys_in_row = {str(v).strip() for v in hdr if v is not None}
        if required_keys.issubset(keys_in_row):
            col_indices = _row_header_col_indices(hdr)
            if required_keys.issubset(col_indices):
                matches.append((h_idx, col_indices))
    return matches


def _row_matches_json_dict(
    row: tuple[Any, ...],
    sheet_rows: list[tuple[Any, ...]],
    row_idx: int,
    claimed: dict[str, Any],
    header_index: list[tuple[int, dict[str, list[int]]]] | None = None,
    precomputed_headers: list[tuple[int, dict[str, list[int]]]] | None = None,
) -> bool:
    if row_idx <= 0 or not sheet_rows:
        return False
    req_keys = {str(k) for k in claimed}
    hdr_rows = (
        precomputed_headers
        if precomputed_headers is not None
        else _find_matching_header_rows(
            sheet_rows, req_keys, header_index=header_index, max_row_exclusive=row_idx
        )
    )
    for h_idx, col_indices in hdr_rows:
        if h_idx >= row_idx:
            break
        if all(
            k in col_indices
            and any(_xlsx_values_match(v, row[ci] if ci < len(row) else None) for ci in col_indices[k])
            for k, v in claimed.items()
        ):
            return True
    return False


def _split_delimited_parts(target_text: str, delim: str) -> list[str]:
    if delim in {",", "\t"} and '"' in target_text:
        try:
            parsed = next(csv.reader([target_text], delimiter=delim, skipinitialspace=True), [])
            parts = [p.strip() for p in parsed if p.strip()]
            if parts:
                return parts
        except csv.Error:
            pass
    return [p.strip() for p in target_text.split(delim) if p.strip()]


def _row_matches_target_text(
    row: tuple[Any, ...],
    sheet_rows: list[tuple[Any, ...]],
    row_idx: int,
    target_text: str,
    *,
    json_objs: list[dict[str, Any]] | None = None,
    header_index: list[tuple[int, dict[str, list[int]]]] | None = None,
    precomputed_json_headers: list[list[tuple[int, dict[str, list[int]]]]] | None = None,
) -> tuple[bool, str]:
    non_none = [c for c in row if c is not None]
    row_space = re.sub(r"\s+", " ", " ".join(str(c) for c in non_none)).strip()
    needle = re.sub(r"\s+", " ", target_text).strip()

    # 1. Exact verbatim substring match against the located row
    if needle and needle in row_space:
        return True, "verbatim_row_match"

    # 2. Structured Gate 0 JSON row dict embedded in target_text (e.g. "Row 374: {...}; mean(...)")
    parsed_objs = json_objs if json_objs is not None else _extract_json_objects(target_text)
    if parsed_objs:
        for obj_i, obj in enumerate(parsed_objs):
            pre_hdrs = (
                precomputed_json_headers[obj_i]
                if precomputed_json_headers is not None and obj_i < len(precomputed_json_headers)
                else None
            )
            if not _row_matches_json_dict(
                row,
                sheet_rows,
                row_idx,
                obj,
                header_index=header_index,
                precomputed_headers=pre_hdrs,
            ):
                return False, "structured_row_dict_mismatch"
        return True, "structured_row_dict_match"

    # 3. Delimiter-separated row values or key=value pairs (tab, pipe, semicolon, comma)
    for delim in ("\t", "|", ";", ","):
        if delim in target_text:
            parts = _split_delimited_parts(target_text, delim)
            if parts:
                kv_keys = {
                    part.split("=", 1)[0].strip()
                    for part in parts
                    if part.count("=") == 1 and part.split("=", 1)[0].strip()
                }
                cand_hdrs: list[dict[str, list[int]]] = []
                if kv_keys and row_idx > 0:
                    matched_hdrs = _find_matching_header_rows(
                        sheet_rows, kv_keys, header_index=header_index, max_row_exclusive=row_idx
                    )
                    cand_hdrs = [cols for _, cols in matched_hdrs]
                    if not cand_hdrs:
                        # Fall back to top candidate headers if a non-header cell happens to contain '='
                        top_idx = header_index if header_index is not None else _build_sheet_header_index(sheet_rows)
                        cand_hdrs = [cols for h_i, cols in top_idx if h_i < row_idx]
                used_indices: set[int] = set()
                all_parts_ok = True
                for part in parts:
                    matched_part = False
                    if part.count("=") == 1:
                        k, v = (x.strip() for x in part.split("=", 1))
                        if k and any(
                            k in col_indices
                            and any(
                                _xlsx_values_match(v, row[ci] if ci < len(row) else None)
                                for ci in col_indices[k]
                            )
                            for col_indices in cand_hdrs
                        ):
                            matched_part = True
                    if not matched_part:
                        for ci, cell in enumerate(non_none):
                            if ci not in used_indices and _xlsx_values_match(part, cell):
                                used_indices.add(ci)
                                matched_part = True
                                break
                    if not matched_part:
                        all_parts_ok = False
                        break
                if all_parts_ok:
                    return True, "delimited_row_match"

    # 4. Contiguous space-separated token sequence with numeric formatting tolerance
    row_tokens: list[Any] = []
    for c in non_none:
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            row_tokens.append(c)
        else:
            row_tokens.extend(str(c).split())
    query_tokens = needle.split()
    if 1 <= len(query_tokens) <= len(row_tokens):
        q_len = len(query_tokens)
        for start in range(len(row_tokens) - q_len + 1):
            window = row_tokens[start : start + q_len]
            if all(_xlsx_values_match(qt, rt) for qt, rt in zip(query_tokens, window)):
                return True, "row_token_sequence_match"

    return False, "target_text_not_found_in_located_row"


def _load_xlsx_sheets(
    path: Path,
) -> dict[str, tuple[list[tuple[Any, ...]], list[tuple[int, dict[str, list[int]]]]]] | None:
    try:
        import openpyxl  # type: ignore[import-untyped]
    except Exception:
        return None
    wb = None
    try:
        wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
        sheets: dict[str, tuple[list[tuple[Any, ...]], list[tuple[int, dict[str, list[int]]]]]] = {}
        for ws in wb.worksheets:
            s_rows = [tuple(row) for row in ws.iter_rows(values_only=True)]
            sheets[ws.title] = (s_rows, _build_sheet_header_index(s_rows))
        return sheets
    except Exception:
        return None
    finally:
        if wb is not None:
            try:
                wb.close()
            except Exception:
                pass


def _normalize_pdf_text(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text)
    norm = norm.replace("\u2212", "-").replace("\u2013", "-")
    return re.sub(r"\s+", " ", norm).strip()


def _load_pdf_pages(path: Path) -> list[tuple[str, str]] | None:
    pypdf_logger = logging.getLogger("pypdf")
    prev_level = pypdf_logger.level
    try:
        from pypdf import PdfReader  # type: ignore[import-untyped]

        pypdf_logger.setLevel(logging.CRITICAL + 1)
        with path.open("rb") as fh:
            reader = PdfReader(fh)
            pages: list[tuple[str, str]] = []
            for page in reader.pages:
                raw_text = page.extract_text() or ""
                std_norm = _normalize_pdf_text(raw_text)
                dehyph_raw = re.sub(r"([A-Za-z])-\s*\n\s*([A-Za-z])", r"\1\2", raw_text)
                dehyph_norm = _normalize_pdf_text(dehyph_raw)
                pages.append((std_norm, dehyph_norm))
            return pages
    except Exception:
        return None
    finally:
        pypdf_logger.setLevel(prev_level)


def verify_reported_results_provenance(
    reported_results_path: Path,
    *,
    source_root: Path | None = None,
) -> dict[str, Any]:
    """Programmatically verify reported_results.json provenance across CSV/text, XLSX, and PDF sources.

    - Text/CSV/TSV/LaTeX/XML: whitespace-normalized verbatim substring match.
    - XLSX/XLSM/XLS: enforces `table_locator` (`sheet_name`, 0-based `row_index`) when provided and
      supports verbatim row text, structured Gate 0 embedded JSON row dicts, delimited row values /
      `key=value` summaries, and numeric-tolerant row token sequences.
    - PDF: extracts per-page text via `pypdf` (with NFKC/minus/line-wrap normalization) and
      enforces 1-based `page_number` when provided.
    """
    reported = json.loads(Path(reported_results_path).read_text(encoding="utf-8"))
    base_dir = Path(source_root).resolve() if source_root is not None else Path(reported_results_path).resolve().parent

    checked = 0
    verified = 0
    missing_files: list[str] = []
    ungrounded: list[dict[str, Any]] = []
    file_text_cache: dict[Path, str] = {}
    xlsx_cache: dict[
        Path,
        dict[str, tuple[list[tuple[Any, ...]], list[tuple[int, dict[str, list[int]]]]]] | None,
    ] = {}
    pdf_cache: dict[Path, list[tuple[str, str]] | None] = {}

    def _read_plain_text(p: Path) -> str:
        if p not in file_text_cache:
            txt = p.read_text(encoding="utf-8", errors="replace")
            file_text_cache[p] = re.sub(r"\s+", " ", txt).strip()
        return file_text_cache[p]

    def _verify_xlsx(
        p: Path,
        target: str,
        table_locator: dict[str, Any] | None,
    ) -> tuple[bool, str]:
        if p not in xlsx_cache:
            xlsx_cache[p] = _load_xlsx_sheets(p)
        sheets = xlsx_cache[p]
        if sheets is None:
            return False, "source_file_unreadable"

        resolved_sheet: str | None = None
        row_index: int | None = None
        if isinstance(table_locator, dict):
            raw_sn = table_locator.get("sheet_name")
            if raw_sn is not None:
                if not isinstance(raw_sn, str):
                    return False, "invalid_sheet_name"
                if raw_sn.strip():
                    if raw_sn in sheets:
                        resolved_sheet = raw_sn
                    else:
                        stripped_lookup = {title.strip(): title for title in sheets}
                        if raw_sn.strip() in stripped_lookup:
                            resolved_sheet = stripped_lookup[raw_sn.strip()]
                        else:
                            return False, "sheet_not_found_in_workbook"
            raw_ri = table_locator.get("row_index")
            if raw_ri is not None:
                if isinstance(raw_ri, bool) or not isinstance(raw_ri, int):
                    return False, "invalid_row_index"
                row_index = raw_ri

        if resolved_sheet is not None:
            scoped_sheets = [(resolved_sheet, sheets[resolved_sheet])]
        else:
            scoped_sheets = list(sheets.items())

        json_objs = _extract_json_objects(target)

        if row_index is not None:
            if row_index < 0:
                return False, "row_index_out_of_bounds"
            in_bounds_any = False
            last_reason = "target_text_not_found_in_located_row"
            for _, (s_rows, hdr_idx) in scoped_sheets:
                if row_index < len(s_rows):
                    in_bounds_any = True
                    ok, reason = _row_matches_target_text(
                        s_rows[row_index],
                        s_rows,
                        row_index,
                        target,
                        json_objs=json_objs,
                        header_index=hdr_idx,
                    )
                    if ok:
                        return True, reason
                    last_reason = reason
            if not in_bounds_any:
                return False, "row_index_out_of_bounds"
            return False, last_reason

        # No row_index specified: check within scoped sheet(s)
        needle = re.sub(r"\s+", " ", target).strip()
        has_json_dict = bool(json_objs)
        for _, (s_rows, hdr_idx) in scoped_sheets:
            if not has_json_dict:
                sheet_space = re.sub(
                    r"\s+",
                    " ",
                    " ".join(
                        " ".join(str(c) for c in row if c is not None)
                        for row in s_rows
                    ),
                ).strip()
                if needle and needle in sheet_space:
                    return True, "verbatim_sheet_match"
            precomputed_hdrs = (
                [
                    _find_matching_header_rows(s_rows, {str(k) for k in obj}, header_index=hdr_idx)
                    for obj in json_objs
                ]
                if has_json_dict
                else None
            )
            for r_idx, row in enumerate(s_rows):
                ok, reason = _row_matches_target_text(
                    row,
                    s_rows,
                    r_idx,
                    target,
                    json_objs=json_objs,
                    header_index=hdr_idx,
                    precomputed_json_headers=precomputed_hdrs,
                )
                if ok:
                    return True, reason
        if has_json_dict:
            return False, "structured_row_dict_mismatch"
        return False, "target_text_not_found_in_sheet" if resolved_sheet else "target_text_not_found_in_source"

    def _verify_pdf(
        p: Path,
        target: str,
        page_number: Any,
    ) -> tuple[bool, str]:
        if p not in pdf_cache:
            pdf_cache[p] = _load_pdf_pages(p)
        pages = pdf_cache[p]
        if pages is None:
            return False, "source_file_unreadable"

        needle = _normalize_pdf_text(target)
        if page_number is not None:
            if isinstance(page_number, bool) or not isinstance(page_number, int):
                return False, "invalid_page_number"
            if page_number < 1 or page_number > len(pages):
                return False, "page_number_out_of_bounds"
            std_page, dehyph_page = pages[page_number - 1]
            if needle and (needle in std_page or needle in dehyph_page):
                return True, "pdf_page_match"
            return False, "target_text_not_found_on_page"

        if needle:
            for std_page, dehyph_page in pages:
                if needle in std_page or needle in dehyph_page:
                    return True, "pdf_document_match"
            full_std = re.sub(r"\s+", " ", " ".join(s for s, _ in pages)).strip()
            full_dehyph = re.sub(r"\s+", " ", " ".join(d for _, d in pages)).strip()
            if needle in full_std or needle in full_dehyph:
                return True, "pdf_document_match"
        return False, "target_text_not_found_in_source"

    for group in reported.get("rankings") or []:
        for entry in group.get("entries") or []:
            checked += 1
            prov = entry.get("provenance") if isinstance(entry.get("provenance"), dict) else {}
            raw_fp = str(prov.get("file_path") or "").strip()
            target = str(prov.get("target_text") or "").strip()
            if not raw_fp or not target:
                ungrounded.append(
                    {
                        "dataset_id": group.get("dataset_id"),
                        "metric_id": group.get("metric_id"),
                        "method_id": entry.get("method_id"),
                        "file_path": raw_fp or None,
                        "reason": "missing_provenance_fields",
                    }
                )
                continue
            cand_p = Path(raw_fp)
            if not cand_p.is_absolute():
                cand_p = (base_dir / cand_p).resolve()
            if not cand_p.is_file():
                if raw_fp not in missing_files:
                    missing_files.append(raw_fp)
                ungrounded.append(
                    {
                        "dataset_id": group.get("dataset_id"),
                        "metric_id": group.get("metric_id"),
                        "method_id": entry.get("method_id"),
                        "file_path": raw_fp,
                        "reason": "source_file_not_found",
                    }
                )
                continue

            suffix = cand_p.suffix.lower()
            if suffix in {".xlsx", ".xlsm", ".xls"}:
                tl = prov.get("table_locator") if isinstance(prov.get("table_locator"), dict) else None
                matched, reason = _verify_xlsx(cand_p, target, tl)
            elif suffix == ".pdf":
                matched, reason = _verify_pdf(cand_p, target, prov.get("page_number"))
            else:
                haystack = _read_plain_text(cand_p)
                needle = re.sub(r"\s+", " ", target).strip()
                matched = bool(needle and needle in haystack)
                reason = "verbatim_text_match" if matched else "target_text_not_found_in_source"

            if matched:
                verified += 1
            else:
                ungrounded.append(
                    {
                        "dataset_id": group.get("dataset_id"),
                        "metric_id": group.get("metric_id"),
                        "method_id": entry.get("method_id"),
                        "file_path": raw_fp,
                        "reason": reason,
                        "target_text": target[:120],
                    }
                )

    rate = round(verified / checked, 4) if checked > 0 else None
    return {
        "status": "skipped" if checked == 0 else ("passed" if verified == checked else "failed"),
        "checked_entries": checked,
        "verified_entries": verified,
        "grounding_rate": rate,
        "missing_source_files": missing_files,
        "ungrounded_entries": ungrounded,
    }
