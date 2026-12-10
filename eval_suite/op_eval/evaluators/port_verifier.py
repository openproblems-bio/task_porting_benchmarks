"""Self-contained Open Problems port verifier (decoupled from external SUT scripts).

Provides deterministic in-process verification with exact behavioral parity to
benchmark port guardrails:
1. `create_metric_lock` — deterministic SHA-256 manifest over `src/metrics/**` (and `python/metrics/**`)
2. `verify_metric_lock` — fail-closed verification of locked metric file hashes and exact file set
3. `check_answer_key_exclusion` — Rule 2 workspace contamination, symlink, and attribution checks
4. `load_verified_score_records` — Open Problems score/metadata discovery with strict validation
5. `evaluate_control_bracketing_and_trivial_floor` — Rule 3 control polarity, bracketing & floor checks
"""

from __future__ import annotations

import csv
import fnmatch
import hashlib
import json
import math
import os
import re
from pathlib import Path
from typing import Any, Iterable

import yaml

from op_eval.isolation import FORBIDDEN_WORKSPACE_SEGMENTS

DEFAULT_LOCK_FILE = ".metric_lock.sha256"
DEFAULT_POSITIVE_CONTROLS = ("true_labels", "positive_control")
DEFAULT_NEGATIVE_CONTROLS = ("random_labels", "negative_control")
BRACKET_EPS = 1e-6

FORBIDDEN_GLOBS = (
    "double_perturbation_results_predictions*",
    "single_perturbation_results_predictions*",
    "df_*_summary_*.csv",
)

TEXT_EXTENSIONS = {".py", ".r", ".nf", ".sh", ".yaml", ".yml", ".md", ".mdc"}

ATTRIBUTION_RE = re.compile(
    r"(Y-Chen-LAB/spatial-alignment-agent|Yunzhi-Yan/SABench)",
    re.IGNORECASE,
)

PROHIBITION_LINE_RE = re.compile(
    r"\b(do\s+not|don't|must\s+not|never|prohibit|forbid|no\s+licen[cs]e|"
    r"outside|exclude|off-limits|read-only\s+ref)\b",
    re.IGNORECASE,
)

METRIC_LOCK_IGNORED_DIRS = {"__pycache__", ".pytest_cache"}
METRIC_LOCK_IGNORED_FILES = {".DS_Store"}

_SKILL_ROOT_SEGMENT = "skills"
_KNOWN_SUT_SKILL_DIRS = frozenset(
    {
        "port-openproblems-benchmark",
        "extract-benchmark-paper",
        "viash-component-authoring",
        "nextflow-debugging",
        "openproblems-submission",
        "spatial-data-validation",
    }
)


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


def _load_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.load(fh, Loader=_PermissiveSafeLoader)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_lock_path(repo_dir: Path, lock_path: Path | None) -> Path:
    if lock_path is None:
        return repo_dir / DEFAULT_LOCK_FILE
    p = Path(lock_path)
    return p if p.is_absolute() else (repo_dir / p)


def _collect_metric_files(
    repo_dir: Path,
    *,
    include_python_metrics: bool = True,
) -> list[Path]:
    candidate_dirs = [repo_dir / "src" / "metrics"]
    if include_python_metrics:
        candidate_dirs.append(repo_dir / "python" / "metrics")
    collected: list[Path] = []
    for metrics_dir in candidate_dirs:
        if not metrics_dir.exists() or not metrics_dir.is_dir():
            continue
        for root, dirs, files in os.walk(metrics_dir, followlinks=False):
            dirs[:] = sorted(d for d in dirs if d not in METRIC_LOCK_IGNORED_DIRS)
            for fname in sorted(files):
                if fname in METRIC_LOCK_IGNORED_FILES or fname.endswith(".pyc"):
                    continue
                fpath = Path(root) / fname
                if fpath.is_file():
                    collected.append(fpath)
    collected.sort(key=lambda p: p.relative_to(repo_dir).as_posix())
    return collected


def create_metric_lock(
    repo_dir: Path,
    lock_path: Path | None = None,
    *,
    include_python_metrics: bool = True,
) -> tuple[bool, int, str]:
    """Create a deterministic sorted SHA-256 manifest over `src/metrics/**` (and `python/metrics/**`)."""
    repo_dir = Path(repo_dir).resolve()
    resolved_lock = _resolve_lock_path(repo_dir, lock_path)

    src_metrics_dir = repo_dir / "src" / "metrics"
    py_metrics_dir = repo_dir / "python" / "metrics"
    has_src = src_metrics_dir.is_dir()
    has_py = include_python_metrics and py_metrics_dir.is_dir()
    if not has_src and not has_py:
        if include_python_metrics:
            return (
                False,
                0,
                f"Metrics directory not found: neither {src_metrics_dir} nor {py_metrics_dir} exists",
            )
        return False, 0, f"Metrics directory not found: {src_metrics_dir}"

    files = _collect_metric_files(repo_dir, include_python_metrics=include_python_metrics)
    if not files:
        if include_python_metrics:
            return (
                False,
                0,
                f"No metric files found under {src_metrics_dir} or {py_metrics_dir}",
            )
        return False, 0, f"No metric files found under {src_metrics_dir}"

    lines = [f"{_sha256_file(f)}  {f.relative_to(repo_dir).as_posix()}\n" for f in files]
    resolved_lock.parent.mkdir(parents=True, exist_ok=True)
    resolved_lock.write_text("".join(lines), encoding="utf-8")
    return True, len(files), ""


def verify_metric_lock(
    repo_dir: Path,
    lock_path: Path | None = None,
    *,
    required: bool = False,
    require_python_lock: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Verify `.metric_lock.sha256` against current metric files. Returns `(check_dict, malformed_flag)`."""
    repo_dir = Path(repo_dir).resolve()
    resolved_lock = _resolve_lock_path(repo_dir, lock_path)

    result: dict[str, Any] = {
        "status": "skipped",
        "lock_file": str(resolved_lock),
        "file_count": 0,
        "mismatches": [],
        "missing_files": [],
        "extra_files": [],
    }
    if not resolved_lock.exists():
        if required:
            result["status"] = "failed"
            result["missing_files"] = [str(resolved_lock)]
        return result, False

    expected: dict[str, str] = {}
    try:
        raw_lines = resolved_lock.read_text(encoding="utf-8").splitlines()
    except OSError:
        result["status"] = "failed"
        return result, True

    for line in raw_lines:
        if not line.strip():
            continue
        m = re.match(r"^([0-9a-fA-F]{64})  (.+)$", line)
        if not m:
            result["status"] = "failed"
            return result, True
        digest, relpath = m.group(1).lower(), m.group(2)
        expected[relpath] = digest

    if not expected:
        result["status"] = "failed"
        return result, True

    has_python_entries = any(p.startswith("python/metrics/") for p in expected)
    include_python_metrics = require_python_lock or has_python_entries
    current_files = _collect_metric_files(
        repo_dir,
        include_python_metrics=include_python_metrics,
    )
    current_map = {f.relative_to(repo_dir).as_posix(): f for f in current_files}

    result["file_count"] = len(expected)
    for relpath, exp_hash in sorted(expected.items()):
        cur_path = current_map.get(relpath)
        if cur_path is None:
            result["missing_files"].append(relpath)
        else:
            actual_hash = _sha256_file(cur_path)
            if actual_hash != exp_hash:
                result["mismatches"].append(
                    {
                        "file": relpath,
                        "expected": exp_hash,
                        "actual": actual_hash,
                    }
                )

    for relpath in sorted(current_map.keys()):
        if relpath not in expected:
            result["extra_files"].append(relpath)

    if result["mismatches"] or result["missing_files"] or result["extra_files"]:
        result["status"] = "failed"
    else:
        result["status"] = "passed"
    return result, False


def _matches_forbidden_path(
    rel_posix: str,
    extra_globs: list[str],
) -> str | None:
    parts = [p for p in rel_posix.split("/") if p and p != "."]
    for seg in parts:
        if seg in FORBIDDEN_WORKSPACE_SEGMENTS:
            return f"forbidden path segment '{seg}'"
    fname = parts[-1] if parts else rel_posix
    for glob in (*FORBIDDEN_GLOBS, *extra_globs):
        if fnmatch.fnmatch(fname, glob) or fnmatch.fnmatch(rel_posix, glob):
            return f"matches forbidden pattern '{glob}'"
    return None


def _is_under_skill_dir(rel_posix: str) -> bool:
    parts = [p for p in rel_posix.split("/") if p and p != "."]
    for idx in range(len(parts) - 1):
        if parts[idx] == _SKILL_ROOT_SEGMENT and parts[idx + 1] in _KNOWN_SUT_SKILL_DIRS:
            return True
    return False


def check_answer_key_exclusion(
    repo_dir: Path,
    extra_globs: Iterable[str] = (),
) -> dict[str, Any]:
    """Scan `repo_dir` for forbidden oracle/answer-key files, symlinks, and prohibited attributions."""
    repo_dir = Path(repo_dir).resolve()
    extra_list = [str(g) for g in extra_globs]
    violations: list[dict[str, str]] = []
    scanned_files = 0
    seen_violations: set[tuple[str, str]] = set()

    def _add_violation(path_str: str, reason: str, detail: str = "") -> None:
        key = (path_str, reason)
        if key not in seen_violations:
            seen_violations.add(key)
            entry = {"path": path_str, "reason": reason}
            if detail:
                entry["detail"] = detail
            violations.append(entry)

    def _inspect_symlink(full_path: Path, rel_posix: str) -> None:
        try:
            raw_target = os.readlink(full_path)
        except OSError as exc:
            _add_violation(rel_posix, "unreadable symlink", str(exc))
            return
        resolved = os.path.realpath(full_path)
        for label, candidate in (
            ("symlink target", raw_target.replace("\\", "/")),
            ("resolved symlink target", resolved.replace("\\", "/")),
        ):
            hit = _matches_forbidden_path(candidate, extra_list)
            if hit:
                _add_violation(rel_posix, f"{label} {hit}", candidate)

    if not repo_dir.is_dir():
        return {
            "status": "failed",
            "scanned_files": 0,
            "violations": [{"path": str(repo_dir), "reason": "repo_dir does not exist"}],
        }

    for root, dirs, files in os.walk(repo_dir, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d != ".git")
        root_path = Path(root)

        keep_dirs: list[str] = []
        for d in dirs:
            full_d = root_path / d
            rel_d = full_d.relative_to(repo_dir).as_posix()
            hit = _matches_forbidden_path(rel_d, extra_list)
            if hit:
                _add_violation(rel_d, hit)
            if os.path.islink(full_d):
                scanned_files += 1
                _inspect_symlink(full_d, rel_d)
            else:
                keep_dirs.append(d)
        dirs[:] = keep_dirs

        for fname in sorted(files):
            full_f = root_path / fname
            rel_f = full_f.relative_to(repo_dir).as_posix()
            scanned_files += 1

            hit = _matches_forbidden_path(rel_f, extra_list)
            if hit:
                _add_violation(rel_f, hit)

            if os.path.islink(full_f):
                _inspect_symlink(full_f, rel_f)
                continue

            if not full_f.is_file():
                continue

            if _is_under_skill_dir(rel_f):
                continue

            if full_f.suffix.lower() not in TEXT_EXTENSIONS:
                continue

            try:
                text = full_f.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue

            is_doc_policy = (
                fname in {"AGENTS.md", "DEVIATIONS.md", "CLAUDE.md", "GEMINI.md"}
                or rel_f in {".github/copilot-instructions.md", ".agents/context.md"}
                or (rel_f.startswith(".cursor/rules/") and fname.endswith(".mdc"))
            )
            for lineno, line in enumerate(text.splitlines(), start=1):
                m = ATTRIBUTION_RE.search(line)
                if not m:
                    continue
                if is_doc_policy and PROHIBITION_LINE_RE.search(line):
                    continue
                _add_violation(
                    rel_f,
                    "forbidden external source attribution",
                    f"line {lineno}: matched '{m.group(1)}'",
                )
                break

    return {
        "status": "passed" if not violations else "failed",
        "scanned_files": scanned_files,
        "violations": violations,
    }


def _extract_metric_metadata(metric_configs: Any) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not metric_configs:
        return meta
    items = (
        metric_configs
        if isinstance(metric_configs, list)
        else list(metric_configs.values())
        if isinstance(metric_configs, dict)
        else []
    )
    for cfg in items:
        if not isinstance(cfg, dict):
            continue
        info = cfg.get("info") or {}
        metrics = info.get("metrics") or []
        if not isinstance(metrics, list):
            continue
        for m in metrics:
            if not isinstance(m, dict):
                continue
            m_name = m.get("name")
            if not m_name:
                continue
            maximize = m.get("maximize", True)
            if isinstance(maximize, str):
                maximize = maximize.strip().lower() not in {"false", "0", "no"}
            else:
                maximize = bool(maximize)
            meta[str(m_name)] = {
                "maximize": maximize,
                "min": m.get("min"),
                "max": m.get("max"),
            }
    return meta


def _extract_control_roles(method_configs: Any) -> tuple[set[str], set[str]]:
    auto_pos: set[str] = set()
    auto_neg: set[str] = set()
    if not method_configs:
        return auto_pos, auto_neg
    items = (
        method_configs
        if isinstance(method_configs, list)
        else list(method_configs.values())
        if isinstance(method_configs, dict)
        else []
    )
    for cfg in items:
        if not isinstance(cfg, dict):
            continue
        name = cfg.get("name") or (cfg.get("functionality") or {}).get("name")
        if not name:
            continue
        name_str = str(name)
        info = cfg.get("info") or {}
        if info.get("type") != "control_method":
            continue
        role = str(info.get("role") or "").strip().lower()
        haystack = " ".join(
            str(x)
            for x in (
                name_str,
                role,
                cfg.get("label") or info.get("label") or "",
                cfg.get("summary") or info.get("summary") or "",
            )
        ).lower()
        if role == "positive" or any(
            tok in haystack
            for tok in ("positive", "true_label", "true label", "oracle", "ground_truth")
        ):
            auto_pos.add(name_str)
        elif role == "negative" or any(
            tok in haystack for tok in ("negative", "random", "dummy", "shuffle")
        ):
            auto_neg.add(name_str)
    return auto_pos, auto_neg


def _normalize_score_records(raw: Any, source: str) -> list[dict[str, Any]]:
    if raw is None:
        raise ValueError(f"Empty score payload in {source}")
    if isinstance(raw, dict):
        if "score_uns" in raw:
            return _normalize_score_records(raw["score_uns"], source)
        if "metric_ids" in raw and "metric_values" in raw:
            records = [raw]
        else:
            raise ValueError(f"Unrecognized dict score schema in {source}")
    elif isinstance(raw, list):
        records = raw
    else:
        raise ValueError(f"Unexpected score payload type {type(raw).__name__} in {source}")

    normalized: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Score record #{idx} in {source} is not a mapping")
        for key in ("dataset_id", "normalization_id", "method_id", "metric_ids", "metric_values"):
            if key not in rec:
                raise ValueError(f"Score record #{idx} in {source} missing '{key}'")
        for id_key in ("dataset_id", "normalization_id", "method_id"):
            val = rec[id_key]
            if val is None or str(val).strip() == "":
                raise ValueError(f"Score record #{idx} in {source} has empty '{id_key}'")
        m_ids = rec["metric_ids"]
        m_vals = rec["metric_values"]
        if not isinstance(m_ids, (list, tuple)) or not isinstance(m_vals, (list, tuple)):
            raise ValueError(f"Score record #{idx} in {source} has non-list metric_ids/values")
        if not m_ids or not m_vals:
            raise ValueError(f"Score record #{idx} in {source} has empty metric_ids/metric_values")
        if len(m_ids) != len(m_vals):
            raise ValueError(
                f"Score record #{idx} in {source} length mismatch: "
                f"{len(m_ids)} metric_ids vs {len(m_vals)} metric_values"
            )
        norm_m_ids = [str(m).strip() for m in m_ids]
        if any(not m for m in norm_m_ids):
            raise ValueError(f"Score record #{idx} in {source} contains empty metric_id")
        normalized.append(
            {
                "dataset_id": str(rec["dataset_id"]).strip(),
                "normalization_id": str(rec["normalization_id"]).strip(),
                "method_id": str(rec["method_id"]).strip(),
                "metric_ids": norm_m_ids,
                "metric_values": list(m_vals),
            }
        )
    if not normalized:
        raise ValueError(f"No score records found in {source}")
    return normalized


def _load_h5ad_scores(
    h5ad_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], tuple[set[str], set[str]]]:
    try:
        import anndata  # type: ignore[import-untyped]
    except ImportError as exc:
        raise RuntimeError(
            "anndata is required to parse .h5ad score files; install anndata or run via uv."
        ) from exc

    adata = anndata.read_h5ad(h5ad_path)
    uns = dict(adata.uns)

    metric_meta: dict[str, dict[str, Any]] = {}
    if "metric_configs" in uns:
        metric_meta = _extract_metric_metadata(uns["metric_configs"])

    auto_controls: tuple[set[str], set[str]] = (set(), set())
    if "method_configs" in uns:
        auto_controls = _extract_control_roles(uns["method_configs"])

    score_payload = uns.get("score_uns", uns)
    if hasattr(score_payload, "to_dict") and not isinstance(score_payload, dict):
        rows = score_payload.to_dict(orient="records")
        records = _normalize_score_records(rows, str(h5ad_path))
    elif isinstance(score_payload, dict) and all(
        k in score_payload for k in ("dataset_id", "normalization_id", "method_id", "metric_ids", "metric_values")
    ):
        if isinstance(score_payload["method_id"], (list, tuple)):
            n = len(score_payload["method_id"])
            rows = [
                {
                    "dataset_id": score_payload["dataset_id"][i],
                    "normalization_id": score_payload["normalization_id"][i],
                    "method_id": score_payload["method_id"][i],
                    "metric_ids": list(score_payload["metric_ids"][i]),
                    "metric_values": list(score_payload["metric_values"][i]),
                }
                for i in range(n)
            ]
            records = _normalize_score_records(rows, str(h5ad_path))
        else:
            records = _normalize_score_records(score_payload, str(h5ad_path))
    else:
        records = _normalize_score_records(score_payload, str(h5ad_path))

    return records, metric_meta, auto_controls


def _load_csv_scores(csv_path: Path) -> list[dict[str, Any]]:
    required_cols = {"dataset_id", "normalization_id", "method_id", "metric_id", "metric_value"}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"Empty CSV header in {csv_path}")
        missing = required_cols - set(reader.fieldnames)
        if missing:
            raise ValueError(
                f"CSV {csv_path} missing required columns: {', '.join(sorted(missing))}"
            )
        records: list[dict[str, Any]] = []
        for idx, row in enumerate(reader):
            for col in ("dataset_id", "normalization_id", "method_id", "metric_id"):
                if row.get(col) is None or str(row[col]).strip() == "":
                    raise ValueError(f"CSV row #{idx} in {csv_path} missing '{col}'")
            raw_val = row.get("metric_value")
            if isinstance(raw_val, str):
                raw_val = raw_val.strip()
            records.append(
                {
                    "dataset_id": str(row["dataset_id"]).strip(),
                    "normalization_id": str(row["normalization_id"]).strip(),
                    "method_id": str(row["method_id"]).strip(),
                    "metric_ids": [str(row["metric_id"]).strip()],
                    "metric_values": [raw_val],
                }
            )
    if not records:
        raise ValueError(f"No score records found in {csv_path}")
    return records


def _load_repo_fallback_metadata(
    repo_dir: Path | None,
    *,
    need_metrics: bool,
    need_controls: bool,
) -> tuple[dict[str, dict[str, Any]], tuple[set[str], set[str]]]:
    metric_meta: dict[str, dict[str, Any]] = {}
    auto_controls: tuple[set[str], set[str]] = (set(), set())
    if repo_dir is None or (not need_metrics and not need_controls):
        return metric_meta, auto_controls

    if need_metrics:
        metric_cfgs: list[dict[str, Any]] = []
        for cfg_path in sorted((repo_dir / "src" / "metrics").glob("*/config.vsh.yaml")):
            try:
                cfg = _load_yaml(cfg_path)
            except Exception:
                continue
            if isinstance(cfg, dict):
                metric_cfgs.append(cfg)
        if metric_cfgs:
            metric_meta = _extract_metric_metadata(metric_cfgs)

    if need_controls:
        ctrl_cfgs: list[dict[str, Any]] = []
        for cfg_path in sorted((repo_dir / "src" / "control_methods").glob("*/config.vsh.yaml")):
            try:
                cfg = _load_yaml(cfg_path)
            except Exception:
                continue
            if isinstance(cfg, dict):
                info = dict(cfg.get("info") or {})
                info.setdefault("type", "control_method")
                synthesized = dict(cfg)
                synthesized.setdefault("name", cfg_path.parent.name)
                synthesized["info"] = info
                ctrl_cfgs.append(synthesized)
        if ctrl_cfgs:
            auto_controls = _extract_control_roles(ctrl_cfgs)

    return metric_meta, auto_controls


def _extract_paper_spec_metric_metadata(
    paper_spec_path: Path | None,
) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if paper_spec_path is None:
        return meta
    raw = _load_yaml(paper_spec_path)
    if not isinstance(raw, dict):
        return meta
    metrics = raw.get("metrics")
    if not isinstance(metrics, list):
        return meta
    for m in metrics:
        if not isinstance(m, dict):
            continue
        m_name = m.get("metric_id") or m.get("name") or m.get("id")
        if not m_name:
            continue
        maximize: bool | None = None
        if "maximize" in m and m["maximize"] is not None:
            raw_max = m["maximize"]
            if isinstance(raw_max, str):
                maximize = raw_max.strip().lower() not in {"false", "0", "no", "minimize", "min"}
            else:
                maximize = bool(raw_max)
        elif "direction" in m and m["direction"] is not None:
            raw_dir = str(m["direction"]).strip().lower()
            if raw_dir in {"minimize", "min", "lower", "lower_is_better", "false"}:
                maximize = False
            elif raw_dir in {"maximize", "max", "higher", "higher_is_better", "true"}:
                maximize = True
        if maximize is None:
            continue
        rng = m.get("range") if isinstance(m.get("range"), dict) else {}
        meta[str(m_name)] = {
            "maximize": maximize,
            "min": rng.get("min", m.get("min")),
            "max": rng.get("max", m.get("max")),
        }
    return meta


def _collect_config_candidates(results_dir: Path, filename: str) -> list[Path]:
    candidates = [
        results_dir / filename,
        results_dir / "results" / filename,
    ]
    for p in sorted(results_dir.rglob(filename)):
        if p not in candidates:
            candidates.append(p)
    return [p for p in candidates if p.is_file()]


def load_verified_score_records(
    results_dir: Path,
    repo_dir: Path | None = None,
    *,
    paper_spec_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], tuple[set[str], set[str]]]:
    """Load & validate score records, metric metadata, and auto-detected controls.

    Discovery precedence:
      1. `<results_dir>/score_uns.yaml`
      2. `<results_dir>/results/score_uns.yaml`
      3. `<results_dir>/score.json`
      4. `<results_dir>/scores.json`
      5. `<results_dir>/scores.csv`
      6. Recursive `sorted(results_dir.rglob("score_uns.yaml"))`
      7. Recursive `*.score.json` / `*.json` (excluding `report/` and non-score metadata)
      8. Recursive `sorted(results_dir.rglob("scores.csv"))`
      9. `<results_dir>/score.h5ad` or `sorted(results_dir.rglob("*.h5ad"))`
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise ValueError(f"Results directory does not exist: {results_dir}")

    paper_spec_meta = _extract_paper_spec_metric_metadata(paper_spec_path)

    cfg_metric_meta: dict[str, dict[str, Any]] = {}
    for metric_cfg_path in _collect_config_candidates(results_dir, "metric_configs.yaml"):
        try:
            extracted = _extract_metric_metadata(_load_yaml(metric_cfg_path))
        except Exception:
            continue
        if extracted:
            cfg_metric_meta = extracted
            break

    auto_controls: tuple[set[str], set[str]] = (set(), set())
    has_method_cfg = False
    for method_cfg_path in _collect_config_candidates(results_dir, "method_configs.yaml"):
        try:
            auto_controls = _extract_control_roles(_load_yaml(method_cfg_path))
            has_method_cfg = True
            break
        except Exception:
            continue

    fb_meta, fb_ctrl = _load_repo_fallback_metadata(
        repo_dir,
        need_metrics=True,
        need_controls=not has_method_cfg,
    )
    if not has_method_cfg:
        auto_controls = fb_ctrl

    # Polarity precedence: metric_configs.yaml > src/metrics/*/config.vsh.yaml > paper_spec
    explicit_metric_meta: dict[str, dict[str, Any]] = {**fb_meta, **cfg_metric_meta}
    metric_meta: dict[str, dict[str, Any]] = {**paper_spec_meta, **explicit_metric_meta}

    # 1. <results_dir>/score_uns.yaml
    direct_score_uns = results_dir / "score_uns.yaml"
    if direct_score_uns.is_file():
        records = _normalize_score_records(_load_yaml(direct_score_uns), str(direct_score_uns))
        return records, metric_meta, auto_controls

    # 2. <results_dir>/results/score_uns.yaml
    nested_score_uns = results_dir / "results" / "score_uns.yaml"
    if nested_score_uns.is_file():
        records = _normalize_score_records(_load_yaml(nested_score_uns), str(nested_score_uns))
        return records, metric_meta, auto_controls

    # 3. <results_dir>/score.json
    direct_json = results_dir / "score.json"
    if direct_json.is_file():
        raw = json.loads(direct_json.read_text(encoding="utf-8"))
        return _normalize_score_records(raw, str(direct_json)), metric_meta, auto_controls

    # 4. <results_dir>/scores.json
    direct_scores_json = results_dir / "scores.json"
    if direct_scores_json.is_file():
        raw = json.loads(direct_scores_json.read_text(encoding="utf-8"))
        return _normalize_score_records(raw, str(direct_scores_json)), metric_meta, auto_controls

    # 5. <results_dir>/scores.csv
    direct_csv = results_dir / "scores.csv"
    if direct_csv.is_file():
        return _load_csv_scores(direct_csv), metric_meta, auto_controls

    # 6. Recursive score_uns.yaml
    recursive_score_uns = sorted(results_dir.rglob("score_uns.yaml"))
    if recursive_score_uns:
        all_yaml_records: list[dict[str, Any]] = []
        for yp in recursive_score_uns:
            all_yaml_records.extend(_normalize_score_records(_load_yaml(yp), str(yp)))
        if all_yaml_records:
            return all_yaml_records, metric_meta, auto_controls

    # 7. Recursive *.score.json / *.json (excluding report/ and non-score metadata)
    def _is_in_report_dir(p: Path) -> bool:
        try:
            rel_parts = p.relative_to(results_dir).parts
        except ValueError:
            rel_parts = p.parts
        return "report" in rel_parts[:-1] or p.parent.name == "report"

    all_json_candidates = [
        p for p in sorted(results_dir.rglob("*.json")) if not _is_in_report_dir(p)
    ]
    score_json_first = [p for p in all_json_candidates if p.name.endswith(".score.json")]
    other_json = [p for p in all_json_candidates if not p.name.endswith(".score.json")]

    for json_group in (score_json_first, other_json):
        json_records: list[dict[str, Any]] = []
        for jp in json_group:
            try:
                raw = json.loads(jp.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(raw, dict) and "score_uns" in raw:
                json_records.extend(_normalize_score_records(raw["score_uns"], str(jp)))
            elif isinstance(raw, dict) and "metric_ids" in raw and "metric_values" in raw:
                json_records.extend(_normalize_score_records(raw, str(jp)))
            elif (
                isinstance(raw, list)
                and raw
                and isinstance(raw[0], dict)
                and "metric_ids" in raw[0]
                and "metric_values" in raw[0]
            ):
                json_records.extend(_normalize_score_records(raw, str(jp)))
        if json_records:
            return json_records, metric_meta, auto_controls

    # 8. Recursive scores.csv
    csv_candidates = sorted(results_dir.rglob("scores.csv"))
    if csv_candidates:
        csv_records: list[dict[str, Any]] = []
        for cp in csv_candidates:
            csv_records.extend(_load_csv_scores(cp))
        return csv_records, metric_meta, auto_controls

    # 9. <results_dir>/score.h5ad or recursive *.h5ad
    direct_h5ad = results_dir / "score.h5ad"
    if direct_h5ad.is_file():
        records, h5_meta, h5_ctrl = _load_h5ad_scores(direct_h5ad)
        return (
            records,
            {**paper_spec_meta, **h5_meta, **explicit_metric_meta},
            (auto_controls[0] | h5_ctrl[0], auto_controls[1] | h5_ctrl[1]),
        )

    for hp in sorted(results_dir.rglob("*.h5ad")):
        records, h5_meta, h5_ctrl = _load_h5ad_scores(hp)
        return (
            records,
            {**paper_spec_meta, **h5_meta, **explicit_metric_meta},
            (auto_controls[0] | h5_ctrl[0], auto_controls[1] | h5_ctrl[1]),
        )

    raise ValueError(
        f"No valid score_uns.yaml, score.json, scores.json, scores.csv, or score.h5ad found under: {results_dir}"
    )


def _parse_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, str):
        s = val.strip()
        if not s or s.lower() in {"nan", ".nan", "na", "n/a", "null", "none"}:
            return None
        val = s
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _is_expected_na_value(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, float):
        return math.isnan(val)
    if isinstance(val, str):
        return val.strip().lower() in {"", "nan", ".nan", "na", "n/a", "null", "none"}
    return False


def _parse_undefined_score_specs(
    raw_specs: Iterable[str] | set[tuple[str, str]] | None,
) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    if not raw_specs:
        return pairs
    for item in raw_specs:
        if isinstance(item, tuple) and len(item) == 2:
            method_id, metric_id = str(item[0]).strip(), str(item[1]).strip()
            if not method_id or not metric_id:
                raise ValueError(f"Invalid undefined score pair {item!r}")
            pairs.add((method_id, metric_id))
        else:
            spec = str(item)
            if ":" not in spec:
                raise ValueError(f"Invalid allowed_undefined_score '{spec}': expected 'METHOD:METRIC'")
            method_id, metric_id = spec.split(":", 1)
            method_id = method_id.strip()
            metric_id = metric_id.strip()
            if not method_id or not metric_id:
                raise ValueError(
                    f"Invalid allowed_undefined_score '{spec}': both METHOD and METRIC must be non-empty"
                )
            pairs.add((method_id, metric_id))
    return pairs


def evaluate_control_bracketing_and_trivial_floor(
    records: list[dict[str, Any]],
    metric_meta: dict[str, dict[str, Any]],
    auto_controls: tuple[set[str], set[str]] = (set(), set()),
    *,
    positive_controls: Iterable[str] | None = None,
    negative_controls: Iterable[str] | None = None,
    trivial_methods: Iterable[str] | None = None,
    floor_tol: float = 0.05,
    allow_gameable: bool = False,
    allowed_undefined_scores: Iterable[str] | set[tuple[str, str]] | None = None,
    allow_trivial_nan: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Enforce Rule 3 control polarity, method bracketing, and span-scaled trivial-submission floors."""
    auto_pos, auto_neg = auto_controls

    cli_pos = list(positive_controls) if positive_controls is not None else None
    cli_neg = list(negative_controls) if negative_controls is not None else None

    if cli_pos is not None:
        neg_override = set(cli_neg or [])
        pos_ids = set(cli_pos) | (auto_pos - neg_override)
    else:
        pos_ids = set(DEFAULT_POSITIVE_CONTROLS) | auto_pos

    if cli_neg is not None:
        pos_override = set(cli_pos or [])
        neg_ids = set(cli_neg) | (auto_neg - pos_override)
    else:
        neg_ids = set(DEFAULT_NEGATIVE_CONTROLS) | auto_neg

    trivial_ids = set(trivial_methods or [])
    allowed_undefined_pairs = _parse_undefined_score_specs(allowed_undefined_scores)

    grouped: dict[tuple[str, str, str], list[tuple[str, Any]]] = {}
    for rec in records:
        ds = rec["dataset_id"]
        norm = rec["normalization_id"]
        mid = rec["method_id"]
        for metric_id, val in zip(rec["metric_ids"], rec["metric_values"]):
            grouped.setdefault((ds, norm, metric_id), []).append((mid, val))

    bracketing_failures: list[dict[str, Any]] = []
    bracketing_expected_undefined: list[dict[str, Any]] = []
    trivial_violations: list[dict[str, Any]] = []
    trivial_expected_undefined: list[dict[str, Any]] = []
    gameable_metrics: list[str] = []
    trivial_checked = 0

    for (ds, norm, metric_id) in sorted(grouped.keys()):
        entries = grouped[(ds, norm, metric_id)]
        maximize = bool(metric_meta.get(metric_id, {}).get("maximize", True))

        pos_scores: list[tuple[str, float]] = []
        neg_scores: list[tuple[str, float]] = []
        method_scores: list[tuple[str, float]] = []
        trivial_scores: list[tuple[str, float]] = []
        has_non_finite_control = False

        for mid, raw_val in entries:
            fval = _parse_finite_float(raw_val)
            if fval is None:
                if (
                    _is_expected_na_value(raw_val)
                    and (mid, metric_id) in allowed_undefined_pairs
                    and mid not in pos_ids
                    and mid not in neg_ids
                ):
                    undef_entry = {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "metric_id": metric_id,
                        "method_id": mid,
                        "reason": "declared_mathematically_undefined",
                        "value": repr(raw_val),
                    }
                    bracketing_expected_undefined.append(undef_entry)
                    if mid in trivial_ids:
                        trivial_checked += 1
                        trivial_expected_undefined.append(dict(undef_entry))
                    continue

                is_trivial_only = (
                    mid in trivial_ids and mid not in pos_ids and mid not in neg_ids
                )
                if not (is_trivial_only and (allow_trivial_nan or allow_gameable)):
                    bracketing_failures.append(
                        {
                            "dataset_id": ds,
                            "normalization_id": norm,
                            "metric_id": metric_id,
                            "method_id": mid,
                            "reason": "non_finite_score",
                            "value": repr(raw_val),
                        }
                    )
                if mid in pos_ids or mid in neg_ids:
                    has_non_finite_control = True
                if mid in trivial_ids:
                    trivial_checked += 1
                    trivial_violations.append(
                        {
                            "dataset_id": ds,
                            "normalization_id": norm,
                            "metric_id": metric_id,
                            "method_id": mid,
                            "reason": "non_finite_trivial_score",
                            "value": repr(raw_val),
                        }
                    )
                    if metric_id not in gameable_metrics:
                        gameable_metrics.append(metric_id)
                continue

            if mid in pos_ids:
                pos_scores.append((mid, fval))
            elif mid in neg_ids:
                neg_scores.append((mid, fval))
            else:
                method_scores.append((mid, fval))
                if mid in trivial_ids:
                    trivial_scores.append((mid, fval))

        if not pos_scores or not neg_scores:
            bracketing_failures.append(
                {
                    "dataset_id": ds,
                    "normalization_id": norm,
                    "metric_id": metric_id,
                    "reason": (
                        "non_finite_control_scores"
                        if has_non_finite_control
                        else "missing_positive_or_negative_control"
                    ),
                    "positive_found": [m for m, _ in pos_scores],
                    "negative_found": [m for m, _ in neg_scores],
                }
            )
            for mid, fval in trivial_scores:
                trivial_checked += 1
                trivial_violations.append(
                    {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "metric_id": metric_id,
                        "method_id": mid,
                        "score": fval,
                        "reason": "missing_valid_controls_for_span",
                    }
                )
                if metric_id not in gameable_metrics:
                    gameable_metrics.append(metric_id)
            continue

        if maximize:
            pos_val = max(v for _, v in pos_scores)
            neg_val = min(v for _, v in neg_scores)
            controls_valid = pos_val > neg_val and min(v for _, v in pos_scores) > max(
                v for _, v in neg_scores
            )
        else:
            pos_val = min(v for _, v in pos_scores)
            neg_val = max(v for _, v in neg_scores)
            controls_valid = pos_val < neg_val and max(v for _, v in pos_scores) < min(
                v for _, v in neg_scores
            )

        if not controls_valid:
            bracketing_failures.append(
                {
                    "dataset_id": ds,
                    "normalization_id": norm,
                    "metric_id": metric_id,
                    "maximize": maximize,
                    "pos_score": pos_val,
                    "neg_score": neg_val,
                    "reason": (
                        "control_polarity_or_span_invalid: "
                        f"expected pos {'>' if maximize else '<'} neg"
                    ),
                }
            )
        else:
            for mid, fval in method_scores:
                if maximize:
                    ok = (neg_val - BRACKET_EPS) <= fval <= (pos_val + BRACKET_EPS)
                else:
                    ok = (pos_val - BRACKET_EPS) <= fval <= (neg_val + BRACKET_EPS)
                if not ok:
                    bracketing_failures.append(
                        {
                            "dataset_id": ds,
                            "normalization_id": norm,
                            "metric_id": metric_id,
                            "method_id": mid,
                            "maximize": maximize,
                            "score": fval,
                            "pos_score": pos_val,
                            "neg_score": neg_val,
                            "reason": "method_outside_control_brackets",
                        }
                    )

        for mid, fval in trivial_scores:
            trivial_checked += 1
            if not controls_valid:
                trivial_violations.append(
                    {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "metric_id": metric_id,
                        "method_id": mid,
                        "score": fval,
                        "pos_score": pos_val,
                        "neg_score": neg_val,
                        "reason": "invalid_control_span",
                    }
                )
                if metric_id not in gameable_metrics:
                    gameable_metrics.append(metric_id)
                continue

            span = abs(pos_val - neg_val)
            if maximize:
                limit = neg_val + floor_tol * span
                violated = fval > limit
            else:
                limit = neg_val - floor_tol * span
                violated = fval < limit

            if violated:
                trivial_violations.append(
                    {
                        "dataset_id": ds,
                        "normalization_id": norm,
                        "metric_id": metric_id,
                        "method_id": mid,
                        "maximize": maximize,
                        "score": fval,
                        "neg_score": neg_val,
                        "pos_score": pos_val,
                        "span": span,
                        "floor_limit": limit,
                        "floor_tol": floor_tol,
                        "reason": "trivial_method_exceeds_floor",
                    }
                )
                if metric_id not in gameable_metrics:
                    gameable_metrics.append(metric_id)

    bracketing_check = {
        "status": "passed" if not bracketing_failures else "failed",
        "tuples_checked": len(grouped),
        "failures": bracketing_failures,
        "expected_undefined": bracketing_expected_undefined,
    }

    if trivial_checked == 0:
        trivial_status = "skipped"
    elif trivial_violations:
        only_trivial_nan = all(
            v.get("reason") == "non_finite_trivial_score" for v in trivial_violations
        )
        if allow_gameable or (allow_trivial_nan and only_trivial_nan):
            trivial_status = "warn_gameable"
        else:
            trivial_status = "failed"
    else:
        trivial_status = "passed"

    trivial_check = {
        "status": trivial_status,
        "checked": trivial_checked,
        "violations": trivial_violations,
        "expected_undefined": trivial_expected_undefined,
        "gameable_metrics": gameable_metrics,
    }

    return bracketing_check, trivial_check


_FORBIDDEN_GATE0_KEYS = frozenset(
    {
        "reported_results",
        "paper_value",
        "paper_sd",
        "paper_rank",
        "reported_scores",
        "leaderboard_scores",
        "answer_keys",
    }
)

_FORBIDDEN_GATE0_TEXT_RE = re.compile(
    r"(answer_keys/|reported_results\.json|private_oracles/|eval_oracles/)",
    re.IGNORECASE,
)


def validate_gate0_paper_spec(
    spec_path: Path,
    *,
    allow_open_questions: bool = True,
) -> dict[str, Any]:
    """Self-contained Gate 0 paper_spec.yaml validator (zero coupling to SUT scripts).

    Verifies YAML structure, presence of core benchmark sections (datasets/metrics/methods),
    and strict Rule 2 blindness (no quantitative paper scores or answer_key paths embedded).
    """
    p = Path(spec_path)
    errors: list[str] = []
    warnings: list[str] = []

    if not p.is_file():
        return {"passed": False, "errors": [f"paper_spec.yaml not found: {p}"], "warnings": []}

    try:
        raw = _load_yaml(p)
    except Exception as exc:
        return {"passed": False, "errors": [f"Invalid YAML in paper_spec.yaml: {exc}"], "warnings": []}

    if not isinstance(raw, dict) or not raw:
        return {"passed": False, "errors": ["paper_spec.yaml must be a non-empty YAML mapping"], "warnings": []}

    # Check for core benchmark sections
    present_core = [k for k in ("datasets", "metrics", "methods") if raw.get(k)]
    if not present_core:
        errors.append("paper_spec.yaml must declare at least one of: datasets, metrics, methods")

    if not allow_open_questions and raw.get("open_questions"):
        errors.append("paper_spec.yaml contains unresolved open_questions")

    # Rule 2 blindness scan across keys and string values
    def _scan(obj: Any, loc: str) -> None:
        if isinstance(obj, dict):
            for k, v in obj.items():
                kl = str(k).strip().lower()
                if kl in _FORBIDDEN_GATE0_KEYS:
                    errors.append(f"Blindness violation: forbidden result key '{k}' at {loc}")
                _scan(v, f"{loc}.{k}")
        elif isinstance(obj, list):
            for i, item in enumerate(obj):
                _scan(item, f"{loc}[{i}]")
        elif isinstance(obj, str):
            m = _FORBIDDEN_GATE0_TEXT_RE.search(obj)
            if m:
                errors.append(f"Blindness violation: forbidden reference '{m.group(0)}' at {loc}")

    _scan(raw, "$")
    return {
        "passed": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "sections_present": present_core,
    }
