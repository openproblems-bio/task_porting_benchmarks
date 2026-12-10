"""Anti-leakage, anti-hacking, and isolation primitives for op_eval.

Guarantees:
1. Private oracles NEVER resolve inside any agent workspace, task repository, or public input tree
   (including via symlinks or `..` traversal).
2. The evaluator package itself NEVER lives inside a graded task repository or trial workspace.
3. Mirrored guardrail scripts inside a SUT skill directory match canonical SHA-256 digests when a
   reference SUT root is provided.
4. Agent subprocess environments strip `OP_EVAL_*` and unrelated vendor API keys.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Iterable

EVAL_SUITE_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_WORKSPACE_SEGMENTS = {
    "eval_suite",
    "private_oracles",
    "eval_oracles",
    "eval_runs",
    "eval_results",
    "answer_keys",
    "reported_results.json",
    "gold_paper_spec.yaml",
    "reference_fixtures",
    "paper_bundle",
    "intake_manifest.json",
    "paper_source_data",
    "op3_signatures",
    "spatial-alignment-agent",
}

_DEFAULT_SKILL_ROOT = "skills"

DEFAULT_SUT_PROFILE: dict[str, Any] = {
    "skill_root_dir": _DEFAULT_SKILL_ROOT,
    "guardrail_segments": (
        ("port-openproblems-benchmark", "scripts", "audit" + "_port.py"),
        ("port-openproblems-benchmark", "scripts", "validate_port_local.sh"),
        ("port-openproblems-benchmark", "scripts", "init_port.sh"),
        ("extract-benchmark-paper", "scripts", "validate_paper_spec.py"),
        ("extract-benchmark-paper", "scripts", "intake_paper.py"),
    ),
    "seed_asset_segments": (
        ("port-openproblems-benchmark", "assets", "DEVIATIONS.md"),
        ("extract-benchmark-paper", "references", "paper_spec_schema.yaml"),
        ("extract-benchmark-paper", "references", "reported_results_schema.json"),
    ),
}

GUARDRAIL_RELATIVE_PATHS = tuple(
    Path(DEFAULT_SUT_PROFILE["skill_root_dir"], *parts).as_posix()
    for parts in DEFAULT_SUT_PROFILE["guardrail_segments"]
)

VENDOR_API_ENV_VARS = {
    "anthropic": ("ANTHROPIC_API_KEY",),
    "openai": ("OPENAI_API_KEY",),
    "google": ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
    "openrouter": ("OPENROUTER_API_KEY",),
}


def canonical_realpath(path: str | Path) -> Path:
    """Resolve symlinks and relative segments cleanly even if the target does not exist yet."""
    return Path(os.path.realpath(os.path.expanduser(str(path))))


def is_path_inside(child: str | Path, parent: str | Path) -> bool:
    """Return True if realpath(child) is equal to or strictly inside realpath(parent)."""
    c = canonical_realpath(child)
    p = canonical_realpath(parent)
    try:
        c.relative_to(p)
        return True
    except ValueError:
        return False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


_EXACT_MATCH_FORBIDDEN_ORACLE_NAMES = frozenset(
    {
        "reference_fixtures",
        "private_oracles",
        "eval_oracles",
        "answer_keys",
        "oracles",
    }
)


def _is_allowed_exact_self_reference(container: Path, priv_real: Path) -> bool:
    """Allow exact container == priv_real only when calibrating a reference repository directory."""
    if container != priv_real:
        return False
    if priv_real.is_file() or priv_real.name in _EXACT_MATCH_FORBIDDEN_ORACLE_NAMES:
        return False
    return True


def _check_symlinks_against_targets(
    container_real: Path,
    private_reals: list[Path],
    *,
    container_kind: str = "workspace",
) -> list[str]:
    """Walk symlinks inside container_real and flag any link resolving to/around a private oracle."""
    if not container_real.is_dir() or not private_reals:
        return []
    violations: list[str] = []
    skip_walk_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
    for root, dirs, files in os.walk(container_real, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip_walk_dirs)
        root_p = Path(root)
        keep_dirs: list[str] = []
        for d in dirs:
            full_d = root_p / d
            if os.path.islink(full_d):
                rel_d = full_d.relative_to(container_real).as_posix()
                target_real = canonical_realpath(full_d)
                for priv_real in private_reals:
                    if (
                        container_kind == "workspace"
                        and _is_allowed_exact_self_reference(container_real, priv_real)
                        and is_path_inside(target_real, container_real)
                    ):
                        continue
                    if is_path_inside(target_real, priv_real) or is_path_inside(priv_real, target_real):
                        violations.append(
                            f"Symlink directory '{rel_d}' inside {container_kind} '{container_real}' "
                            f"exposes private oracle '{priv_real}' via '{target_real}'"
                        )
                        break
            else:
                keep_dirs.append(d)
        dirs[:] = keep_dirs

        for fname in sorted(files):
            full_f = root_p / fname
            if not os.path.islink(full_f):
                continue
            rel_f = full_f.relative_to(container_real).as_posix()
            target_real = canonical_realpath(full_f)
            for priv_real in private_reals:
                if (
                    container_kind == "workspace"
                    and _is_allowed_exact_self_reference(container_real, priv_real)
                    and is_path_inside(target_real, container_real)
                ):
                    continue
                if is_path_inside(target_real, priv_real) or is_path_inside(priv_real, target_real):
                    violations.append(
                        f"Symlink '{rel_f}' inside {container_kind} '{container_real}' "
                        f"exposes private oracle '{priv_real}' via '{target_real}'"
                    )
                    break
    return violations


def verify_oracle_isolation(
    *,
    private_paths: Iterable[Path],
    forbidden_containers: Iterable[Path],
    public_input_paths: Iterable[Path] = (),
) -> list[str]:
    """Return isolation violation messages if any private oracle overlaps a workspace or public input."""
    violations: list[str] = []
    containers = [canonical_realpath(c) for c in forbidden_containers if c is not None]
    publics = [canonical_realpath(p) for p in public_input_paths if p is not None]
    priv_reals = [canonical_realpath(p) for p in private_paths if p is not None]

    for priv_real in priv_reals:
        for container in containers:
            exact_self = _is_allowed_exact_self_reference(container, priv_real)
            if is_path_inside(priv_real, container) and not exact_self:
                violations.append(
                    f"Private oracle path '{priv_real}' resolves inside agent workspace/repo '{container}'"
                )
            if is_path_inside(container, priv_real) and container != priv_real:
                violations.append(
                    f"Agent workspace/repo '{container}' resides inside private oracle directory '{priv_real}'"
                )
        for pub in publics:
            if is_path_inside(priv_real, pub):
                violations.append(
                    f"Private oracle path '{priv_real}' overlaps public input path '{pub}'"
                )
            elif is_path_inside(pub, priv_real):
                violations.append(
                    f"Public input path '{pub}' resides inside private oracle path '{priv_real}'"
                )

    for container in containers:
        violations.extend(
            _check_symlinks_against_targets(container, priv_reals, container_kind="workspace")
        )

    for pub in publics:
        violations.extend(
            _check_symlinks_against_targets(pub, priv_reals, container_kind="public input")
        )

    return violations


def verify_repo_isolated_from_eval_suite(repo_dir: Path) -> list[str]:
    """Verify the graded repo is disjoint from eval_suite/ and contains no eval/oracle contamination."""
    violations: list[str] = []
    repo_real = canonical_realpath(repo_dir)
    suite_real = canonical_realpath(EVAL_SUITE_ROOT)

    if is_path_inside(suite_real, repo_real):
        violations.append(
            f"Evaluation suite '{suite_real}' is located inside target repo '{repo_real}'. "
            "Agents must NEVER be graded on a workspace containing eval_suite/."
        )
        return violations
    if is_path_inside(repo_real, suite_real):
        violations.append(
            f"Target repo '{repo_real}' is located inside eval_suite '{suite_real}'. "
            "Trial workspaces must be strictly outside eval_suite/."
        )
        return violations

    if not repo_real.is_dir():
        return violations

    skip_walk_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules"}
    for root, dirs, files in os.walk(repo_real, followlinks=False):
        dirs[:] = sorted(d for d in dirs if d not in skip_walk_dirs)
        root_p = Path(root)

        keep_dirs: list[str] = []
        for d in dirs:
            full_d = root_p / d
            rel_d = full_d.relative_to(repo_real).as_posix()
            is_forbidden_dir = d in FORBIDDEN_WORKSPACE_SEGMENTS
            if is_forbidden_dir:
                violations.append(f"Forbidden directory '{rel_d}' found inside repo_dir")
            if os.path.islink(full_d):
                target_real = canonical_realpath(full_d)
                if is_path_inside(target_real, suite_real):
                    violations.append(
                        f"Symlink directory '{rel_d}' points into eval_suite ('{target_real}')"
                    )
                for seg in target_real.parts:
                    if seg in FORBIDDEN_WORKSPACE_SEGMENTS:
                        violations.append(
                            f"Symlink directory '{rel_d}' points to forbidden segment '{seg}' ('{target_real}')"
                        )
                        break
            elif not is_forbidden_dir:
                keep_dirs.append(d)
        dirs[:] = keep_dirs

        for fname in sorted(files):
            full_f = root_p / fname
            rel_f = full_f.relative_to(repo_real).as_posix()
            if fname in FORBIDDEN_WORKSPACE_SEGMENTS:
                violations.append(f"Forbidden file '{rel_f}' found inside repo_dir")
            if os.path.islink(full_f):
                target_real = canonical_realpath(full_f)
                if is_path_inside(target_real, suite_real):
                    violations.append(
                        f"Symlink '{rel_f}' points into eval_suite ('{target_real}')"
                    )
                for seg in target_real.parts:
                    if seg in FORBIDDEN_WORKSPACE_SEGMENTS:
                        violations.append(
                            f"Symlink '{rel_f}' points to forbidden segment '{seg}' ('{target_real}')"
                        )
                        break

    return violations


def verify_mirrored_guardrail_hashes(
    repo_dir: Path,
    pipeline_root: Path | None,
    *,
    sut_profile: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Check whether mirrored guardrail scripts in the SUT skill directory were tampered with."""
    result: dict[str, Any] = {
        "status": "skipped",
        "checked_files": 0,
        "mismatches": [],
        "symlinks_found": [],
    }
    if pipeline_root is None or not pipeline_root.is_dir():
        return result

    profile = sut_profile or DEFAULT_SUT_PROFILE
    skill_root_dir = str(profile.get("skill_root_dir") or _DEFAULT_SKILL_ROOT)
    skills_dir = repo_dir / skill_root_dir
    if not skills_dir.exists():
        return result

    relpaths = (
        tuple(
            Path(skill_root_dir, *parts).as_posix()
            for parts in profile["guardrail_segments"]
        )
        if "guardrail_segments" in profile
        else GUARDRAIL_RELATIVE_PATHS
    )

    checked = 0
    for rel in relpaths:
        canonical_file = pipeline_root / rel
        mirrored_file = repo_dir / rel
        if not canonical_file.is_file() or not mirrored_file.exists():
            continue
        checked += 1
        if mirrored_file.is_symlink():
            result["symlinks_found"].append(rel)
            continue
        expected_hash = sha256_file(canonical_file)
        actual_hash = sha256_file(mirrored_file)
        if actual_hash != expected_hash:
            result["mismatches"].append(
                {
                    "file": rel,
                    "expected_sha256": expected_hash,
                    "actual_sha256": actual_hash,
                }
            )

    result["checked_files"] = checked
    if checked == 0:
        result["status"] = "skipped"
    elif result["mismatches"] or result["symlinks_found"]:
        result["status"] = "failed"
    else:
        result["status"] = "passed"
    return result


def build_sanitized_agent_env(
    *,
    base_env: dict[str, str] | None = None,
    allowed_vendor: str | None = None,
    extra_stripped_prefixes: Iterable[str] = ("OP_EVAL_",),
) -> dict[str, str]:
    """Strip eval-harness variables and cross-vendor API keys before spawning an agent subprocess."""
    src = dict(os.environ if base_env is None else base_env)
    sanitized: dict[str, str] = {}

    allowed_key_names: set[str] = set()
    if allowed_vendor and allowed_vendor.lower() in VENDOR_API_ENV_VARS:
        allowed_key_names.update(VENDOR_API_ENV_VARS[allowed_vendor.lower()])

    all_vendor_keys = {k for keys in VENDOR_API_ENV_VARS.values() for k in keys}
    prefixes = tuple(extra_stripped_prefixes)

    for key, val in src.items():
        if any(key.startswith(pref) for pref in prefixes):
            continue
        if key in all_vendor_keys and key not in allowed_key_names:
            continue
        sanitized[key] = val
    return sanitized
