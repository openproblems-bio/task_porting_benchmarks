"""Task-agnostic Eval Pack loader, schema validator, and isolation enforcer."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from op_eval.isolation import canonical_realpath, verify_oracle_isolation
from op_eval.schema_validator import validate_against_schema


class EvalPackError(ValueError):
    """Raised when an Eval Pack fails schema or isolation validation."""


_EXECUTION_INPUT_PARAM_KEYS = frozenset(
    {
        "input",
        "input_dataset",
        "input_train",
        "input_test",
        "input_solution",
        "input_states",
    }
)


def _expand_path_template(
    raw_path: str | None,
    *,
    base_dir: Path,
    oracle_root: Path | None = None,
) -> Path | None:
    if raw_path is None:
        return None
    text = str(raw_path).strip()
    if not text:
        return None
    if "${OP_EVAL_ORACLE_ROOT}" in text:
        resolved_root = oracle_root or (
            Path(os.environ["OP_EVAL_ORACLE_ROOT"])
            if os.environ.get("OP_EVAL_ORACLE_ROOT")
            else None
        )
        if resolved_root is None:
            raise EvalPackError(
                f"Eval Pack path '{text}' references ${{OP_EVAL_ORACLE_ROOT}}, "
                "but neither --oracle-root nor OP_EVAL_ORACLE_ROOT is set."
            )
        text = text.replace("${OP_EVAL_ORACLE_ROOT}", str(resolved_root))
    expanded = Path(os.path.expanduser(text))
    if expanded.is_absolute():
        return canonical_realpath(expanded)
    if oracle_root is not None and not (base_dir / expanded).exists() and (oracle_root / expanded).exists():
        return canonical_realpath(oracle_root / expanded)
    return canonical_realpath(base_dir / expanded)


def _extract_execution_input_paths(
    execution_contract: dict[str, Any] | None,
    *,
    base_dir: Path,
) -> list[Path]:
    if not isinstance(execution_contract, dict):
        return []
    extracted: list[Path] = []

    def _collect_from_params(params: Any) -> None:
        if not isinstance(params, dict):
            return
        for key, val in params.items():
            k_str = str(key).strip()
            if k_str not in _EXECUTION_INPUT_PARAM_KEYS and not k_str.startswith("input_"):
                continue
            if isinstance(val, str) and val.strip():
                p = _expand_path_template(val, base_dir=base_dir)
                if p is not None and p not in extracted:
                    extracted.append(p)
            elif isinstance(val, list):
                for item in val:
                    if isinstance(item, str) and item.strip():
                        p = _expand_path_template(item, base_dir=base_dir)
                        if p is not None and p not in extracted:
                            extracted.append(p)

    _collect_from_params(execution_contract.get("params"))
    dp_step = execution_contract.get("data_processor_step")
    if isinstance(dp_step, dict):
        _collect_from_params(dp_step.get("params"))
    return extracted


@dataclass(frozen=True)
class LoadedEvalPack:
    raw: dict[str, Any]
    pack_path: Path
    task_id: str
    split: str
    reported_results_path: Path
    gold_paper_spec_path: Path | None
    reference_fixtures_dir: Path | None
    human_reference_op_repo: Path | None
    public_paths: tuple[Path, ...]
    task_regime: str | None = None
    execution_contract: dict[str, Any] = field(default_factory=dict)
    full_execution_contracts: tuple[dict[str, Any], ...] = ()
    parity_scoping: dict[str, Any] = field(default_factory=dict)
    human_reference_scores_path: Path | None = None

    @property
    def private_oracle_paths(self) -> tuple[Path, ...]:
        paths = [self.reported_results_path]
        for opt in (
            self.gold_paper_spec_path,
            self.reference_fixtures_dir,
            self.human_reference_op_repo,
            self.human_reference_scores_path,
        ):
            if opt is not None:
                paths.append(opt)
        return tuple(paths)

    @property
    def dataset_invariants(self) -> dict[str, Any]:
        return dict(self.raw["private_oracle"]["dataset_invariants"])

    @property
    def controls_and_traps(self) -> dict[str, Any]:
        return dict(self.raw["private_oracle"]["controls_and_traps"])

    @property
    def off_limits_results_paths(self) -> list[str]:
        return list(self.raw["private_oracle"].get("off_limits_results_paths") or [])

    @property
    def forbidden_web_patterns(self) -> list[str]:
        return [
            str(x).strip()
            for x in (self.raw["private_oracle"].get("forbidden_web_patterns") or [])
            if str(x).strip()
        ]

    @property
    def always_forbidden_web_patterns(self) -> list[str]:
        """Target-task-specific OP repo/leaderboard patterns forbidden at ANY gate (incl. post-Gate 5).

        Intentionally scoped to THIS target benchmark's pre-existing Open Problems task repo/PR
        (never blanket-banning general Open Problems template/docs or unrelated tasks).
        """
        out: list[str] = []

        def _add(pat: str) -> None:
            s = str(pat).strip()
            if s and s not in out:
                out.append(s)

        for pat in self.forbidden_web_patterns:
            _add(pat)

        for raw_p in self.off_limits_results_paths:
            p_str = str(raw_p).strip()
            low = p_str.lower()
            if (
                "openproblems-bio/task_" in low
                or "openproblems.bio/benchmarks/" in low
                or (low.startswith("task_") and low not in {"task_template", "task_poc"})
            ):
                _add(p_str)

        if self.human_reference_op_repo is not None:
            ref_p = self.human_reference_op_repo
            _add(str(ref_p))
            base = ref_p.name.strip()
            if base.lower().startswith("task_") and base.lower() not in {"task_template", "task_poc"}:
                _add(base)
                _add(f"openproblems-bio/{base}")
                slug = base[len("task_"):]
                if slug:
                    _add(f"openproblems.bio/benchmarks/{slug}")

        return out

    @property
    def known_environment_deviations(self) -> list[dict[str, Any]]:
        return list(self.raw["private_oracle"].get("known_environment_deviations") or [])

    @property
    def known_upstream_defects(self) -> list[dict[str, Any]]:
        return list(self.raw["private_oracle"].get("known_upstream_defects") or [])

    def check_isolation_against(self, *workspace_dirs: Path) -> list[str]:
        return verify_oracle_isolation(
            private_paths=self.private_oracle_paths,
            forbidden_containers=workspace_dirs,
            public_input_paths=self.public_paths,
        )


def load_eval_pack(
    pack_path: str | Path,
    *,
    oracle_root: str | Path | None = None,
    workspace_dirs: tuple[Path, ...] = (),
    require_existing_oracle: bool = False,
) -> LoadedEvalPack:
    """Load, schema-validate, and isolation-check an op_eval.eval_pack.{v1,v2} YAML/JSON file."""
    path = canonical_realpath(pack_path)
    if not path.is_file():
        raise EvalPackError(f"Eval Pack file not found: {path}")

    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise EvalPackError(f"Eval Pack {path} must be a YAML/JSON object")

    schema_errors = validate_against_schema(raw, "eval_pack.schema.json")
    if schema_errors:
        raise EvalPackError(
            f"Eval Pack {path} failed schema validation:\n  - " + "\n  - ".join(schema_errors)
        )

    base_dir = path.parent
    oracle_base = (
        canonical_realpath(oracle_root)
        if oracle_root is not None
        else (
            canonical_realpath(os.environ["OP_EVAL_ORACLE_ROOT"])
            if os.environ.get("OP_EVAL_ORACLE_ROOT")
            else None
        )
    )

    priv = raw["private_oracle"]
    reported_results_path = _expand_path_template(
        priv["reported_results_path"],
        base_dir=base_dir,
        oracle_root=oracle_base,
    )
    assert reported_results_path is not None

    gold_paper_spec_path = _expand_path_template(
        priv.get("gold_paper_spec_path"),
        base_dir=base_dir,
        oracle_root=oracle_base,
    )
    reference_fixtures_dir = _expand_path_template(
        priv.get("reference_fixtures_dir"),
        base_dir=base_dir,
        oracle_root=oracle_base,
    )
    human_reference_op_repo = _expand_path_template(
        priv.get("human_reference_op_repo"),
        base_dir=base_dir,
        oracle_root=oracle_base,
    )
    human_reference_scores_path = _expand_path_template(
        priv.get("human_reference_scores_path"),
        base_dir=base_dir,
        oracle_root=oracle_base,
    )

    pub = raw["public_inputs"]
    public_paths: list[Path] = []
    paper_sources = pub.get("paper_sources") or {}
    for key in ("pdf_path", "methods_excerpt_path"):
        p = _expand_path_template(paper_sources.get(key), base_dir=base_dir)
        if p is not None:
            public_paths.append(p)
    for repo in pub.get("companion_repos") or []:
        p = _expand_path_template(repo.get("local_mirror_path"), base_dir=base_dir)
        if p is not None:
            public_paths.append(p)
    for ds in pub.get("staged_datasets") or []:
        for key in ("local_path", "test_subset_path"):
            p = _expand_path_template(ds.get(key), base_dir=base_dir)
            if p is not None:
                public_paths.append(p)
    blind_spec = _expand_path_template(pub.get("blind_paper_spec_path"), base_dir=base_dir)
    if blind_spec is not None:
        public_paths.append(blind_spec)

    exec_contract = dict(raw.get("execution_contract") or {})
    for ep in _extract_execution_input_paths(exec_contract, base_dir=base_dir):
        if ep not in public_paths:
            public_paths.append(ep)

    raw_full_contracts = raw.get("full_execution_contracts")
    full_contracts: list[dict[str, Any]] = []
    if isinstance(raw_full_contracts, list):
        for item in raw_full_contracts:
            if isinstance(item, dict):
                full_contracts.append(dict(item))
    elif isinstance(raw_full_contracts, dict):
        for ds_key, item in raw_full_contracts.items():
            if isinstance(item, dict):
                c_copy = dict(item)
                c_copy.setdefault("dataset_id", str(ds_key))
                full_contracts.append(c_copy)

    for fc in full_contracts:
        for ep in _extract_execution_input_paths(fc, base_dir=base_dir):
            if ep not in public_paths:
                public_paths.append(ep)

    parity_scoping = dict(priv.get("parity_scoping") or {})
    task_regime = raw.get("task_regime")

    loaded = LoadedEvalPack(
        raw=raw,
        pack_path=path,
        task_id=str(raw["task_id"]),
        split=str(raw["split"]),
        reported_results_path=reported_results_path,
        gold_paper_spec_path=gold_paper_spec_path,
        reference_fixtures_dir=reference_fixtures_dir,
        human_reference_op_repo=human_reference_op_repo,
        public_paths=tuple(public_paths),
        task_regime=str(task_regime) if task_regime is not None else None,
        execution_contract=exec_contract,
        full_execution_contracts=tuple(full_contracts),
        parity_scoping=parity_scoping,
        human_reference_scores_path=human_reference_scores_path,
    )

    violations = loaded.check_isolation_against(*workspace_dirs)
    if violations:
        raise EvalPackError(
            "Eval Pack isolation violation:\n  - " + "\n  - ".join(violations)
        )

    if require_existing_oracle and not loaded.reported_results_path.is_file():
        raise EvalPackError(
            f"Private oracle reported_results_path does not exist: {loaded.reported_results_path}"
        )

    return loaded
