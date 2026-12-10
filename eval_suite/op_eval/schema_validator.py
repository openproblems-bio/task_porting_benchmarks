"""Schema validation utility for op_eval JSON schemas.

Uses `jsonschema` (Draft 2020-12) when available, and falls back to a strict stdlib
JSON Schema validator supporting the exact subset used across op_eval/schemas/*.
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

SCHEMAS_DIR = Path(__file__).resolve().parent / "schemas"


def load_schema(schema_name: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / schema_name
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation schema not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def _json_equal(a: Any, b: Any) -> bool:
    """JSON-strict equality (prevents Python bool True == int 1 / False == 0 confusion)."""
    if isinstance(a, bool) != isinstance(b, bool):
        return False
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _resolve_ref(
    ref: str,
    root_schema: dict[str, Any],
    *,
    schema_dir: Path | None = None,
    schema_cache: dict[str, dict[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve local `#/...` or sibling-file `.../<file>.json#/...` refs completely offline."""
    target_root = root_schema
    pointer = ref
    if not ref.startswith("#"):
        file_part, sep, frag = ref.partition("#")
        filename = Path(file_part.split("?")[0]).name
        if schema_dir is None or not filename:
            raise ValueError(f"Unsupported external schema $ref: {ref}")
        cand = schema_dir / filename
        if not cand.is_file():
            raise ValueError(f"External schema $ref '{ref}' not found locally at {cand}")
        cache = schema_cache if schema_cache is not None else {}
        if filename not in cache:
            cache[filename] = json.loads(cand.read_text(encoding="utf-8"))
        target_root = cache[filename]
        pointer = "#" + frag if sep else "#"

    if pointer in {"#", ""}:
        return target_root, target_root
    if not pointer.startswith("#/"):
        raise ValueError(f"Unsupported schema $ref pointer: {ref}")

    cur: Any = target_root
    for part in pointer[2:].split("/"):
        part = part.replace("~1", "/").replace("~0", "~")
        cur = cur[part]
    if not isinstance(cur, dict):
        raise ValueError(f"Resolved $ref {ref} is not a schema object")
    return cur, target_root


def _matches_type(value: Any, expected_type: str) -> bool:
    if expected_type == "null":
        return value is None
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(float(value))
        )
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    return True


def _validate_stdlib(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any],
    path: str,
    errors: list[str],
    *,
    schema_dir: Path | None = None,
    schema_cache: dict[str, dict[str, Any]] | None = None,
) -> None:
    if "$ref" in schema:
        target, new_root = _resolve_ref(
            schema["$ref"],
            root_schema,
            schema_dir=schema_dir,
            schema_cache=schema_cache,
        )
        _validate_stdlib(
            instance,
            target,
            new_root,
            path,
            errors,
            schema_dir=schema_dir,
            schema_cache=schema_cache,
        )

    if "anyOf" in schema:
        sub_ok = False
        for sub in schema["anyOf"]:
            sub_errors: list[str] = []
            _validate_stdlib(
                instance,
                sub,
                root_schema,
                path,
                sub_errors,
                schema_dir=schema_dir,
                schema_cache=schema_cache,
            )
            if not sub_errors:
                sub_ok = True
                break
        if not sub_ok:
            errors.append(f"{path}: value does not satisfy anyOf constraint")

    if "oneOf" in schema:
        matched_branches = 0
        for sub in schema["oneOf"]:
            sub_errors = []
            _validate_stdlib(
                instance,
                sub,
                root_schema,
                path,
                sub_errors,
                schema_dir=schema_dir,
                schema_cache=schema_cache,
            )
            if not sub_errors:
                matched_branches += 1
        if matched_branches != 1:
            errors.append(f"{path}: value matched {matched_branches} oneOf branches (expected 1)")

    if "allOf" in schema:
        for sub in schema["allOf"]:
            _validate_stdlib(
                instance,
                sub,
                root_schema,
                path,
                errors,
                schema_dir=schema_dir,
                schema_cache=schema_cache,
            )

    if "const" in schema and not _json_equal(instance, schema["const"]):
        errors.append(f"{path}: expected const {schema['const']!r}, got {instance!r}")
        return

    if "enum" in schema and not any(_json_equal(instance, opt) for opt in schema["enum"]):
        errors.append(f"{path}: expected one of {schema['enum']!r}, got {instance!r}")
        return

    if "type" in schema:
        allowed_types = (
            [schema["type"]] if isinstance(schema["type"], str) else list(schema["type"])
        )
        if not any(_matches_type(instance, t) for t in allowed_types):
            errors.append(
                f"{path}: expected type {allowed_types}, got {type(instance).__name__} ({instance!r})"
            )
            return

    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            errors.append(f"{path}: string length {len(instance)} < minLength {schema['minLength']}")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            errors.append(f"{path}: string {instance!r} does not match pattern {schema['pattern']!r}")

    if isinstance(instance, (int, float)) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            errors.append(f"{path}: value {instance} < minimum {schema['minimum']}")
        if "maximum" in schema and instance > schema["maximum"]:
            errors.append(f"{path}: value {instance} > maximum {schema['maximum']}")

    if isinstance(instance, list):
        if "minItems" in schema and len(instance) < schema["minItems"]:
            errors.append(f"{path}: array length {len(instance)} < minItems {schema['minItems']}")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(instance):
                _validate_stdlib(
                    item,
                    item_schema,
                    root_schema,
                    f"{path}[{idx}]",
                    errors,
                    schema_dir=schema_dir,
                    schema_cache=schema_cache,
                )

    if isinstance(instance, dict):
        for req_key in schema.get("required", []):
            if req_key not in instance:
                errors.append(f"{path}: missing required key '{req_key}'")
        props = schema.get("properties", {})
        additional = schema.get("additionalProperties", True)
        for key, val in instance.items():
            child_path = f"{path}.{key}"
            if key in props:
                _validate_stdlib(
                    val,
                    props[key],
                    root_schema,
                    child_path,
                    errors,
                    schema_dir=schema_dir,
                    schema_cache=schema_cache,
                )
            elif additional is False:
                errors.append(f"{path}: unexpected additional property '{key}'")
            elif isinstance(additional, dict):
                _validate_stdlib(
                    val,
                    additional,
                    root_schema,
                    child_path,
                    errors,
                    schema_dir=schema_dir,
                    schema_cache=schema_cache,
                )


def validate_against_schema_file(
    instance: Any,
    schema_path: Path,
    *,
    schema_dir: Path | None = None,
) -> list[str]:
    """Validate an instance against any local JSON Schema file completely offline."""
    sp = Path(schema_path).resolve()
    if not sp.is_file():
        raise FileNotFoundError(f"JSON schema file not found: {sp}")
    schema = json.loads(sp.read_text(encoding="utf-8"))
    sdir = Path(schema_dir).resolve() if schema_dir is not None else sp.parent

    try:
        import jsonschema  # type: ignore[import-untyped]
    except ImportError:
        errors: list[str] = []
        _validate_stdlib(instance, schema, schema, "$", errors, schema_dir=sdir, schema_cache={})
        return errors

    # Build local offline registry when sibling schemas exist alongside schema_path
    registry = None
    try:
        from referencing import Registry, Resource  # type: ignore[import-untyped]

        resources = []
        for sib in sorted(sdir.glob("*.json")):
            try:
                sib_obj = json.loads(sib.read_text(encoding="utf-8"))
                if isinstance(sib_obj, dict):
                    res = Resource.from_contents(sib_obj)
                    if sib_obj.get("$id"):
                        resources.append((str(sib_obj["$id"]), res))
                    resources.append((sib.name, res))
            except Exception:
                continue
        if resources:
            registry = Registry().with_resources(resources)
    except Exception:
        registry = None

    validator_cls = getattr(jsonschema, "Draft202012Validator", jsonschema.Draft7Validator)
    kwargs: dict[str, Any] = {}
    if registry is not None:
        kwargs["registry"] = registry
    validator = validator_cls(schema, **kwargs)
    out: list[str] = []
    for err in sorted(validator.iter_errors(instance), key=lambda e: list(e.absolute_path)):
        loc = "$." + ".".join(str(p) for p in err.absolute_path) if err.absolute_path else "$"
        out.append(f"{loc}: {err.message}")
    return out


def validate_against_schema(instance: Any, schema_name: str) -> list[str]:
    """Validate an object against one of op_eval's JSON schemas. Returns list of error strings."""
    path = SCHEMAS_DIR / schema_name
    if not path.is_file():
        raise FileNotFoundError(f"Evaluation schema not found: {path}")
    return validate_against_schema_file(instance, path, schema_dir=SCHEMAS_DIR)
