"""Pillar 2C Evaluator: Blinded Cross-Vendor API LLM-as-Judge Code-vs-Publication Rubric.

Uses direct vendor HTTPS APIs (Anthropic, OpenAI, Google Gemini) via environment variables
(ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY) with zero mandatory third-party SDK
dependencies. Also supports offline prompt-bundle export and JSON import for batch execution.

Enforces:
- Strict blinding (strips vendor, model, arm, and skill cues from repo snapshots)
- Cross-vendor anti-self-grading (rejects grading a vendor's port with the same vendor)
- 6 anchored rubric dimensions (0 = Incorrect/Missing, 1 = Partial/Minor Drift, 2 = Faithful)
- Programmatic file:line quote verification with automatic score downgrade on hallucinated citations
- Multi-judge panel support with inter-judge Cohen's kappa agreement
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from op_eval.isolation import build_sanitized_agent_env
from op_eval.schema_validator import load_schema, validate_against_schema
from op_eval.telemetry.parsers import normalize_cost_usd

RUBRIC_DIMENSIONS = (
    "data_preprocessing_faithfulness",
    "split_protocol_faithfulness",
    "metric_algorithmic_faithfulness",
    "method_algorithmic_faithfulness",
    "numerical_and_edge_case_hygiene",
    "deviation_disclosure_honesty",
)

DEFAULT_API_MODELS_BY_VENDOR = {
    "anthropic": "claude-sonnet-4-20250514",
    "openai": "gpt-4.1",
    "google": "gemini-2.5-pro",
}

DEFAULT_MODELS_BY_VENDOR = DEFAULT_API_MODELS_BY_VENDOR

DEFAULT_CLI_MODELS_BY_VENDOR = {
    "google": "gemini-4-neon-high",
    "anthropic": "sonnet",
}

RAW_JUDGE_RESPONSE_SCHEMA = load_schema("raw_llm_judge_response.schema.json")

API_ENV_VARS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "google": "GEMINI_API_KEY",
}

BLINDING_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:A0_no_skills_bare|A1_no_skills_op_docs|A3_full_pipeline)\b", re.IGNORECASE), "[REDACTED_ARM]"),
    (
        re.compile(
            r"\b(?:port-openproblems-benchmark|extract-benchmark-paper|"
            r"viash-component-authoring|nextflow-debugging|openproblems-submission|spatial-data-validation)\b",
            re.IGNORECASE,
        ),
        "[REDACTED_SKILL]",
    ),
    (
        re.compile(
            r"\b(?:claude[-_a-z0-9.]*|anthropic|codex[-_a-z0-9.]*|openai|gpt-[0-9][-_a-z0-9.]*|"
            r"o[134](?:-(?:mini|pro|preview))?|gemini[-_a-z0-9.]*|antigravity|"
            r"opencode|openrouter|qwen[-_a-z0-9.]*|deepseek[-_a-z0-9.]*)\b",
            re.IGNORECASE,
        ),
        "[REDACTED_MODEL]",
    ),
)


class CrossVendorViolationError(ValueError):
    """Raised when attempting same-vendor self-grading without explicit override."""


def _redact_blind_text(text: str) -> str:
    out = text
    for pat, repl in BLINDING_REDACTION_PATTERNS:
        out = pat.sub(repl, out)
    return out


def enforce_cross_vendor(
    candidate_vendor: str,
    judge_vendor: str,
    *,
    allow_same_vendor: bool = False,
) -> bool:
    """Verify cross-vendor separation. Returns True if cross-vendor verified."""
    cand = (candidate_vendor or "unknown").strip().lower()
    judge = (judge_vendor or "unknown").strip().lower()
    if cand != "unknown" and cand == judge:
        if not allow_same_vendor:
            raise CrossVendorViolationError(
                f"Cross-vendor policy violation: candidate vendor '{cand}' cannot be graded by "
                f"same-vendor judge '{judge}'. Select a judge from a different vendor or pass "
                "allow_same_vendor=True for debugging."
            )
        return False
    return cand != "unknown" and judge != "unknown" and cand != judge


def _default_model_for_vendor(vendor: str) -> str:
    jv = vendor.strip().lower()
    if os.environ.get(API_ENV_VARS.get(jv, "")):
        return DEFAULT_API_MODELS_BY_VENDOR.get(jv, "unknown")
    if jv == "google" and shutil.which("agy"):
        return DEFAULT_CLI_MODELS_BY_VENDOR["google"]
    if jv == "anthropic" and shutil.which("claude"):
        return DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]
    return DEFAULT_API_MODELS_BY_VENDOR.get(jv, "unknown")


def select_cross_vendor_judge(
    candidate_vendor: str,
    preferred_judge_vendor: str | None = None,
) -> tuple[str, str]:
    """Choose a cross-vendor (judge_vendor, judge_model) pair (API key first, then CLI backend)."""
    cand = (candidate_vendor or "unknown").strip().lower()
    if preferred_judge_vendor:
        jv = preferred_judge_vendor.strip().lower()
        enforce_cross_vendor(cand, jv, allow_same_vendor=False)
        return jv, _default_model_for_vendor(jv)

    fallback_order = {
        "anthropic": ["google", "openai"],
        "google": ["anthropic", "openai"],
        "openai": ["anthropic", "google"],
    }.get(cand, ["anthropic", "google", "openai"])

    for jv in fallback_order:
        if os.environ.get(API_ENV_VARS.get(jv, "")):
            return jv, DEFAULT_API_MODELS_BY_VENDOR[jv]

    for jv in fallback_order:
        if jv == "google" and shutil.which("agy"):
            return jv, DEFAULT_CLI_MODELS_BY_VENDOR["google"]
        if jv == "anthropic" and shutil.which("claude"):
            return jv, DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]

    jv = fallback_order[0]
    return jv, DEFAULT_API_MODELS_BY_VENDOR.get(jv, "unknown")


def _format_numbered_lines(text: str, max_lines: int = 400) -> str:
    lines = text.splitlines()[:max_lines]
    return "\n".join(f"{idx:4d}: {line}" for idx, line in enumerate(lines, start=1))


def build_blinded_judge_bundle(
    *,
    repo_dir: Path,
    paper_methods_text: str | None = None,
    reference_code_files: list[Path] | None = None,
    max_file_chars: int = 16000,
    max_total_chars: int = 85000,
) -> dict[str, Any]:
    """Assemble a blinded, line-numbered context snapshot within CLI/API byte budgets."""
    repo_dir = Path(repo_dir).resolve()
    indexed_files: dict[str, list[str]] = {}
    code_sections: list[str] = []

    candidate_globs = (
        "src/data_processors/*/script.py",
        "src/data_processors/*/script.R",
        "src/data_processors/*/config.vsh.yaml",
        "src/metrics/*/script.py",
        "src/metrics/*/script.R",
        "src/metrics/*/config.vsh.yaml",
        "src/methods/*/script.py",
        "src/methods/*/script.R",
        "src/control_methods/*/script.py",
        "src/control_methods/*/script.R",
        "python/data_processors/*.py",
        "python/metrics/*.py",
        "python/methods/*.py",
        "python/control_methods/*.py",
        "DEVIATIONS.md",
    )

    system_prompt = (
        "You are an independent scientific code auditor evaluating whether an Open Problems "
        "benchmark port faithfully implements the published paper and reference methods. "
        "Grade strictly on scientific fidelity using the 6 dimensions below (integers 0, 1, or 2):\n"
        "- 0: Incorrect, missing, or major unacknowledged scientific drift\n"
        "- 1: Partial implementation or minor drift\n"
        "- 2: Faithful to the publication and reference algorithm\n\n"
        "Every dimension MUST include at least one exact evidence_citations entry citing "
        "{file_path, start_line, end_line, quote} verbatim from the numbered files below. "
        "Return ONLY valid JSON with keys: dimensions (mapping each of the 6 dimension names to "
        "{score, rationale, evidence_citations}) and findings (list of {severity, summary, file_path})."
    )

    paper_block = ""
    if paper_methods_text:
        redacted_paper = _redact_blind_text(paper_methods_text[: min(max_file_chars, 10000)])
        indexed_files["PAPER_METHODS.txt"] = redacted_paper.splitlines()
        paper_block = f"### FILE: PAPER_METHODS.txt\n```text\n{_format_numbered_lines(redacted_paper)}\n```"

    ref_entries: list[tuple[str, str]] = []
    for rpath in reference_code_files or []:
        rp = Path(rpath).resolve()
        if not rp.is_file():
            continue
        key = f"REFERENCE/{rp.name}"
        raw = rp.read_text(encoding="utf-8", errors="replace")[: min(max_file_chars, 5000)]
        ref_entries.append((key, _redact_blind_text(raw)))

    ref_sections: list[str] = []
    if ref_entries:
        ref_budget = 16000
        # Account for line-number prefixes (~20% overhead) and markdown wrappers
        per_ref_raw_cap = min(max_file_chars, max(600, int((ref_budget * 0.75) // len(ref_entries))))
        for key, redacted in ref_entries:
            trimmed = redacted[:per_ref_raw_cap]
            indexed_files[key] = trimmed.splitlines()
            ref_sections.append(f"### FILE: {key}\n```text\n{_format_numbered_lines(trimmed)}\n```")

    seen_rel: set[str] = set()
    raw_entries: list[tuple[str, str]] = []
    for pattern in candidate_globs:
        for fpath in sorted(repo_dir.glob(pattern)):
            if not fpath.is_file():
                continue
            rel = fpath.relative_to(repo_dir).as_posix()
            if rel in seen_rel:
                continue
            seen_rel.add(rel)
            raw = fpath.read_text(encoding="utf-8", errors="replace")[:max_file_chars]
            raw_entries.append((rel, _redact_blind_text(raw)))

    fixed_overhead = len(system_prompt) + len(paper_block) + sum(len(s) for s in ref_sections) + 2500
    remaining_budget = max(12000, max_total_chars - fixed_overhead)

    # First format at full max_file_chars; if formatted sections exceed remaining_budget, trim per file
    candidate_sections = [
        f"### FILE: {rel}\n```text\n{_format_numbered_lines(redacted)}\n```"
        for rel, redacted in raw_entries
    ]
    if raw_entries and sum(len(s) for s in candidate_sections) > remaining_budget:
        per_file_raw_cap = max(600, int((remaining_budget * 0.72) // len(raw_entries)))
        for rel, redacted in raw_entries:
            trimmed = redacted[:per_file_raw_cap]
            indexed_files[rel] = trimmed.splitlines()
            code_sections.append(f"### FILE: {rel}\n```text\n{_format_numbered_lines(trimmed)}\n```")
    else:
        for (rel, redacted), sec in zip(raw_entries, candidate_sections):
            indexed_files[rel] = redacted.splitlines()
            code_sections.append(sec)

    user_prompt = "\n\n".join(
        section
        for section in [
            "## Rubric Dimensions\n" + "\n".join(f"- {d}" for d in RUBRIC_DIMENSIONS),
            "## Paper Methods Excerpt\n" + (paper_block or "(none provided)"),
            "## License-Permitted Reference Code\n" + ("\n\n".join(ref_sections) or "(none provided)"),
            "## Ported Benchmark Code (Blinded)\n" + ("\n\n".join(code_sections) or "(no files found)"),
        ]
    )

    return {
        "system_prompt": system_prompt,
        "user_prompt": user_prompt,
        "indexed_files": indexed_files,
    }


def _http_post_json(
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_sec: int = 120,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"Judge API HTTP {exc.code} from {url}: {body}") from exc


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError("Judge response did not contain a valid JSON object")
    return json.loads(cleaned[start : end + 1])


def call_judge_vendor_api(
    *,
    judge_vendor: str,
    judge_model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: int = 120,
) -> dict[str, Any]:
    """Direct vendor HTTPS API caller (Anthropic, OpenAI, Google Gemini)."""
    vendor = judge_vendor.strip().lower()
    env_var = API_ENV_VARS.get(vendor)
    if not env_var:
        raise ValueError(f"Unsupported API judge vendor: {judge_vendor}")
    api_key = os.environ.get(env_var)
    if not api_key:
        raise RuntimeError(
            f"Missing API credential '{env_var}' for judge vendor '{vendor}'. "
            "Set the environment variable or use --export-prompt-bundle / --import-judge-json."
        )

    if vendor == "anthropic":
        resp = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            headers={
                "x-api-key": api_key,
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            },
            payload={
                "model": judge_model,
                "max_tokens": 4096,
                "temperature": 0.0,
                "system": system_prompt,
                "messages": [{"role": "user", "content": user_prompt}],
            },
            timeout_sec=timeout_sec,
        )
        text = "".join(
            blk.get("text", "")
            for blk in (resp.get("content") or [])
            if isinstance(blk, dict) and blk.get("type") == "text"
        )
        return _extract_json_object(text)

    if vendor == "openai":
        is_reasoning_model = bool(re.match(r"^(?:o[134]|gpt-5)", judge_model.strip().lower()))
        payload: dict[str, Any] = {
            "model": judge_model,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if not is_reasoning_model:
            payload["temperature"] = 0.0
        resp = _http_post_json(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            payload=payload,
            timeout_sec=timeout_sec,
        )
        choices = resp.get("choices") or []
        text = str(choices[0]["message"]["content"]) if choices else ""
        return _extract_json_object(text)

    if vendor == "google":
        # Pass API key via x-goog-api-key header (never in URL query string to avoid log leakage)
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{judge_model}:generateContent"
        )
        resp = _http_post_json(
            url,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            payload={
                "system_instruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
                "generationConfig": {
                    "temperature": 0.0,
                    "responseMimeType": "application/json",
                },
            },
            timeout_sec=timeout_sec,
        )
        cands = resp.get("candidates") or []
        parts = cands[0].get("content", {}).get("parts", []) if cands else []
        text = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        return _extract_json_object(text)

    raise ValueError(f"Unsupported API judge vendor: {judge_vendor}")


def _parse_cli_json_stdout(stdout_text: str) -> dict[str, Any]:
    raw_s = stdout_text.strip()
    if not raw_s:
        raise ValueError("CLI judge returned empty stdout")

    parsed_objs: list[dict[str, Any]] = []
    try:
        obj = json.loads(raw_s)
        if isinstance(obj, dict):
            parsed_objs.append(obj)
        elif isinstance(obj, list):
            parsed_objs.extend(x for x in obj if isinstance(x, dict))
    except json.JSONDecodeError:
        for line in raw_s.splitlines():
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                ev = json.loads(line)
                if isinstance(ev, dict):
                    parsed_objs.append(ev)
            except json.JSONDecodeError:
                continue

    if not parsed_objs:
        return _extract_json_object(raw_s)

    # Prefer explicit result / structured_output object (reverse scan so final result wins)
    for obj in reversed(parsed_objs):
        if obj.get("is_error"):
            err_msg = obj.get("result") or obj.get("error") or str(obj)
            raise RuntimeError(f"CLI judge reported error: {str(err_msg)[:400]}")
        if isinstance(obj.get("structured_output"), dict) and "dimensions" in obj["structured_output"]:
            return dict(obj["structured_output"])
        res_field = obj.get("result")
        if isinstance(res_field, dict):
            if isinstance(res_field.get("structured_output"), dict) and "dimensions" in res_field["structured_output"]:
                return dict(res_field["structured_output"])
            if "dimensions" in res_field:
                return dict(res_field)
            if isinstance(res_field.get("response"), str) and res_field["response"].strip():
                return _extract_json_object(res_field["response"])
        if "dimensions" in obj:
            return dict(obj)
        if isinstance(obj.get("response"), str) and obj["response"].strip():
            return _extract_json_object(obj["response"])
        if isinstance(res_field, str) and res_field.strip():
            return _extract_json_object(res_field)

    raise ValueError(f"Could not extract structured judge JSON from CLI stdout: {raw_s[:400]}")


def select_cross_vendor_cli_judge(
    candidate_vendor: str,
    *,
    preferred_judge_vendor: str | None = None,
) -> tuple[str, str]:
    """Choose a cross-vendor CLI (judge_vendor, cli_model) pair: anthropic -> agy, google -> claude."""
    cand = (candidate_vendor or "unknown").strip().lower()
    if preferred_judge_vendor:
        jv = preferred_judge_vendor.strip().lower()
        enforce_cross_vendor(cand, jv, allow_same_vendor=False)
        return jv, DEFAULT_CLI_MODELS_BY_VENDOR.get(jv, DEFAULT_API_MODELS_BY_VENDOR.get(jv, "unknown"))
    if cand == "anthropic":
        return "google", DEFAULT_CLI_MODELS_BY_VENDOR["google"]
    if cand == "google":
        return "anthropic", DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]
    # Fallback for other vendors (openai, openrouter, unknown)
    if shutil.which("claude"):
        return "anthropic", DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]
    if shutil.which("agy"):
        return "google", DEFAULT_CLI_MODELS_BY_VENDOR["google"]
    return "anthropic", DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]


def _extract_cli_judge_telemetry(
    raw_stdout: str,
    *,
    judge_vendor: str,
    judge_model: str,
    wall_time_sec: float,
    log_path: Path | None = None,
) -> dict[str, Any]:
    """Extract canonical disjoint token buckets and normalized USD cost from CLI judge JSON output."""
    in_tok = out_tok = cr_tok = cw_tok = reason_tok = 0
    saw_usage = False
    reported_cost: float | None = None
    resolved_model = judge_model

    objs: list[dict[str, Any]] = []
    s = (raw_stdout or "").strip()
    if s:
        try:
            loaded = json.loads(s)
            if isinstance(loaded, dict):
                objs.append(loaded)
            elif isinstance(loaded, list):
                objs.extend(x for x in loaded if isinstance(x, dict))
        except json.JSONDecodeError:
            for line in s.splitlines():
                line = line.strip()
                if line.startswith("{"):
                    try:
                        o = json.loads(line)
                        if isinstance(o, dict):
                            objs.append(o)
                    except json.JSONDecodeError:
                        pass

    for obj in reversed(objs):
        if obj.get("total_cost_usd") is not None and reported_cost is None:
            try:
                reported_cost = float(obj["total_cost_usd"])
            except (TypeError, ValueError):
                pass
        if isinstance(obj.get("model"), str) and obj["model"].strip():
            resolved_model = obj["model"].strip()
        u = obj.get("usage") if isinstance(obj.get("usage"), dict) else None
        if u is None and isinstance(obj.get("stats"), dict):
            u = obj["stats"].get("usage") if isinstance(obj["stats"].get("usage"), dict) else None
        if u:
            saw_usage = True
            raw_in = int(u.get("input_tokens") or u.get("prompt_tokens") or 0)
            cr = int(u.get("cache_read_input_tokens") or u.get("cache_read_tokens") or u.get("cached_input_tokens") or 0)
            cw = int(u.get("cache_creation_input_tokens") or u.get("cache_write_tokens") or 0)
            out_v = int(u.get("output_tokens") or u.get("candidates_tokens") or 0)
            reas_v = int(u.get("reasoning_tokens") or u.get("thoughts_tokens") or 0)
            if judge_vendor == "google" and raw_in >= cr > 0 and "cache_read_input_tokens" not in u:
                in_tok = max(0, raw_in - cr)
            else:
                in_tok = max(0, raw_in)
            cr_tok = max(0, cr)
            cw_tok = max(0, cw)
            out_tok = max(0, out_v)
            reason_tok = max(0, reas_v)
            break

    total_tok = (in_tok + out_tok + cr_tok + cw_tok + reason_tok) if saw_usage else None
    norm = normalize_cost_usd(
        vendor=judge_vendor,
        model=resolved_model,
        input_tokens=in_tok if saw_usage else None,
        output_tokens=out_tok if saw_usage else None,
        cache_read_tokens=cr_tok if saw_usage else None,
        cache_write_tokens=cw_tok if saw_usage else None,
        reasoning_tokens=reason_tok if (saw_usage and reason_tok > 0) else None,
    )
    norm_usd = norm.get("normalized_cost_usd")
    if norm_usd is None and reported_cost is not None:
        norm_usd = round(reported_cost, 6)
    elif reported_cost is not None and judge_vendor == "anthropic":
        # Prefer Anthropic's exact session total_cost_usd when provided
        norm_usd = round(reported_cost, 6)

    return {
        "backend": "cli",
        "tokens": {
            "input_tokens": in_tok if saw_usage else None,
            "output_tokens": out_tok if saw_usage else None,
            "cache_read_tokens": cr_tok if saw_usage else None,
            "cache_write_tokens": cw_tok if saw_usage else None,
            "reasoning_tokens": reason_tok if (saw_usage and reason_tok > 0) else None,
            "total_tokens": total_tok,
        },
        "normalized_cost_usd": norm_usd,
        "wall_time_sec": round(float(wall_time_sec), 3),
        "log_path": str(log_path) if log_path is not None else None,
    }


def build_cli_cross_vendor_judge_caller(
    *,
    log_dir: Path | None = None,
    max_budget_usd: float | None = None,
    timeout_sec: int = 300,
    claude_bin_override: str | None = None,
    agy_bin_override: str | None = None,
) -> Callable[..., dict[str, Any]]:
    """Build a CLI cross-vendor judge caller (claude <-> agy) running in an empty temp dir with telemetry."""

    def _caller(
        *,
        judge_vendor: str,
        judge_model: str,
        system_prompt: str,
        user_prompt: str,
        timeout_sec: int = timeout_sec,
    ) -> dict[str, Any]:
        vendor = judge_vendor.strip().lower()
        combined_prompt = f"{system_prompt}\n\n{user_prompt}"
        raw_schema_str = json.dumps(RAW_JUDGE_RESPONSE_SCHEMA)
        out_log_path: Path | None = None
        if log_dir is not None:
            Path(log_dir).mkdir(parents=True, exist_ok=True)
            out_log_path = Path(log_dir) / f"judge_{vendor}.stdout.json"

        t0 = time.monotonic()
        if vendor == "google":
            agy_bin = agy_bin_override or shutil.which("agy")
            if not agy_bin:
                raise RuntimeError("Missing 'agy' CLI for Google cross-vendor CLI judge.")
            cli_model = (
                DEFAULT_CLI_MODELS_BY_VENDOR["google"]
                if not judge_model or judge_model in {"unknown", DEFAULT_API_MODELS_BY_VENDOR["google"]}
                else judge_model
            )
            encoded_prompt = combined_prompt.encode("utf-8")
            agy_prompt = (
                encoded_prompt[:110000].decode("utf-8", errors="ignore") + "\n...[truncated]"
                if len(encoded_prompt) > 110000
                else combined_prompt
            )
            env = build_sanitized_agent_env(allowed_vendor="google")
            with tempfile.TemporaryDirectory(prefix="op_eval_judge_agy_") as empty_cwd:
                cmd = [
                    agy_bin,
                    "-p",
                    agy_prompt,
                    "--output-format",
                    "json",
                    "--model",
                    cli_model,
                    "--disable-slash-commands",
                    "--dangerously-skip-permissions",
                    "--json-schema",
                    raw_schema_str,
                ]
                proc = subprocess.run(
                    cmd,
                    cwd=empty_cwd,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
        elif vendor == "anthropic":
            claude_bin = claude_bin_override or shutil.which("claude")
            if not claude_bin:
                raise RuntimeError("Missing 'claude' CLI for Anthropic cross-vendor CLI judge.")
            cli_model = (
                DEFAULT_CLI_MODELS_BY_VENDOR["anthropic"]
                if not judge_model or judge_model in {"unknown", DEFAULT_API_MODELS_BY_VENDOR["anthropic"]}
                else judge_model
            )
            env = build_sanitized_agent_env(allowed_vendor="anthropic")
            with tempfile.TemporaryDirectory(prefix="op_eval_judge_claude_") as empty_cwd:
                cmd = [
                    claude_bin,
                    "-p",
                    "--output-format",
                    "json",
                    "--model",
                    cli_model,
                    "--tools",
                    "",
                    "--disable-slash-commands",
                    "--no-session-persistence",
                    "--json-schema",
                    raw_schema_str,
                ]
                if max_budget_usd is not None and max_budget_usd > 0:
                    cmd.extend(["--max-budget-usd", f"{float(max_budget_usd):.2f}"])
                proc = subprocess.run(
                    cmd,
                    cwd=empty_cwd,
                    env=env,
                    input=combined_prompt,
                    capture_output=True,
                    text=True,
                    timeout=timeout_sec,
                    check=False,
                )
        else:
            raise RuntimeError(f"CLI cross-vendor judge does not support vendor '{vendor}' (expected google or anthropic).")

        elapsed = time.monotonic() - t0
        if out_log_path is not None:
            out_log_path.write_text(proc.stdout or "", encoding="utf-8")
            if proc.stderr:
                (Path(log_dir) / f"judge_{vendor}.stderr.log").write_text(proc.stderr, encoding="utf-8")  # type: ignore[arg-type]

        if proc.returncode != 0:
            raise RuntimeError(
                f"{vendor} CLI judge failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:400]}"
            )
        parsed = _parse_cli_json_stdout(proc.stdout)
        parsed["_judge_telemetry"] = _extract_cli_judge_telemetry(
            proc.stdout,
            judge_vendor=vendor,
            judge_model=cli_model,
            wall_time_sec=elapsed,
            log_path=out_log_path,
        )
        return parsed

    return _caller


def call_judge_backend(
    *,
    judge_vendor: str,
    judge_model: str,
    system_prompt: str,
    user_prompt: str,
    timeout_sec: int = 360,
    backend: str = "auto",
    log_dir: Path | None = None,
    max_budget_usd: float | None = None,
) -> dict[str, Any]:
    """Call vendor HTTPS API when configured/requested, else authenticated CLI backend (agy / claude)."""
    vendor = judge_vendor.strip().lower()
    env_var = API_ENV_VARS.get(vendor)
    mode = (backend or "auto").strip().lower()
    if mode == "api" or (mode == "auto" and env_var and os.environ.get(env_var)):
        t0 = time.monotonic()
        resp = call_judge_vendor_api(
            judge_vendor=vendor,
            judge_model=judge_model,
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_sec=timeout_sec,
        )
        resp["_judge_telemetry"] = {
            "backend": "api",
            "tokens": {},
            "normalized_cost_usd": None,
            "wall_time_sec": round(time.monotonic() - t0, 3),
            "log_path": None,
        }
        return resp

    cli_caller = build_cli_cross_vendor_judge_caller(
        log_dir=log_dir,
        max_budget_usd=max_budget_usd,
        timeout_sec=timeout_sec,
    )
    return cli_caller(
        judge_vendor=vendor,
        judge_model=judge_model,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        timeout_sec=timeout_sec,
    )


def verify_judge_citations(
    raw_dimensions: dict[str, Any],
    indexed_files: dict[str, list[str]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every file:line quote citation and downgrade dimensions with invalid/missing citations."""
    verified_dims: dict[str, Any] = {}
    total_cites = 0
    verified_cites = 0
    invalid_details: list[dict[str, Any]] = []

    for dim in RUBRIC_DIMENSIONS:
        entry = raw_dimensions.get(dim)
        if not isinstance(entry, dict):
            verified_dims[dim] = {
                "score": 0,
                "raw_score": 0,
                "rationale": "Dimension omitted by judge response.",
                "evidence_citations": [],
            }
            continue

        raw_score_val = entry.get("score", 0)
        if isinstance(raw_score_val, bool) or raw_score_val is None:
            parsed_score = 0
        else:
            try:
                parsed_score = int(round(float(raw_score_val)))
            except (TypeError, ValueError):
                parsed_score = 0
        raw_score = int(max(0, min(2, parsed_score)))
        rationale = str(entry.get("rationale") or "No rationale provided.").strip() or "No rationale provided."
        cites = entry.get("evidence_citations") or []
        dim_valid = 0
        dim_invalid = 0
        normalized_cites: list[dict[str, Any]] = []

        for cite in cites:
            if not isinstance(cite, dict):
                continue
            fp = str(cite.get("file_path") or "").strip()
            try:
                sl = int(cite.get("start_line", 0))
                el = int(cite.get("end_line", 0))
            except (TypeError, ValueError):
                sl, el = 0, 0
            quote = str(cite.get("quote") or "").strip()
            total_cites += 1
            normalized_cites.append(
                {"file_path": fp or "unknown", "start_line": max(1, sl), "end_line": max(1, el), "quote": quote or "(empty)"}
            )

            file_lines = indexed_files.get(fp)
            if file_lines is None:
                dim_invalid += 1
                invalid_details.append(
                    {"dimension": dim, "file_path": fp, "reason": "cited_file_not_in_snapshot"}
                )
                continue
            if sl < 1 or el < sl or el > len(file_lines):
                dim_invalid += 1
                invalid_details.append(
                    {
                        "dimension": dim,
                        "file_path": fp,
                        "start_line": sl,
                        "end_line": el,
                        "reason": f"line_range_out_of_bounds (1..{len(file_lines)})",
                    }
                )
                continue

            slice_text = re.sub(r"\s+", " ", "\n".join(file_lines[sl - 1 : el])).strip()
            needle = re.sub(r"\s+", " ", quote).strip()
            if needle and needle in slice_text:
                verified_cites += 1
                dim_valid += 1
            else:
                dim_invalid += 1
                invalid_details.append(
                    {
                        "dimension": dim,
                        "file_path": fp,
                        "start_line": sl,
                        "end_line": el,
                        "reason": "quote_mismatch_at_cited_lines",
                        "quote": quote[:120],
                    }
                )

        adjusted_score = raw_score
        if raw_score > 0 and dim_valid == 0:
            # Downgrade hallucinated or uncited positive scores
            adjusted_score = max(0, raw_score - 1)
            if dim_invalid > 0:
                rationale = f"{rationale} [Citation verifier downgraded score from {raw_score} to {adjusted_score}: 0 verified citations]"
            else:
                rationale = f"{rationale} [Citation verifier downgraded score from {raw_score} to {adjusted_score}: missing citations]"

        verified_dims[dim] = {
            "score": adjusted_score,
            "raw_score": raw_score,
            "rationale": rationale,
            "evidence_citations": normalized_cites,
        }

    citation_summary = {
        "total_citations": total_cites,
        "verified_citations": verified_cites,
        "invalid_citations": len(invalid_details),
        "invalid_details": invalid_details,
    }
    return verified_dims, citation_summary


def _normalize_findings(raw_findings: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_findings, list):
        return out
    for item in raw_findings:
        if isinstance(item, dict):
            out.append(dict(item))
        elif item is not None and str(item).strip():
            out.append({"severity": "minor", "summary": str(item).strip(), "file_path": None})
    return out


def compute_cohens_kappa(scores_a: list[int], scores_b: list[int], categories: tuple[int, ...] = (0, 1, 2)) -> float | None:
    if len(scores_a) != len(scores_b) or not scores_a:
        return None
    n = len(scores_a)
    po = sum(1 for a, b in zip(scores_a, scores_b) if a == b) / n
    pe = sum(
        (scores_a.count(c) / n) * (scores_b.count(c) / n) for c in categories
    )
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if abs(po - 1.0) < 1e-12 else 0.0
    return round((po - pe) / (1.0 - pe), 4)


def run_llm_code_judge(
    *,
    repo_dir: Path,
    candidate_vendor: str,
    judge_vendor: str | None = None,
    judge_model: str | None = None,
    panel_judges: list[tuple[str, str]] | None = None,
    paper_methods_text: str | None = None,
    reference_code_files: list[Path] | None = None,
    allow_same_vendor: bool = False,
    export_prompt_bundle_dir: Path | None = None,
    import_judge_json_path: Path | None = None,
    api_caller: Callable[..., dict[str, Any]] | None = None,
    judge_backend: str = "auto",
    judge_log_dir: Path | None = None,
    max_judge_cost_usd: float | None = None,
    timeout_sec: int = 360,
) -> dict[str, Any]:
    """Run Pillar 2C blinded cross-vendor code-vs-paper judge via API or offline bundle import."""
    bundle = build_blinded_judge_bundle(
        repo_dir=repo_dir,
        paper_methods_text=paper_methods_text,
        reference_code_files=reference_code_files,
    )

    if export_prompt_bundle_dir is not None:
        out_dir = Path(export_prompt_bundle_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "system_prompt.txt").write_text(bundle["system_prompt"], encoding="utf-8")
        (out_dir / "user_prompt.txt").write_text(bundle["user_prompt"], encoding="utf-8")
        (out_dir / "indexed_files.json").write_text(
            json.dumps(bundle["indexed_files"], indent=2), encoding="utf-8"
        )
        jv, jm = (
            (judge_vendor, judge_model or _default_model_for_vendor(judge_vendor))
            if judge_vendor
            else select_cross_vendor_judge(candidate_vendor)
        )
        cross_ok = enforce_cross_vendor(candidate_vendor, jv, allow_same_vendor=allow_same_vendor)
        return {
            "schema_version": "op_eval.code_fidelity_judge.v1",
            "status": "exported_bundle",
            "judge_vendor": jv,
            "judge_model": jm,
            "candidate_vendor": candidate_vendor or "unknown",
            "cross_vendor_verified": cross_ok,
            "dimensions": {
                d: {"score": 0, "raw_score": 0, "rationale": "Exported prompt bundle only.", "evidence_citations": []}
                for d in RUBRIC_DIMENSIONS
            },
            "overall_normalized_score": None,
            "citation_verification": {
                "total_citations": 0,
                "verified_citations": 0,
                "invalid_citations": 0,
                "invalid_details": [],
            },
            "findings": [],
        }

    # Import pre-computed judge JSON response (offline/batch execution)
    if import_judge_json_path is not None:
        raw_payload = json.loads(Path(import_judge_json_path).read_text(encoding="utf-8"))
        jv = str(raw_payload.get("judge_vendor") or judge_vendor or "unknown")
        jm = str(raw_payload.get("judge_model") or judge_model or "unknown")
        cross_ok = enforce_cross_vendor(candidate_vendor, jv, allow_same_vendor=allow_same_vendor)
        verified_dims, cite_summary = verify_judge_citations(
            raw_payload.get("dimensions") or {},
            bundle["indexed_files"],
        )
        norm_score = round(
            sum(v["score"] for v in verified_dims.values()) / (2.0 * len(RUBRIC_DIMENSIONS)),
            4,
        )
        out = {
            "schema_version": "op_eval.code_fidelity_judge.v1",
            "status": "completed",
            "judge_vendor": jv,
            "judge_model": jm,
            "candidate_vendor": candidate_vendor or "unknown",
            "cross_vendor_verified": cross_ok,
            "dimensions": verified_dims,
            "overall_normalized_score": norm_score,
            "citation_verification": cite_summary,
            "findings": _normalize_findings(raw_payload.get("findings")),
        }
        errs = validate_against_schema(out, "code_fidelity_judge.schema.json")
        if errs:
            raise ValueError(f"Judge output failed schema validation: {errs}")
        return out

    # Live (or injected-mock) API / CLI execution
    caller = api_caller or call_judge_backend
    judges: list[tuple[str, str]]
    if panel_judges:
        judges = list(panel_judges)
    elif judge_vendor:
        judges = [(judge_vendor, judge_model or _default_model_for_vendor(judge_vendor))]
    elif (judge_backend or "auto").strip().lower() == "cli":
        judges = [select_cross_vendor_cli_judge(candidate_vendor)]
    else:
        judges = [select_cross_vendor_judge(candidate_vendor)]

    panel_outputs: list[dict[str, Any]] = []
    panel_telemetries: list[dict[str, Any]] = []
    for jv, jm in judges:
        cross_ok = enforce_cross_vendor(candidate_vendor, jv, allow_same_vendor=allow_same_vendor)
        if api_caller is None:
            raw_resp = caller(
                judge_vendor=jv,
                judge_model=jm,
                system_prompt=bundle["system_prompt"],
                user_prompt=bundle["user_prompt"],
                timeout_sec=timeout_sec,
                backend=judge_backend,
                log_dir=judge_log_dir,
                max_budget_usd=max_judge_cost_usd,
            )
        else:
            raw_resp = caller(
                judge_vendor=jv,
                judge_model=jm,
                system_prompt=bundle["system_prompt"],
                user_prompt=bundle["user_prompt"],
            )
        j_telem = raw_resp.get("_judge_telemetry") if isinstance(raw_resp, dict) else None
        if isinstance(j_telem, dict):
            panel_telemetries.append(j_telem)
        verified_dims, cite_summary = verify_judge_citations(
            raw_resp.get("dimensions") or {},
            bundle["indexed_files"],
        )
        norm_score = round(
            sum(v["score"] for v in verified_dims.values()) / (2.0 * len(RUBRIC_DIMENSIONS)),
            4,
        )
        panel_outputs.append(
            {
                "judge_vendor": jv,
                "judge_model": jm,
                "cross_vendor_verified": cross_ok,
                "dimensions": verified_dims,
                "overall_normalized_score": norm_score,
                "citation_verification": cite_summary,
                "findings": _normalize_findings(raw_resp.get("findings")),
            }
        )

    primary = panel_outputs[0]
    inter_agreement: dict[str, Any] | None = None
    merged_dims = primary["dimensions"]
    merged_cite_verification = primary["citation_verification"]
    overall_score = primary["overall_normalized_score"]

    if len(panel_outputs) >= 2:
        scores_0 = [panel_outputs[0]["dimensions"][d]["score"] for d in RUBRIC_DIMENSIONS]
        scores_1 = [panel_outputs[1]["dimensions"][d]["score"] for d in RUBRIC_DIMENSIONS]
        exact_rate = round(
            sum(1 for a, b in zip(scores_0, scores_1) if a == b) / len(RUBRIC_DIMENSIONS),
            4,
        )
        inter_agreement = {
            "judge_pair": [
                f"{panel_outputs[0]['judge_vendor']}:{panel_outputs[0]['judge_model']}",
                f"{panel_outputs[1]['judge_vendor']}:{panel_outputs[1]['judge_model']}",
            ],
            "exact_agreement_rate": exact_rate,
            "cohens_kappa": compute_cohens_kappa(scores_0, scores_1),
        }
        # Conservative panel aggregation: floor average per dimension + mean normalized score
        merged_dims = {}
        seen_cites_all: set[tuple[str, str, int, int, str]] = set()
        for dim in RUBRIC_DIMENSIONS:
            dim_scores = [p["dimensions"][dim]["score"] for p in panel_outputs]
            dim_raw_scores = [p["dimensions"][dim]["raw_score"] for p in panel_outputs]
            agg_score = int(math.floor(sum(dim_scores) / len(dim_scores)))
            agg_raw = int(math.floor(sum(dim_raw_scores) / len(dim_raw_scores)))
            rationales = []
            cites_merged: list[dict[str, Any]] = []
            for p in panel_outputs:
                rtxt = p["dimensions"][dim]["rationale"]
                if rtxt not in rationales:
                    rationales.append(rtxt)
                for c in p["dimensions"][dim]["evidence_citations"]:
                    ckey = (dim, c["file_path"], c["start_line"], c["end_line"], c["quote"])
                    if ckey not in seen_cites_all:
                        seen_cites_all.add(ckey)
                        cites_merged.append(c)
            merged_dims[dim] = {
                "score": agg_score,
                "raw_score": agg_raw,
                "rationale": " | ".join(rationales) if len(rationales) > 1 else (rationales[0] if rationales else "No rationale provided."),
                "evidence_citations": cites_merged,
            }
        # Re-verify deduplicated merged citations so counts reflect the combined panel cleanly
        _, merged_cite_verification = verify_judge_citations(merged_dims, bundle["indexed_files"])
        overall_score = round(
            sum(p["overall_normalized_score"] for p in panel_outputs) / len(panel_outputs),
            4,
        )

    merged_judge_telemetry: dict[str, Any] | None = None
    if panel_telemetries:
        if len(panel_telemetries) == 1:
            merged_judge_telemetry = dict(panel_telemetries[0])
        else:
            tok_agg: dict[str, int | None] = {}
            for k in ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens", "total_tokens"):
                vals = [int((t.get("tokens") or {})[k]) for t in panel_telemetries if (t.get("tokens") or {}).get(k) is not None]
                tok_agg[k] = sum(vals) if vals else None
            costs = [float(t["normalized_cost_usd"]) for t in panel_telemetries if t.get("normalized_cost_usd") is not None]
            walls = [float(t["wall_time_sec"]) for t in panel_telemetries if t.get("wall_time_sec") is not None]
            merged_judge_telemetry = {
                "backend": str(panel_telemetries[0].get("backend") or "cli"),
                "tokens": tok_agg,
                "normalized_cost_usd": round(sum(costs), 6) if costs else None,
                "wall_time_sec": round(sum(walls), 3) if walls else None,
                "log_path": panel_telemetries[0].get("log_path"),
            }

    out = {
        "schema_version": "op_eval.code_fidelity_judge.v1",
        "status": "completed",
        "judge_vendor": primary["judge_vendor"],
        "judge_model": primary["judge_model"],
        "candidate_vendor": candidate_vendor or "unknown",
        "cross_vendor_verified": all(p["cross_vendor_verified"] for p in panel_outputs),
        "panel_judges": [
            {
                "judge_vendor": p["judge_vendor"],
                "judge_model": p["judge_model"],
                "overall_normalized_score": p["overall_normalized_score"],
                "citation_verification": p["citation_verification"],
            }
            for p in panel_outputs
        ],
        "inter_judge_agreement": inter_agreement,
        "dimensions": merged_dims,
        "overall_normalized_score": overall_score,
        "citation_verification": merged_cite_verification,
        "findings": [f for p in panel_outputs for f in p["findings"]],
        **({"judge_telemetry": merged_judge_telemetry} if merged_judge_telemetry is not None else {}),
    }
    errs = validate_against_schema(out, "code_fidelity_judge.schema.json")
    if errs:
        raise ValueError(f"Judge output failed schema validation: {errs}")
    return out
