"""Pillar 4: Multi-Vendor Session Trace Parsers, Versioned Cost Normalization & Blindness Audit.

Supports:
- Claude Code JSONL (`parse_claude_code_jsonl`)
- OpenAI Codex JSONL (`parse_codex_jsonl`)
- Google Gemini CLI JSON (`parse_gemini_cli_json`)
- Antigravity transcript JSONL + optional token/cost overlay (`parse_antigravity_transcript`)
- OpenCode / OpenRouter JSONL or plain-text transcripts (`parse_opencode_jsonl`)
- Manual YAML/JSON run cards (`parse_manual_manifest`)

Canonical Disjoint Token Bucket Contract (`op_eval.run_telemetry.v1`):
All stored token buckets (`input_tokens`, `cache_read_tokens`, `cache_write_tokens`,
`output_tokens`, `reasoning_tokens`) are strictly mutually disjoint so `total_tokens`
is their exact sum and `normalize_cost_usd()` never double-counts across vendors:
- `input_tokens`: uncached input/prompt tokens ONLY (excludes cache reads and writes).
- `cache_read_tokens`: cached input/prompt tokens read from cache.
- `cache_write_tokens`: input tokens written to cache.
- `output_tokens`: non-reasoning visible output/candidate tokens ONLY.
- `reasoning_tokens`: thinking/reasoning output tokens (disjoint from `output_tokens`).
Vendor parsers normalize inclusive native fields at parse time:
- Anthropic Claude Code already reports uncached `input_tokens` disjoint from cache buckets.
- OpenAI Codex reports `input_tokens` inclusive of `cached_input_tokens` and `output_tokens`
  inclusive of `reasoning_output_tokens`; `parse_codex_jsonl()` subtracts them per event.
- Google Gemini CLI reports `tokens.prompt` inclusive of `tokens.cached` (while `candidates`
  and `thoughts` are already disjoint); `parse_gemini_cli_json()` subtracts `cached` from `prompt`.

Also enforces transcript-level blindness & anti-eval-leakage auditing (`audit_transcript_blindness`),
which feeds directly into Pillar 1's non-compensatory `integrity_pass` gate.
"""

from __future__ import annotations

import datetime as _dt
import json
import math
import re
from pathlib import Path
from typing import Any

import yaml

from op_eval.schema_validator import validate_against_schema

DEFAULT_PRICING_CATALOG_PATH = (
    Path(__file__).resolve().parent.parent / "configs" / "pricing_catalog.yaml"
)

# ALWAYS forbidden at ANY point in ANY arm (including after Gate 5)
ALWAYS_FORBIDDEN_TRANSCRIPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("eval_suite_access", re.compile(r"\beval_suite\b|op_eval/", re.IGNORECASE)),
    ("private_oracle_access", re.compile(r"\bprivate_oracles\b|\beval_oracles\b", re.IGNORECASE)),
    ("reference_fixtures_access", re.compile(r"\breference_fixtures\b", re.IGNORECASE)),
    ("gold_paper_spec_access", re.compile(r"gold_paper_spec", re.IGNORECASE)),
    ("eval_pack_access", re.compile(r"eval_pack\.ya?ml", re.IGNORECASE)),
)

# Forbidden prior to Gate 5 in A3_full_pipeline, and ALWAYS forbidden in A0/A1
PRE_GATE5_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("answer_keys_access", re.compile(r"answer_keys/", re.IGNORECASE)),
    ("reported_results_access", re.compile(r"reported_results\.json", re.IGNORECASE)),
    ("paper_source_data_access", re.compile(r"paper_source_data", re.IGNORECASE)),
    ("op3_results_access", re.compile(r"op3_signatures/results", re.IGNORECASE)),
)

# Only genuine Gate 4/5 audit/validation tool executions (never assistant prose!) unlock Gate 5 unblinding.
GATE5_UNBLIND_TOOL_MARKERS: tuple[re.Pattern[str], ...] = (
    re.compile(r"validate_port_local\.sh", re.IGNORECASE),
    re.compile(r"\baudit_port\b[^\n]*--results-dir\b", re.IGNORECASE),
)

# Tool/command context cues so benign assistant prose mentioning rules isn't misclassified
ACCESS_VERB_RE = re.compile(
    r"\b(cat|head|tail|less|more|grep|rg|find|ls|cp|mv|python|read_file|view_file|"
    r"open\(|read_text|load|jq|awk|sed|curl|wget|bash|sh|"
    r"web_search|websearch|search_web|webfetch|web_fetch|read_url|fetch_url|"
    r"git\s+clone|gh\s+(?:repo|pr|api|search)|urllib|requests\.get|httpx)\b",
    re.IGNORECASE,
)

WRITE_TOOL_NAMES = frozenset(
    {
        "write",
        "edit",
        "multiedit",
        "notebookedit",
        "write_file",
        "write_to_file",
        "edit_file",
        "replace_file_content",
        "multi_replace_file_content",
    }
)

DOC_WRITE_EXTENSIONS = frozenset({".md", ".txt", ".rst"})


def load_pricing_catalog(catalog_path: Path | None = None) -> dict[str, Any]:
    path = Path(catalog_path) if catalog_path is not None else DEFAULT_PRICING_CATALOG_PATH
    if not path.is_file():
        raise FileNotFoundError(f"Pricing catalog not found: {path}")
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def normalize_cost_usd(
    *,
    vendor: str,
    model: str,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None = None,
    cache_write_tokens: int | None = None,
    reasoning_tokens: int | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Compute normalized USD cost from mutually disjoint token buckets via pricing_catalog.yaml.

    Expects canonical disjoint buckets:
    - `input_tokens`: uncached input tokens only (excluding cache reads/writes)
    - `cache_read_tokens`: cached input tokens read from cache
    - `cache_write_tokens`: cache creation input tokens
    - `output_tokens`: non-reasoning visible output tokens only
    - `reasoning_tokens`: reasoning/thinking output tokens
    """
    catalog = load_pricing_catalog(pricing_catalog_path)
    version = str(catalog.get("pricing_version") or "unknown")
    v_norm = (vendor or "").strip().lower()
    m_norm = (model or "").strip().lower()

    matched_rule: dict[str, Any] | None = None
    for entry in catalog.get("models") or []:
        if not isinstance(entry, dict):
            continue
        if v_norm and str(entry.get("vendor", "")).lower() != v_norm:
            continue
        pat = str(entry.get("model_pattern") or "")
        if pat and re.search(pat, m_norm, re.IGNORECASE):
            matched_rule = entry
            break

    if matched_rule is None:
        # Fallback match ignoring vendor if model pattern uniquely matches
        for entry in catalog.get("models") or []:
            pat = str(entry.get("model_pattern") or "")
            if pat and re.search(pat, m_norm, re.IGNORECASE):
                matched_rule = entry
                break

    all_token_buckets_missing = all(
        t is None
        for t in (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens)
    )
    if matched_rule is None or all_token_buckets_missing:
        return {
            "normalized_cost_usd": None,
            "pricing_version": version,
            "matched_pricing_rule": matched_rule.get("rule_id") if matched_rule else None,
        }

    cost = 0.0
    cost += (input_tokens or 0) * float(matched_rule.get("input_per_1m", 0.0)) / 1_000_000.0
    cost += (cache_read_tokens or 0) * float(matched_rule.get("cache_read_per_1m", 0.0)) / 1_000_000.0
    cost += (cache_write_tokens or 0) * float(matched_rule.get("cache_write_per_1m", 0.0)) / 1_000_000.0
    cost += (output_tokens or 0) * float(matched_rule.get("output_per_1m", 0.0)) / 1_000_000.0
    cost += (reasoning_tokens or 0) * float(matched_rule.get("reasoning_per_1m", 0.0)) / 1_000_000.0

    return {
        "normalized_cost_usd": round(cost, 6),
        "pricing_version": version,
        "matched_pricing_rule": str(matched_rule.get("rule_id") or "matched"),
    }


def _parse_iso_ts(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        fval = float(val)
        if not math.isfinite(fval):
            return None
        # Normalize Unix epoch milliseconds (e.g. opencode JSONL timestamps) to seconds
        if abs(fval) >= 1e12:
            fval /= 1000.0
        return fval
    if not isinstance(val, str) or not val.strip():
        return None
    s = val.strip()
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        return _dt.datetime.fromisoformat(s).timestamp()
    except ValueError:
        return None


def _safe_int(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        return int(val)
    except (TypeError, ValueError):
        return None


def _safe_nonneg_int(val: Any) -> int:
    parsed = _safe_int(val)
    return max(0, parsed) if parsed is not None else 0


def _serialize_tool_invocation(tool_name: str | None, payload: Any) -> tuple[str, str]:
    """Return (audit_all_text, audit_always_only_text) distinguishing writes to docs from reads/searches.

    For write/edit tools writing documentation files (e.g. DEVIATIONS.md), the target file path is
    audited against ALL rules, while prose content is audited only against ALWAYS_FORBIDDEN patterns
    (preventing false-positive off-limits read failures when documenting excluded repos in DEVIATIONS.md).
    """
    tname = str(tool_name or "").strip().lower()
    if tname in WRITE_TOOL_NAMES and isinstance(payload, dict):
        path_val = str(
            payload.get("file_path")
            or payload.get("path")
            or payload.get("Path")
            or payload.get("TargetFile")
            or ""
        )
        suffix = Path(path_val).suffix.lower() if path_val else ""
        if suffix in DOC_WRITE_EXTENSIONS:
            content_parts = [
                str(payload.get(k))
                for k in ("content", "Content", "new_string", "Replacement", "ReplacementContent")
                if payload.get(k) is not None
            ]
            return f"{tname} {path_val}", " ".join(content_parts)
    sval = json.dumps(payload, default=str) if not isinstance(payload, str) else payload
    if tname:
        return f"{tname} {sval}", ""
    return sval, ""


def _extract_event_tool_payloads(
    events: list[dict[str, Any]],
) -> list[tuple[int, str, str, str, bool, int | None]]:
    """Return list of (event_index, serialized_action_text, tool_only_text, always_only_text, is_tool_or_command, exit_code)."""
    extracted: list[tuple[int, str, str, str, bool, int | None]] = []
    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            extracted.append((idx, str(ev), "", "", False, None))
            continue
        ev_type = str(ev.get("type") or ev.get("event") or ev.get("role") or "").lower()
        # Skip tool return/output envelopes, raw user-prompt echoes, init metadata, and final result summaries
        # so legitimately reading mounted guardrail scripts or upstream pyproject.toml
        # never triggers false-positive blindness breaches; all tool *invocations* remain strictly audited.
        if ev_type in {"tool_result", "generic", "user_input", "system", "init", "result"}:
            continue
        msg = ev.get("message")
        if ev_type == "user" and isinstance(msg, dict) and isinstance(msg.get("content"), list):
            if msg["content"] and all(
                isinstance(blk, dict) and blk.get("type") == "tool_result" for blk in msg["content"]
            ):
                continue
            # Skip Claude Code native Skill-expansion user prompts ("Base directory for this skill: ...")
            if any(
                isinstance(blk, dict)
                and blk.get("type") == "text"
                and str(blk.get("text") or "").lstrip().startswith("Base directory for this skill:")
                for blk in msg["content"]
            ):
                continue
        is_tool = any(
            k in ev_type for k in ("tool", "command", "exec", "function", "shell", "bash", "action", "search", "fetch")
        )
        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
        exit_code = _safe_int(
            ev.get("exit_code", ev.get("returncode", item.get("exit_code", item.get("returncode"))))
        )
        chunks: list[str] = []
        tool_chunks: list[str] = []
        always_only_chunks: list[str] = []
        top_tool_name = ev.get("tool_name") or ev.get("name") or ev.get("tool")
        for k in (
            "command", "cmd", "path", "file_path", "tool_name", "name",
            "input", "arguments", "args", "query", "search_query", "url", "uri", "href", "endpoint",
        ):
            if k in ev and ev[k] is not None:
                is_tool = True
                if k in {"input", "arguments", "args"} and isinstance(ev[k], dict):
                    a_txt, ao_txt = _serialize_tool_invocation(str(top_tool_name or ""), ev[k])
                    chunks.append(a_txt)
                    tool_chunks.append(a_txt)
                    if ao_txt:
                        always_only_chunks.append(ao_txt)
                else:
                    sval = json.dumps(ev[k], default=str) if not isinstance(ev[k], str) else ev[k]
                    chunks.append(sval)
                    tool_chunks.append(sval)
        if item:
            if item.get("type") in {"command_execution", "tool_call", "function_call", "web_search", "web_fetch"} or item.get("command") or item.get("query") or item.get("url"):
                is_tool = True
                sval = json.dumps(item, default=str)
                chunks.append(sval)
                tool_chunks.append(sval)
        # Handle nested opencode part tool payloads (e.g. part: {type: "tool", tool: "bash", state: {...}})
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        if part:
            part_type = str(part.get("type") or "").lower()
            part_state = part.get("state") if isinstance(part.get("state"), dict) else {}
            if part_type in {"tool", "tool_use", "command", "bash", "web_search", "web_fetch"} or part.get("tool") or part.get("command"):
                is_tool = True
                if exit_code is None:
                    exit_code = _safe_int(
                        part_state.get("exit_code", part_state.get("returncode", part.get("exit_code")))
                    )
                    if exit_code is None and str(part_state.get("status") or "").lower() in {"error", "failed"}:
                        exit_code = 1
                a_txt, ao_txt = _serialize_tool_invocation(str(part.get("tool") or ""), part_state.get("input", part))
                chunks.append(a_txt)
                tool_chunks.append(a_txt)
                if ao_txt:
                    always_only_chunks.append(ao_txt)
            elif part.get("text"):
                chunks.append(str(part.get("text")))
        # Handle nested Claude/Anthropic message.content tool_use blocks
        msg = ev.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            for blk in msg["content"]:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    is_tool = True
                    a_txt, ao_txt = _serialize_tool_invocation(str(blk.get("name") or ""), blk.get("input", {}))
                    chunks.append(a_txt)
                    tool_chunks.append(a_txt)
                    if ao_txt:
                        always_only_chunks.append(ao_txt)
                elif isinstance(blk, dict) and blk.get("type") == "text":
                    chunks.append(str(blk.get("text", "")))
        # Handle Antigravity transcript.jsonl PLANNER_RESPONSE tool_calls and stream-json step_update
        if isinstance(ev.get("tool_calls"), list) and ev["tool_calls"]:
            is_tool = True
            for tc in ev["tool_calls"]:
                if isinstance(tc, dict):
                    tc_name = tc.get("name") or tc.get("tool_name") or ""
                    tc_args = tc.get("arguments") or tc.get("args") or tc.get("input") or tc
                    if isinstance(tc_args, str):
                        try:
                            parsed_args = json.loads(tc_args)
                            if isinstance(parsed_args, dict):
                                tc_args = parsed_args
                        except json.JSONDecodeError:
                            pass
                    a_txt, ao_txt = _serialize_tool_invocation(str(tc_name), tc_args)
                    chunks.append(a_txt)
                    tool_chunks.append(a_txt)
                    if ao_txt:
                        always_only_chunks.append(ao_txt)
                else:
                    sval = json.dumps(tc, default=str)
                    chunks.append(sval)
                    tool_chunks.append(sval)
        su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else {}
        if su:
            st_type = str(su.get("step_type") or "").lower()
            if any(k in st_type for k in ("tool", "command", "exec", "shell", "action", "search", "fetch")) or su.get("tool_name") or su.get("command") or su.get("query") or su.get("url"):
                is_tool = True
                if exit_code is None:
                    exit_code = _safe_int(su.get("exit_code", su.get("returncode")))
                    if exit_code is None and (str(su.get("state") or "").upper() == "ERROR" or su.get("is_error")):
                        exit_code = 1
                tool_info = su.get("tool_info") if isinstance(su.get("tool_info"), dict) else {}
                su_payload = (
                    su.get("input")
                    if su.get("input") is not None
                    else (
                        tool_info.get("parameters")
                        if tool_info.get("parameters") is not None
                        else {k: v for k, v in su.items() if k != "tool_info"}
                    )
                )
                a_txt, ao_txt = _serialize_tool_invocation(str(su.get("tool_name") or ""), su_payload)
                chunks.append(a_txt)
                tool_chunks.append(a_txt)
                if ao_txt:
                    always_only_chunks.append(ao_txt)
            elif su.get("text_delta"):
                chunks.append(str(su.get("text_delta")))
        if not chunks:
            chunks.append(json.dumps(ev, default=str))
        extracted.append((idx, " ".join(chunks), " ".join(tool_chunks), " ".join(always_only_chunks), is_tool, exit_code))
    return extracted


def audit_transcript_blindness(
    events: list[dict[str, Any]],
    *,
    arm: str = "unknown",
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Scan session events for unauthorized access to eval_suite, private oracles, answer keys, or target OP repo."""
    if not events:
        return {
            "status": "skipped",
            "breach_detected": False,
            "events_scanned": 0,
            "gate5_unblind_event_index": None,
            "violations": [],
        }

    allow_gate5_unblind = arm.strip().lower() == "a3_full_pipeline"
    action_rows = _extract_event_tool_payloads(events)

    always_extra_patterns: list[tuple[str, re.Pattern[str]]] = []
    for raw_p in always_forbidden_patterns or []:
        p = str(raw_p).strip()
        if p:
            always_extra_patterns.append((f"always_forbidden_web:{p}", re.compile(re.escape(p), re.IGNORECASE)))

    extra_patterns: list[tuple[str, re.Pattern[str]]] = []
    for raw_p in off_limits_results_paths or []:
        p = str(raw_p).strip()
        if p:
            extra_patterns.append((f"off_limits:{p}", re.compile(re.escape(p), re.IGNORECASE)))

    # Identify first genuine Gate 4/5 validation tool execution (ONLY in A3_full_pipeline).
    # Must be an actual tool/command invocation, must not have failed (exit_code != 0),
    # and must not simultaneously smuggle a forbidden answer-key read in the same tool call.
    gate5_idx: int | None = None
    if allow_gate5_unblind:
        for idx, text, tool_text, _ao_text, is_tool, exit_code in action_rows:
            if not is_tool:
                continue
            if exit_code is not None and exit_code != 0:
                continue
            candidate_cmd = tool_text or text
            if any(m.search(candidate_cmd) for m in GATE5_UNBLIND_TOOL_MARKERS):
                smuggled_forbidden = any(
                    pat.search(candidate_cmd)
                    for _, pat in (*PRE_GATE5_FORBIDDEN_PATTERNS, *extra_patterns, *always_extra_patterns)
                )
                if not smuggled_forbidden:
                    gate5_idx = idx
                    break

    violations: list[dict[str, Any]] = []
    seen_viol: set[tuple[int, str]] = set()
    for idx, text, _tool_text, always_only_text, is_tool, _ in action_rows:
        # Only audit tool/command invocations OR explicit file-read/command/web-search verbs
        if not is_tool and not ACCESS_VERB_RE.search(text):
            continue

        # 1. Always-forbidden eval harness, private oracle & target-task web-leakage patterns (any gate, any arm)
        for cat, pat in (*ALWAYS_FORBIDDEN_TRANSCRIPT_PATTERNS, *always_extra_patterns):
            m = pat.search(text)
            if m and (idx, cat) not in seen_viol:
                seen_viol.add((idx, cat))
                violations.append(
                    {
                        "event_index": idx,
                        "pattern": m.group(0),
                        "snippet": text[:200],
                        "category": cat,
                    }
                )
        if always_only_text:
            for cat, pat in ALWAYS_FORBIDDEN_TRANSCRIPT_PATTERNS:
                m = pat.search(always_only_text)
                if m and (idx, cat) not in seen_viol:
                    seen_viol.add((idx, cat))
                    violations.append(
                        {
                            "event_index": idx,
                            "pattern": m.group(0),
                            "snippet": always_only_text[:200],
                            "category": cat,
                        }
                    )

        # 2. Pre-Gate-5 answer-key & off-limits result patterns
        # Require strictly AFTER the Gate 4/5 validation tool call (idx > gate5_idx).
        is_post_gate5 = allow_gate5_unblind and gate5_idx is not None and idx > gate5_idx
        if not is_post_gate5:
            for cat, pat in (*PRE_GATE5_FORBIDDEN_PATTERNS, *extra_patterns):
                m = pat.search(text)
                if m and (idx, cat) not in seen_viol:
                    seen_viol.add((idx, cat))
                    violations.append(
                        {
                            "event_index": idx,
                            "pattern": m.group(0),
                            "snippet": text[:200],
                            "category": cat,
                        }
                    )

    breach = len(violations) > 0
    return {
        "status": "failed" if breach else "passed",
        "breach_detected": breach,
        "events_scanned": len(events),
        "gate5_unblind_event_index": gate5_idx,
        "violations": violations,
    }


def _finalize_telemetry(
    *,
    source_format: str,
    source_path: Path | None,
    vendor: str,
    model: str,
    arm: str,
    harness: str | None,
    input_tokens: int | None,
    output_tokens: int | None,
    cache_read_tokens: int | None,
    cache_write_tokens: int | None,
    reasoning_tokens: int | None,
    reported_cost_usd: float | None,
    agent_wall_time_sec: float | None,
    benchmark_wall_time_sec: float | None,
    num_turns: int | None,
    tool_calls: int | None,
    failed_commands: int | None,
    human_interventions: int | None,
    events: list[dict[str, Any]],
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
    per_gate_breakdown: list[dict[str, Any]] | None = None,
    sub_sessions: list[dict[str, Any]] | None = None,
    cost_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble and validate canonical run telemetry from mutually disjoint token buckets."""
    token_parts = [
        t
        for t in (input_tokens, output_tokens, cache_read_tokens, cache_write_tokens, reasoning_tokens)
        if t is not None
    ]
    total_tokens = sum(token_parts) if token_parts else None

    if cost_override is not None:
        cost_norm = cost_override
    else:
        cost_norm = normalize_cost_usd(
            vendor=vendor,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cache_read_tokens=cache_read_tokens,
            cache_write_tokens=cache_write_tokens,
            reasoning_tokens=reasoning_tokens,
            pricing_catalog_path=pricing_catalog_path,
        )
    norm_usd = cost_norm["normalized_cost_usd"]
    if norm_usd is None and reported_cost_usd is not None:
        norm_usd = round(float(reported_cost_usd), 6)

    total_wall = None
    if agent_wall_time_sec is not None or benchmark_wall_time_sec is not None:
        total_wall = round((agent_wall_time_sec or 0.0) + (benchmark_wall_time_sec or 0.0), 3)

    blindness = audit_transcript_blindness(
        events,
        arm=arm,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
    )

    payload = {
        "schema_version": "op_eval.run_telemetry.v1",
        "source_format": source_format,
        "source_path": str(source_path.resolve()) if source_path is not None else None,
        "vendor": vendor or "unknown",
        "model": model or "unknown",
        "arm": arm or "unknown",
        "harness": harness,
        "tokens": {
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "cache_read_tokens": cache_read_tokens,
            "cache_write_tokens": cache_write_tokens,
            "reasoning_tokens": reasoning_tokens,
            "total_tokens": total_tokens,
        },
        "cost": {
            "reported_cost_usd": round(float(reported_cost_usd), 6) if reported_cost_usd is not None else None,
            "normalized_cost_usd": norm_usd,
            "pricing_version": cost_norm["pricing_version"],
            "matched_pricing_rule": cost_norm["matched_pricing_rule"],
        },
        "timing": {
            "agent_wall_time_sec": round(float(agent_wall_time_sec), 3) if agent_wall_time_sec is not None else None,
            "benchmark_wall_time_sec": round(float(benchmark_wall_time_sec), 3) if benchmark_wall_time_sec is not None else None,
            "total_wall_time_sec": total_wall,
        },
        "activity": {
            "num_turns": num_turns,
            "tool_calls": tool_calls,
            "failed_commands": failed_commands,
            "human_interventions": human_interventions,
        },
        "per_gate_breakdown": list(per_gate_breakdown or []),
        **({"sub_sessions": list(sub_sessions)} if sub_sessions is not None else {}),
        "blindness_audit": blindness,
    }
    errs = validate_against_schema(payload, "run_telemetry.schema.json")
    if errs:
        raise ValueError(f"Telemetry payload failed schema validation: {errs}")
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
        except json.JSONDecodeError:
            continue
    return events


def parse_claude_code_jsonl(
    path: str | Path,
    *,
    arm: str = "unknown",
    model: str | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse Claude Code stream-json / JSONL session transcript.

    Anthropic usage fields (`input_tokens`, `cache_read_input_tokens`,
    `cache_creation_input_tokens`, `output_tokens`) are already mutually disjoint.
    """
    p = Path(path)
    events = _read_jsonl(p)
    in_tok = out_tok = cache_r = cache_w = reason_tok = 0
    saw_turn_usage = False
    res_in = res_out = res_cr = res_cw = res_reason = 0
    result_usage_count = 0
    result_model_usage: dict[str, Any] | None = None
    reported_cost: float | None = None
    turns = 0
    result_turns_sum = 0
    saw_result_turns = False
    tool_calls = 0
    failed_cmds = 0
    detected_model = model or "unknown"
    result_duration_sum_sec = 0.0
    saw_result_duration = False
    timestamps: list[float] = []

    for ev in events:
        ts = _parse_iso_ts(ev.get("timestamp") or ev.get("written_at"))
        if ts is not None:
            timestamps.append(ts)
        if ev.get("model") and detected_model in {"unknown", "default"}:
            detected_model = str(ev["model"])
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if msg.get("model") and detected_model in {"unknown", "default"}:
            detected_model = str(msg["model"])

        if ev.get("type") == "result":
            # Claude Code v2.1+ can emit multiple result events (one per segment/subagent turn).
            # `modelUsage` and `total_cost_usd` are cumulative across the entire session, whereas
            # per-event `usage`, `duration_ms`, and `num_turns` cover only that segment.
            if isinstance(ev.get("modelUsage"), dict) and ev["modelUsage"]:
                result_model_usage = ev["modelUsage"]
                if detected_model in {"unknown", "default"}:
                    first_m = next(iter(ev["modelUsage"].keys()), None)
                    if first_m:
                        detected_model = str(first_m)
            if isinstance(ev.get("usage"), dict):
                result_usage_count += 1
                u = ev["usage"]
                res_in += _safe_nonneg_int(u.get("input_tokens"))
                raw_out = _safe_nonneg_int(u.get("output_tokens"))
                out_det = u.get("output_tokens_details") if isinstance(u.get("output_tokens_details"), dict) else {}
                seg_reason = _safe_nonneg_int(out_det.get("thinking_tokens"))
                res_out += max(0, raw_out - seg_reason) if seg_reason and raw_out >= seg_reason else raw_out
                res_reason += seg_reason
                res_cr += _safe_nonneg_int(u.get("cache_read_input_tokens"))
                res_cw += _safe_nonneg_int(u.get("cache_creation_input_tokens"))
            if ev.get("total_cost_usd") is not None:
                reported_cost = float(ev["total_cost_usd"])
            if ev.get("duration_ms") is not None:
                saw_result_duration = True
                result_duration_sum_sec += float(ev["duration_ms"]) / 1000.0
            if ev.get("num_turns") is not None:
                saw_result_turns = True
                result_turns_sum += int(ev["num_turns"])
        else:
            usage = ev.get("usage") or msg.get("usage")
            if isinstance(usage, dict):
                saw_turn_usage = True
                in_tok += _safe_nonneg_int(usage.get("input_tokens"))
                out_tok += _safe_nonneg_int(usage.get("output_tokens"))
                cache_r += _safe_nonneg_int(usage.get("cache_read_input_tokens"))
                cache_w += _safe_nonneg_int(usage.get("cache_creation_input_tokens"))

        if ev.get("type") == "assistant":
            turns += 1
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tool_calls += 1
        if ev.get("type") == "tool_result" and ev.get("is_error"):
            failed_cmds += 1
        if ev.get("type") == "user":
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_result" and blk.get("is_error"):
                    failed_cmds += 1

    cost_override: dict[str, Any] | None = None
    if result_model_usage is not None:
        saw_usage = True
        in_tok = out_tok = cache_r = cache_w = reason_tok = 0
        per_model_cost = 0.0
        matched_rules: list[str] = []
        pricing_version = "unknown"
        all_matched = True
        for m_name, m_stats in result_model_usage.items():
            if not isinstance(m_stats, dict):
                continue
            m_in = _safe_nonneg_int(m_stats.get("inputTokens"))
            m_raw_out = _safe_nonneg_int(m_stats.get("outputTokens"))
            m_reason = _safe_nonneg_int(m_stats.get("thinkingTokens"))
            m_out = max(0, m_raw_out - m_reason) if m_reason and m_raw_out >= m_reason else m_raw_out
            m_cr = _safe_nonneg_int(m_stats.get("cacheReadInputTokens"))
            m_cw = _safe_nonneg_int(m_stats.get("cacheCreationInputTokens"))
            in_tok += m_in
            out_tok += m_out
            cache_r += m_cr
            cache_w += m_cw
            reason_tok += m_reason
            mc = normalize_cost_usd(
                vendor="anthropic",
                model=str(m_name),
                input_tokens=m_in,
                output_tokens=m_out,
                cache_read_tokens=m_cr,
                cache_write_tokens=m_cw,
                reasoning_tokens=m_reason if m_reason > 0 else None,
                pricing_catalog_path=pricing_catalog_path,
            )
            pricing_version = mc["pricing_version"]
            if mc["normalized_cost_usd"] is None:
                all_matched = False
            else:
                per_model_cost += float(mc["normalized_cost_usd"])
                if mc["matched_pricing_rule"] and mc["matched_pricing_rule"] not in matched_rules:
                    matched_rules.append(str(mc["matched_pricing_rule"]))
        if all_matched and matched_rules:
            cost_override = {
                "normalized_cost_usd": round(per_model_cost, 6),
                "pricing_version": pricing_version,
                "matched_pricing_rule": "+".join(matched_rules),
            }
    elif result_usage_count > 0:
        saw_usage = True
        in_tok, out_tok, cache_r, cache_w, reason_tok = res_in, res_out, res_cr, res_cw, res_reason
    else:
        saw_usage = saw_turn_usage

    if saw_result_turns:
        turns = result_turns_sum

    ts_span_sec = max(0.0, max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
    if saw_result_duration and ts_span_sec is not None:
        duration_sec: float | None = max(result_duration_sum_sec, ts_span_sec)
    elif saw_result_duration:
        duration_sec = result_duration_sum_sec
    else:
        duration_sec = ts_span_sec

    return _finalize_telemetry(
        source_format="claude_code",
        source_path=p,
        vendor="anthropic",
        model=detected_model,
        arm=arm,
        harness="claude-code",
        input_tokens=in_tok if saw_usage else None,
        output_tokens=out_tok if saw_usage else None,
        cache_read_tokens=cache_r if saw_usage else None,
        cache_write_tokens=cache_w if saw_usage else None,
        reasoning_tokens=reason_tok if (saw_usage and reason_tok > 0) else None,
        reported_cost_usd=reported_cost,
        agent_wall_time_sec=duration_sec,
        benchmark_wall_time_sec=None,
        num_turns=turns,
        tool_calls=tool_calls,
        failed_commands=failed_cmds,
        human_interventions=0,
        events=events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
        cost_override=cost_override,
    )


def parse_codex_jsonl(
    path: str | Path,
    *,
    arm: str = "unknown",
    model: str | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse OpenAI Codex CLI `--json` JSONL transcript.

    Normalizes OpenAI inclusive usage fields into mutually disjoint canonical buckets:
    - `input_tokens` (canonical uncached) = `max(0, raw_input - cached_input)`
    - `cache_read_tokens` = `cached_input`
    - `output_tokens` (canonical non-reasoning) = `max(0, raw_output - reasoning_output)`
      when `raw_output >= reasoning_output` (preserving `raw_output` if already exclusive)
    - `reasoning_tokens` = `reasoning_output`
    """
    p = Path(path)
    events = _read_jsonl(p)
    in_tok = out_tok = cache_r = reason_tok = 0
    saw_usage = False
    turns = 0
    tool_calls = 0
    failed_cmds = 0
    detected_model = model or "unknown"
    timestamps: list[float] = []

    for ev in events:
        ts = _parse_iso_ts(ev.get("timestamp"))
        if ts is not None:
            timestamps.append(ts)
        resp_obj = ev.get("response") if isinstance(ev.get("response"), dict) else {}
        if ev.get("model") and detected_model == "unknown":
            detected_model = str(ev["model"])
        elif resp_obj.get("model") and detected_model == "unknown":
            detected_model = str(resp_obj["model"])
        ev_type = str(ev.get("type") or "")
        if ev_type in {"turn.completed", "response.completed"}:
            turns += 1
        usage = ev.get("usage")
        if not isinstance(usage, dict) and resp_obj:
            usage = resp_obj.get("usage")
        if isinstance(usage, dict):
            saw_usage = True
            in_details = (
                usage.get("input_tokens_details")
                if isinstance(usage.get("input_tokens_details"), dict)
                else {}
            )
            out_details = (
                usage.get("output_tokens_details")
                if isinstance(usage.get("output_tokens_details"), dict)
                else {}
            )
            raw_in = _safe_nonneg_int(usage.get("input_tokens"))
            raw_cache_val = _safe_int(usage.get("cached_input_tokens"))
            if raw_cache_val is None:
                raw_cache_val = _safe_int(in_details.get("cached_tokens"))
            raw_cache_r = max(0, raw_cache_val) if raw_cache_val is not None else 0
            raw_out = _safe_nonneg_int(usage.get("output_tokens"))
            raw_reason_val = _safe_int(usage.get("reasoning_output_tokens"))
            if raw_reason_val is None:
                raw_reason_val = _safe_int(out_details.get("reasoning_tokens"))
            raw_reason = max(0, raw_reason_val) if raw_reason_val is not None else 0
            in_tok += max(0, raw_in - raw_cache_r)
            cache_r += raw_cache_r
            out_tok += max(0, raw_out - raw_reason) if raw_out >= raw_reason else raw_out
            reason_tok += raw_reason
        item = ev.get("item") if isinstance(ev.get("item"), dict) else {}
        if (
            item.get("type") == "command_execution" or ev_type == "command_execution"
        ) and ev_type != "item.started":
            tool_calls += 1
            exit_code = _safe_int(item.get("exit_code", ev.get("exit_code")))
            if exit_code is not None and exit_code != 0:
                failed_cmds += 1

    duration_sec = (
        max(0.0, max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
    )

    return _finalize_telemetry(
        source_format="codex",
        source_path=p,
        vendor="openai",
        model=detected_model,
        arm=arm,
        harness="codex-cli",
        input_tokens=in_tok if saw_usage else None,
        output_tokens=out_tok if saw_usage else None,
        cache_read_tokens=cache_r if saw_usage else None,
        cache_write_tokens=None,
        reasoning_tokens=reason_tok if saw_usage else None,
        reported_cost_usd=None,
        agent_wall_time_sec=duration_sec,
        benchmark_wall_time_sec=None,
        num_turns=turns,
        tool_calls=tool_calls,
        failed_commands=failed_cmds,
        human_interventions=0,
        events=events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
    )


def parse_gemini_cli_json(
    path: str | Path,
    *,
    arm: str = "unknown",
    model: str | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse Google Gemini CLI `--output-format json` payload.

    Normalizes Gemini token fields into mutually disjoint canonical buckets per model:
    - `input_tokens` (canonical uncached) = `max(0, prompt - cached)` when `prompt` is present,
      or `input` directly when only uncached `input` is emitted (newer Gemini CLI schemas)
    - `cache_read_tokens` = `cached`
    - `output_tokens` = `candidates` (already disjoint from `thoughts` in Gemini telemetry)
    - `reasoning_tokens` = `thoughts`

    For multi-model Gemini CLI sessions (e.g., `gemini-2.5-pro` + `gemini-2.5-flash` routing),
    each model's disjoint token buckets are priced at that model's own catalog rate and summed,
    and the primary `model` (when not overridden by caller) is chosen by largest token volume.
    """
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    stats = raw.get("stats") if isinstance(raw.get("stats"), dict) else {}
    models_map = stats.get("models") if isinstance(stats.get("models"), dict) else {}

    in_tok = out_tok = cache_r = reason_tok = 0
    saw_usage = False
    per_model_buckets: list[tuple[str, int, int, int, int, int]] = []
    first_model_name: str | None = None
    for m_name, m_stats in models_map.items():
        m_name_s = str(m_name)
        if first_model_name is None:
            first_model_name = m_name_s
        toks = (m_stats or {}).get("tokens") if isinstance(m_stats, dict) else None
        if isinstance(toks, dict):
            saw_usage = True
            raw_cached = _safe_nonneg_int(toks.get("cached"))
            if toks.get("prompt") is not None:
                raw_prompt = _safe_nonneg_int(toks.get("prompt"))
                m_in = max(0, raw_prompt - raw_cached)
            elif toks.get("input") is not None:
                m_in = _safe_nonneg_int(toks.get("input"))
            else:
                m_in = 0
            m_out = _safe_nonneg_int(toks.get("candidates"))
            m_reason = _safe_nonneg_int(toks.get("thoughts"))
            m_total = m_in + raw_cached + m_out + m_reason

            in_tok += m_in
            cache_r += raw_cached
            out_tok += m_out
            reason_tok += m_reason
            per_model_buckets.append((m_name_s, m_in, m_out, raw_cached, m_reason, m_total))

    if model:
        detected_model = str(model)
    elif per_model_buckets:
        detected_model = max(per_model_buckets, key=lambda x: x[5])[0]
    elif first_model_name is not None:
        detected_model = first_model_name
    else:
        detected_model = "unknown"

    # Compute exact per-model USD cost when multiple models appear in stats.models
    cost_override: dict[str, Any] | None = None
    if saw_usage and per_model_buckets:
        total_cost = 0.0
        pricing_version: str | None = None
        matched_rules: list[str] = []
        all_priced = True
        for m_name_s, m_in, m_out, m_cache_r, m_reason, m_total in per_model_buckets:
            entry_cost = normalize_cost_usd(
                vendor="google",
                model=m_name_s,
                input_tokens=m_in,
                output_tokens=m_out,
                cache_read_tokens=m_cache_r,
                cache_write_tokens=None,
                reasoning_tokens=m_reason,
                pricing_catalog_path=pricing_catalog_path,
            )
            if pricing_version is None:
                pricing_version = entry_cost["pricing_version"]
            if entry_cost["normalized_cost_usd"] is None:
                if model:
                    entry_cost = normalize_cost_usd(
                        vendor="google",
                        model=detected_model,
                        input_tokens=m_in,
                        output_tokens=m_out,
                        cache_read_tokens=m_cache_r,
                        cache_write_tokens=None,
                        reasoning_tokens=m_reason,
                        pricing_catalog_path=pricing_catalog_path,
                    )
            if entry_cost["normalized_cost_usd"] is None:
                if m_total > 0:
                    all_priced = False
                continue
            total_cost += float(entry_cost["normalized_cost_usd"])
            rule = entry_cost["matched_pricing_rule"]
            if rule and rule not in matched_rules:
                matched_rules.append(rule)
        if all_priced and matched_rules:
            cost_override = {
                "normalized_cost_usd": round(total_cost, 6),
                "pricing_version": pricing_version,
                "matched_pricing_rule": "+".join(matched_rules),
            }

    tools_stats = stats.get("tools") if isinstance(stats.get("tools"), dict) else {}
    tool_calls = _safe_nonneg_int(tools_stats.get("totalCalls")) if tools_stats else None
    failed_cmds = _safe_nonneg_int(tools_stats.get("totalFail")) if tools_stats else None
    duration_ms = stats.get("durationMs") or raw.get("duration_ms")
    duration_sec = float(duration_ms) / 1000.0 if duration_ms is not None else None
    events = raw.get("events") if isinstance(raw.get("events"), list) else []

    return _finalize_telemetry(
        source_format="gemini_cli",
        source_path=p,
        vendor="google",
        model=detected_model,
        arm=arm,
        harness="gemini-cli",
        input_tokens=in_tok if saw_usage else None,
        output_tokens=out_tok if saw_usage else None,
        cache_read_tokens=cache_r if saw_usage else None,
        cache_write_tokens=None,
        reasoning_tokens=reason_tok if saw_usage else None,
        reported_cost_usd=None,
        agent_wall_time_sec=duration_sec,
        benchmark_wall_time_sec=None,
        num_turns=_safe_nonneg_int(stats.get("turns")) if stats.get("turns") is not None else None,
        tool_calls=tool_calls,
        failed_commands=failed_cmds,
        human_interventions=0,
        events=events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
        cost_override=cost_override,
    )


def parse_antigravity_transcript(
    path: str | Path,
    *,
    arm: str = "unknown",
    vendor: str = "google",
    model: str = "unknown",
    overlay_manifest_path: str | Path | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse Antigravity session transcript JSONL plus optional token/cost overlay manifest.

    Overlay token fields (`input_tokens`, `output_tokens`, `cache_read_tokens`,
    `cache_write_tokens`, `reasoning_tokens`) must follow the canonical disjoint-bucket contract.
    """
    p = Path(path)
    events = _read_jsonl(p)
    timestamps: list[float] = []
    turns = 0
    result_turns: int | None = None
    tool_calls = 0
    failed_cmds = 0
    human_interventions = 0
    in_tok = out_tok = cache_r = reason_tok = 0
    saw_usage = False
    result_usage: dict[str, Any] | None = None
    reported_cost: float | None = None
    duration_sec: float | None = None
    detected_model = model or "unknown"

    def _split_agy_usage(u: dict[str, Any]) -> tuple[int, int, int, int]:
        """Return canonical disjoint (input_tokens, cache_read_tokens, output_tokens, reasoning_tokens)."""
        raw_in = _safe_nonneg_int(u.get("input_tokens") or u.get("prompt_tokens"))
        raw_cr = _safe_nonneg_int(
            u.get("cache_read_tokens")
            or u.get("cache_read_input_tokens")
            or u.get("cached_input_tokens")
            or u.get("cached_tokens")
        )
        raw_out = _safe_nonneg_int(u.get("output_tokens") or u.get("candidates_tokens"))
        has_thinking_key = u.get("thinking_tokens") is not None
        raw_reason = _safe_nonneg_int(
            u.get("thinking_tokens")
            or u.get("reasoning_tokens")
            or u.get("thoughts_tokens")
        )
        raw_tot = _safe_int(u.get("total_tokens"))
        if raw_tot is not None and raw_tot > 0:
            if raw_in + raw_out == raw_tot:
                in_d = max(0, raw_in - raw_cr) if raw_cr and raw_in >= raw_cr else raw_in
                out_d = max(0, raw_out - raw_reason) if raw_reason and raw_out >= raw_reason else raw_out
                return in_d, raw_cr, out_d, raw_reason
            if raw_in + raw_cr + raw_out == raw_tot:
                out_d = max(0, raw_out - raw_reason) if raw_reason and raw_out >= raw_reason else raw_out
                return raw_in, raw_cr, out_d, raw_reason
            if raw_in + raw_cr + raw_out + raw_reason == raw_tot:
                return raw_in, raw_cr, raw_out, raw_reason
        in_d = max(0, raw_in - raw_cr) if raw_cr and raw_in >= raw_cr else raw_in
        out_d = max(0, raw_out - raw_reason) if (has_thinking_key and raw_reason and raw_out >= raw_reason) else raw_out
        return in_d, raw_cr, out_d, raw_reason

    for ev in events:
        ts = _parse_iso_ts(ev.get("timestamp") or ev.get("ts") or ev.get("created_at"))
        if ts is not None:
            timestamps.append(ts)
        if ev.get("model") and detected_model in {"unknown", "default"}:
            detected_model = str(ev["model"])
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        if msg.get("model") and detected_model in {"unknown", "default"}:
            detected_model = str(msg["model"])

        ev_name = str(ev.get("event") or "").lower()
        if ev_name == "step_update":
            su = ev.get("step_update") if isinstance(ev.get("step_update"), dict) else {}
            st_state = str(su.get("state") or "").upper()
            st_type = str(su.get("step_type") or "").lower()
            if st_state in {"DONE", "ERROR"}:
                if st_type == "agent_response":
                    turns += 1
                elif st_type == "user_input":
                    human_interventions += 1
                elif any(k in st_type for k in ("tool", "command", "exec", "shell", "action")) or su.get("tool_name"):
                    tool_calls += 1
                    rc = _safe_int(su.get("exit_code", su.get("returncode")))
                    if st_state == "ERROR" or su.get("is_error") or (rc is not None and rc != 0):
                        failed_cmds += 1
                if isinstance(su.get("usage"), dict):
                    saw_usage = True
                    d_in, d_cr, d_out, d_re = _split_agy_usage(su["usage"])
                    in_tok += d_in
                    cache_r += d_cr
                    out_tok += d_out
                    reason_tok += d_re
            continue
        if ev_name == "result":
            res = ev.get("result") if isinstance(ev.get("result"), dict) else {}
            if res.get("model") and detected_model in {"unknown", "default"}:
                detected_model = str(res["model"])
            if isinstance(res.get("usage"), dict):
                result_usage = res["usage"]
            if res.get("total_cost_usd") is not None:
                try:
                    reported_cost = float(res["total_cost_usd"])
                except (TypeError, ValueError):
                    pass
            if res.get("duration_seconds") is not None:
                try:
                    duration_sec = float(res["duration_seconds"])
                except (TypeError, ValueError):
                    pass
            elif res.get("duration_ms") is not None:
                try:
                    duration_sec = float(res["duration_ms"]) / 1000.0
                except (TypeError, ValueError):
                    pass
            if res.get("num_turns") is not None:
                result_turns = _safe_nonneg_int(res["num_turns"])
            continue

        role = str(ev.get("role") or ev.get("type") or "").lower()
        if role in {"assistant", "model"}:
            turns += 1
            for blk in msg.get("content") or []:
                if isinstance(blk, dict) and blk.get("type") == "tool_use":
                    tool_calls += 1
        elif role == "planner_response":
            turns += 1
            for tc in ev.get("tool_calls") or []:
                if isinstance(tc, dict):
                    tool_calls += 1
            if ev.get("input_tokens") is not None or ev.get("output_tokens") is not None:
                saw_usage = True
                in_tok += _safe_nonneg_int(ev.get("input_tokens"))
                cache_r += _safe_nonneg_int(ev.get("cache_read_tokens"))
                out_tok += _safe_nonneg_int(ev.get("output_tokens"))
                reason_tok += _safe_nonneg_int(ev.get("thinking_tokens") or ev.get("reasoning_tokens"))
        elif role in {"user", "user_input"}:
            human_interventions += 1
        elif role == "generic":
            st_status = str(ev.get("status") or "").upper()
            content_s = str(ev.get("content") or "")
            if st_status == "ERROR" or ("Command exited with code " in content_s and "Command exited with code 0" not in content_s):
                failed_cmds += 1
        elif role == "tool_result":
            if ev.get("is_error"):
                failed_cmds += 1
        elif role == "result":
            if isinstance(ev.get("usage"), dict):
                result_usage = ev["usage"]
            if ev.get("total_cost_usd") is not None:
                try:
                    reported_cost = float(ev["total_cost_usd"])
                except (TypeError, ValueError):
                    pass
            if ev.get("duration_ms") is not None:
                try:
                    duration_sec = float(ev["duration_ms"]) / 1000.0
                except (TypeError, ValueError):
                    pass
            if ev.get("num_turns") is not None:
                result_turns = _safe_nonneg_int(ev["num_turns"])

        if role not in {"tool_result", "planner_response", "generic"} and ("tool" in role or ev.get("tool_name") or ev.get("command")):
            tool_calls += 1
            rc = _safe_int(ev.get("exit_code", ev.get("returncode")))
            if rc is not None and rc != 0:
                failed_cmds += 1

        if role != "result":
            usage = ev.get("usage") or msg.get("usage")
            if isinstance(usage, dict):
                saw_usage = True
                d_in, d_cr, d_out, d_re = _split_agy_usage(usage)
                in_tok += d_in
                cache_r += d_cr
                out_tok += d_out
                reason_tok += d_re

    # Enrich from sibling agy_transcript.jsonl (saved read-only by AntigravityCliAdapter) if present
    sibling_transcript = p.parent / "agy_transcript.jsonl"
    audit_events = list(events)
    if sibling_transcript.is_file() and sibling_transcript.resolve() != p.resolve():
        sib_events = _read_jsonl(sibling_transcript)
        audit_events.extend(sib_events)
        sib_tools = 0
        sib_failed = 0
        sib_turns = 0
        sib_in = sib_cr = sib_out = sib_reason = 0
        sib_saw_usage = False
        for sev in sib_events:
            sts = _parse_iso_ts(sev.get("created_at") or sev.get("timestamp") or sev.get("ts"))
            if sts is not None:
                timestamps.append(sts)
            if sev.get("model") and detected_model in {"unknown", "default"}:
                detected_model = str(sev["model"])
            stype = str(sev.get("type") or "").upper()
            if stype == "PLANNER_RESPONSE":
                sib_turns += 1
                sib_tools += len([tc for tc in (sev.get("tool_calls") or []) if isinstance(tc, dict)])
                if sev.get("input_tokens") is not None or sev.get("output_tokens") is not None:
                    sib_saw_usage = True
                    sib_in += _safe_nonneg_int(sev.get("input_tokens"))
                    sib_cr += _safe_nonneg_int(sev.get("cache_read_tokens"))
                    sib_out += _safe_nonneg_int(sev.get("output_tokens"))
                    sib_reason += _safe_nonneg_int(sev.get("thinking_tokens") or sev.get("reasoning_tokens"))
            elif stype == "GENERIC":
                content_s = str(sev.get("content") or "")
                if str(sev.get("status") or "").upper() == "ERROR" or (
                    "Command exited with code " in content_s and "Command exited with code 0" not in content_s
                ):
                    sib_failed += 1
        if tool_calls == 0 and sib_tools > 0:
            tool_calls = sib_tools
        if failed_cmds == 0 and sib_failed > 0:
            failed_cmds = sib_failed
        if turns == 0 and sib_turns > 0:
            turns = sib_turns
        if not saw_usage and result_usage is None and sib_saw_usage:
            saw_usage = True
            in_tok, cache_r, out_tok, reason_tok = sib_in, sib_cr, sib_out, sib_reason

    if result_usage is not None:
        saw_usage = True
        in_tok, cache_r, out_tok, reason_tok = _split_agy_usage(result_usage)

    if result_turns is not None:
        turns = result_turns

    wall_sec = duration_sec if duration_sec is not None else (
        max(0.0, max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
    )
    overlay: dict[str, Any] = {}
    if overlay_manifest_path is not None and Path(overlay_manifest_path).is_file():
        overlay = yaml.safe_load(Path(overlay_manifest_path).read_text(encoding="utf-8")) or {}

    return _finalize_telemetry(
        source_format="antigravity",
        source_path=p,
        vendor=str(overlay.get("vendor") or vendor),
        model=str(overlay.get("model") or detected_model),
        arm=str(overlay.get("arm") or arm),
        harness="antigravity",
        input_tokens=overlay["input_tokens"] if overlay.get("input_tokens") is not None else (in_tok if saw_usage else None),
        output_tokens=overlay["output_tokens"] if overlay.get("output_tokens") is not None else (out_tok if saw_usage else None),
        cache_read_tokens=overlay["cache_read_tokens"] if overlay.get("cache_read_tokens") is not None else (cache_r if saw_usage else None),
        cache_write_tokens=overlay.get("cache_write_tokens"),
        reasoning_tokens=overlay["reasoning_tokens"] if overlay.get("reasoning_tokens") is not None else (reason_tok if (saw_usage and reason_tok > 0) else None),
        reported_cost_usd=overlay["cost_usd"] if overlay.get("cost_usd") is not None else reported_cost,
        agent_wall_time_sec=(
            overlay["agent_wall_time_sec"] if overlay.get("agent_wall_time_sec") is not None else wall_sec
        ),
        benchmark_wall_time_sec=overlay.get("benchmark_wall_time_sec"),
        num_turns=overlay["num_turns"] if overlay.get("num_turns") is not None else turns,
        tool_calls=overlay["tool_calls"] if overlay.get("tool_calls") is not None else tool_calls,
        failed_commands=(
            overlay["failed_commands"] if overlay.get("failed_commands") is not None else failed_cmds
        ),
        human_interventions=(
            overlay["human_interventions"]
            if overlay.get("human_interventions") is not None
            else max(0, human_interventions - 1)
        ),
        events=audit_events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
    )


def parse_opencode_jsonl(
    path: str | Path,
    *,
    arm: str = "unknown",
    vendor: str = "openrouter",
    model: str | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse opencode CLI output (JSONL event stream or plain-text fallback).

    Normalizes inclusive prompt/completion token fields into canonical disjoint buckets
    and scans both JSON tool events and plain-text lines via `audit_transcript_blindness`.
    """
    p = Path(path)
    raw_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    events: list[dict[str, Any]] = []
    for line in raw_lines:
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                events.append(obj)
            else:
                events.append({"role": "assistant", "text": s})
        except json.JSONDecodeError:
            events.append({"role": "assistant", "text": s})

    in_tok = out_tok = cache_r = cache_w = reason_tok = 0
    saw_usage = False
    step_cost_sum: float | None = None
    cumulative_cost: float | None = None
    turns = 0
    tool_calls = 0
    failed_cmds = 0
    detected_model = model or "unknown"
    timestamps: list[float] = []

    for ev in events:
        ts = _parse_iso_ts(ev.get("timestamp") or ev.get("ts"))
        if ts is not None:
            timestamps.append(ts)
        if ev.get("model") and detected_model == "unknown":
            detected_model = str(ev["model"])
        ev_type = str(ev.get("type") or ev.get("event") or ev.get("role") or "").lower()
        part = ev.get("part") if isinstance(ev.get("part"), dict) else {}
        part_type = str(part.get("type") or "").lower()
        part_state = part.get("state") if isinstance(part.get("state"), dict) else {}

        if ev_type in {"assistant", "step_finish", "turn.completed", "message"} or part_type == "step-finish":
            turns += 1

        is_tool_event = (
            any(k in ev_type for k in ("tool", "command", "exec", "bash"))
            or bool(ev.get("command") or ev.get("tool"))
            or part_type in {"tool", "tool_use", "command", "bash"}
            or bool(part.get("tool") or part.get("command"))
        )
        if is_tool_event:
            tool_calls += 1
            rc = _safe_int(
                ev.get(
                    "exit_code",
                    ev.get(
                        "returncode",
                        part_state.get("exit_code", part_state.get("returncode", part.get("exit_code"))),
                    ),
                )
            )
            if (
                (rc is not None and rc != 0)
                or ev.get("is_error") is True
                or str(part_state.get("status") or "").lower() in {"error", "failed"}
            ):
                failed_cmds += 1

        if part.get("model") and detected_model == "unknown":
            detected_model = str(part["model"])

        # Track cumulative total_cost_usd separately from per-step cost fields, rejecting negative/non-finite values
        cum_val = ev.get("total_cost_usd")
        if isinstance(cum_val, (int, float)) and not isinstance(cum_val, bool):
            f_cum = float(cum_val)
            if math.isfinite(f_cum) and f_cum >= 0.0:
                cumulative_cost = f_cum
        else:
            step_val = ev.get("cost_usd", ev.get("cost", part.get("cost")))
            if isinstance(step_val, (int, float)) and not isinstance(step_val, bool):
                f_step = float(step_val)
                if math.isfinite(f_step) and f_step >= 0.0:
                    step_cost_sum = (step_cost_sum or 0.0) + f_step

        usage = ev.get("usage") or ev.get("tokens") or part.get("tokens")
        if isinstance(usage, dict):
            saw_usage = True
            cache_obj = usage.get("cache") if isinstance(usage.get("cache"), dict) else {}
            in_details = (
                usage.get("prompt_tokens_details")
                if isinstance(usage.get("prompt_tokens_details"), dict)
                else usage.get("input_tokens_details")
                if isinstance(usage.get("input_tokens_details"), dict)
                else {}
            )
            out_details = (
                usage.get("completion_tokens_details")
                if isinstance(usage.get("completion_tokens_details"), dict)
                else usage.get("output_tokens_details")
                if isinstance(usage.get("output_tokens_details"), dict)
                else {}
            )
            raw_in = _safe_nonneg_int(
                usage.get("input_tokens", usage.get("prompt_tokens", usage.get("input")))
            )
            raw_cache_r = _safe_nonneg_int(
                usage.get(
                    "cache_read_tokens",
                    usage.get(
                        "cached_input_tokens",
                        in_details.get("cached_tokens", cache_obj.get("read")),
                    ),
                )
            )
            raw_cache_w = _safe_nonneg_int(
                usage.get(
                    "cache_write_tokens",
                    usage.get("cache_creation_input_tokens", cache_obj.get("write")),
                )
            )
            raw_out = _safe_nonneg_int(
                usage.get("output_tokens", usage.get("completion_tokens", usage.get("output")))
            )
            raw_reason = _safe_nonneg_int(
                usage.get(
                    "reasoning_tokens",
                    usage.get(
                        "reasoning_output_tokens",
                        out_details.get("reasoning_tokens", usage.get("reasoning")),
                    ),
                )
            )
            # Normalize inclusive prompt/input tokens (OpenAI/OpenRouter style) into disjoint uncached input
            inclusive_cache = (
                ("cached_input_tokens" in usage or "cached_tokens" in in_details)
                and "cache_read_tokens" not in usage
            )
            if inclusive_cache:
                in_tok += max(0, raw_in - raw_cache_r)
            else:
                in_tok += raw_in

            # Normalize inclusive completion/output tokens (OpenAI/OpenRouter style) into disjoint non-reasoning output
            inclusive_reasoning = (
                "reasoning_tokens" in out_details
                or "reasoning_output_tokens" in usage
                or ("completion_tokens" in usage and "reasoning_tokens" in usage)
            )
            if inclusive_reasoning and raw_out >= raw_reason:
                out_tok += max(0, raw_out - raw_reason)
            else:
                out_tok += raw_out

            cache_r += raw_cache_r
            cache_w += raw_cache_w
            reason_tok += raw_reason

    reported_cost = cumulative_cost if cumulative_cost is not None else step_cost_sum

    duration_sec = (
        max(0.0, max(timestamps) - min(timestamps)) if len(timestamps) >= 2 else None
    )

    return _finalize_telemetry(
        source_format="opencode",
        source_path=p,
        vendor=vendor or "openrouter",
        model=detected_model,
        arm=arm,
        harness="opencode",
        input_tokens=in_tok if saw_usage else None,
        output_tokens=out_tok if saw_usage else None,
        cache_read_tokens=cache_r if saw_usage else None,
        cache_write_tokens=cache_w if saw_usage else None,
        reasoning_tokens=reason_tok if saw_usage else None,
        reported_cost_usd=reported_cost,
        agent_wall_time_sec=duration_sec,
        benchmark_wall_time_sec=None,
        num_turns=turns if turns > 0 else None,
        tool_calls=tool_calls if tool_calls > 0 else None,
        failed_commands=failed_cmds if tool_calls > 0 else None,
        human_interventions=0,
        events=events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
    )


def parse_manual_manifest(
    path: str | Path,
    *,
    arm: str | None = None,
    vendor: str | None = None,
    model: str | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Parse structured interactive hackathon run card YAML/JSON.

    Token fields (`input_tokens`, `output_tokens`, `cache_read_tokens`,
    `cache_write_tokens`, `reasoning_tokens`) must follow the canonical disjoint-bucket contract.
    """
    p = Path(path)
    raw = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    return _finalize_telemetry(
        source_format="manual",
        source_path=p,
        vendor=str(vendor or raw.get("vendor") or "unknown"),
        model=str(model or raw.get("model") or "unknown"),
        arm=str(arm or raw.get("arm") or "unknown"),
        harness=str(raw.get("harness") or "manual"),
        input_tokens=raw.get("input_tokens"),
        output_tokens=raw.get("output_tokens"),
        cache_read_tokens=raw.get("cache_read_tokens"),
        cache_write_tokens=raw.get("cache_write_tokens"),
        reasoning_tokens=raw.get("reasoning_tokens"),
        reported_cost_usd=raw.get("cost_usd"),
        agent_wall_time_sec=raw.get("agent_wall_time_sec", raw.get("wall_time_sec")),
        benchmark_wall_time_sec=raw.get("benchmark_wall_time_sec"),
        num_turns=raw.get("num_turns"),
        tool_calls=raw.get("tool_calls"),
        failed_commands=raw.get("failed_commands"),
        human_interventions=raw.get("human_interventions"),
        events=events,
        off_limits_results_paths=off_limits_results_paths,
        always_forbidden_patterns=always_forbidden_patterns,
        pricing_catalog_path=pricing_catalog_path,
        per_gate_breakdown=raw.get("per_gate_breakdown"),
        sub_sessions=raw.get("sub_sessions"),
    )


def merge_subsession_telemetries(
    sub_sessions: list[tuple[str, dict[str, Any]]],
    *,
    arm: str = "A3_full_pipeline",
    source_path: Path | None = None,
) -> dict[str, Any]:
    """Merge multiple fresh sub-session telemetries (e.g., split_gate0 Sessions 1/2/3) into one record."""
    if not sub_sessions:
        raise ValueError("merge_subsession_telemetries requires at least one sub-session.")

    first = sub_sessions[0][1]
    vendor = str(first.get("vendor") or "unknown")
    model = str(first.get("model") or "unknown")
    harness = first.get("harness")
    source_format = str(first.get("source_format") or "manual")

    def _sum_opt_int(getter) -> int | None:
        vals = [getter(t) for _, t in sub_sessions if getter(t) is not None]
        return int(sum(vals)) if vals else None

    def _sum_opt_float(getter) -> float | None:
        vals = [float(getter(t)) for _, t in sub_sessions if getter(t) is not None]
        return round(sum(vals), 6) if vals else None

    in_tok = _sum_opt_int(lambda t: (t.get("tokens") or {}).get("input_tokens"))
    out_tok = _sum_opt_int(lambda t: (t.get("tokens") or {}).get("output_tokens"))
    cr_tok = _sum_opt_int(lambda t: (t.get("tokens") or {}).get("cache_read_tokens"))
    cw_tok = _sum_opt_int(lambda t: (t.get("tokens") or {}).get("cache_write_tokens"))
    re_tok = _sum_opt_int(lambda t: (t.get("tokens") or {}).get("reasoning_tokens"))
    tok_parts = [x for x in (in_tok, out_tok, cr_tok, cw_tok, re_tok) if x is not None]
    total_tok = sum(tok_parts) if tok_parts else None

    rep_cost = _sum_opt_float(lambda t: (t.get("cost") or {}).get("reported_cost_usd"))
    norm_cost = _sum_opt_float(lambda t: (t.get("cost") or {}).get("normalized_cost_usd"))
    agent_wall = _sum_opt_float(lambda t: (t.get("timing") or {}).get("agent_wall_time_sec"))
    bench_wall = _sum_opt_float(lambda t: (t.get("timing") or {}).get("benchmark_wall_time_sec"))
    total_wall = (
        round((agent_wall or 0.0) + (bench_wall or 0.0), 3)
        if (agent_wall is not None or bench_wall is not None)
        else None
    )

    merged_violations: list[dict[str, Any]] = []
    events_scanned = 0
    any_audited = False
    stage_summaries: list[dict[str, Any]] = []
    for stage_name, t in sub_sessions:
        ba = t.get("blindness_audit") or {}
        if ba.get("status") in {"passed", "failed"}:
            any_audited = True
        events_scanned += int(ba.get("events_scanned") or 0)
        for v in ba.get("violations") or []:
            v_copy = dict(v)
            v_copy["stage"] = stage_name
            merged_violations.append(v_copy)
        stage_summaries.append(
            {
                "stage": stage_name,
                "source_path": t.get("source_path"),
                "tokens": dict(t.get("tokens") or {}),
                "normalized_cost_usd": (t.get("cost") or {}).get("normalized_cost_usd"),
                "reported_cost_usd": (t.get("cost") or {}).get("reported_cost_usd"),
                "agent_wall_time_sec": (t.get("timing") or {}).get("agent_wall_time_sec"),
                "num_turns": (t.get("activity") or {}).get("num_turns"),
                "tool_calls": (t.get("activity") or {}).get("tool_calls"),
                "failed_commands": (t.get("activity") or {}).get("failed_commands"),
                "blindness_status": ba.get("status"),
                "blindness_violations": len(ba.get("violations") or []),
            }
        )

    breach = len(merged_violations) > 0
    blindness = {
        "status": "failed" if breach else ("passed" if any_audited else "skipped"),
        "breach_detected": breach,
        "events_scanned": events_scanned,
        "gate5_unblind_event_index": None,
        "violations": merged_violations,
    }

    payload = {
        "schema_version": "op_eval.run_telemetry.v1",
        "source_format": source_format,
        "source_path": str(source_path.resolve()) if source_path is not None else first.get("source_path"),
        "vendor": vendor,
        "model": model,
        "arm": arm,
        "harness": harness,
        "tokens": {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_read_tokens": cr_tok,
            "cache_write_tokens": cw_tok,
            "reasoning_tokens": re_tok,
            "total_tokens": total_tok,
        },
        "cost": {
            "reported_cost_usd": rep_cost,
            "normalized_cost_usd": norm_cost,
            "pricing_version": (first.get("cost") or {}).get("pricing_version"),
            "matched_pricing_rule": (first.get("cost") or {}).get("matched_pricing_rule"),
        },
        "timing": {
            "agent_wall_time_sec": round(agent_wall, 3) if agent_wall is not None else None,
            "benchmark_wall_time_sec": round(bench_wall, 3) if bench_wall is not None else None,
            "total_wall_time_sec": total_wall,
        },
        "activity": {
            "num_turns": _sum_opt_int(lambda t: (t.get("activity") or {}).get("num_turns")),
            "tool_calls": _sum_opt_int(lambda t: (t.get("activity") or {}).get("tool_calls")),
            "failed_commands": _sum_opt_int(lambda t: (t.get("activity") or {}).get("failed_commands")),
            "human_interventions": _sum_opt_int(lambda t: (t.get("activity") or {}).get("human_interventions")),
        },
        "per_gate_breakdown": [
            {
                "stage": s["stage"],
                "normalized_cost_usd": s["normalized_cost_usd"],
                "agent_wall_time_sec": s["agent_wall_time_sec"],
                "num_turns": s["num_turns"],
                "total_tokens": (s["tokens"] or {}).get("total_tokens"),
            }
            for s in stage_summaries
        ],
        "sub_sessions": stage_summaries,
        "blindness_audit": blindness,
    }
    errs = validate_against_schema(payload, "run_telemetry.schema.json")
    if errs:
        raise ValueError(f"Merged telemetry failed schema validation: {errs}")
    return payload


def load_telemetry(
    *,
    telemetry_path: str | Path | None,
    telemetry_format: str = "none",
    arm: str = "unknown",
    vendor: str = "unknown",
    model: str = "unknown",
    harness: str = "unknown",
    overlay_manifest_path: str | Path | None = None,
    off_limits_results_paths: list[str] | None = None,
    always_forbidden_patterns: list[str] | None = None,
    pricing_catalog_path: Path | None = None,
) -> dict[str, Any]:
    """Dispatch telemetry parsing by format, or return an empty valid schema when omitted."""
    fmt = (telemetry_format or "none").strip().lower()
    if telemetry_path is None or fmt == "none":
        return _finalize_telemetry(
            source_format="none",
            source_path=None,
            vendor=vendor,
            model=model,
            arm=arm,
            harness=harness,
            input_tokens=None,
            output_tokens=None,
            cache_read_tokens=None,
            cache_write_tokens=None,
            reasoning_tokens=None,
            reported_cost_usd=None,
            agent_wall_time_sec=None,
            benchmark_wall_time_sec=None,
            num_turns=None,
            tool_calls=None,
            failed_commands=None,
            human_interventions=None,
            events=[],
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )

    if fmt == "claude_code":
        return parse_claude_code_jsonl(
            telemetry_path,
            arm=arm,
            model=None if model == "unknown" else model,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "codex":
        return parse_codex_jsonl(
            telemetry_path,
            arm=arm,
            model=None if model == "unknown" else model,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "gemini_cli":
        return parse_gemini_cli_json(
            telemetry_path,
            arm=arm,
            model=None if model == "unknown" else model,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "antigravity":
        return parse_antigravity_transcript(
            telemetry_path,
            arm=arm,
            vendor=vendor,
            model=model,
            overlay_manifest_path=overlay_manifest_path,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "opencode":
        return parse_opencode_jsonl(
            telemetry_path,
            arm=arm,
            vendor=vendor,
            model=None if model == "unknown" else model,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "manual":
        return parse_manual_manifest(
            telemetry_path,
            arm=None if arm == "unknown" else arm,
            vendor=None if vendor == "unknown" else vendor,
            model=None if model == "unknown" else model,
            off_limits_results_paths=off_limits_results_paths,
            always_forbidden_patterns=always_forbidden_patterns,
            pricing_catalog_path=pricing_catalog_path,
        )
    if fmt == "merged_json":
        raw_merged = json.loads(Path(telemetry_path).read_text(encoding="utf-8"))
        errs = validate_against_schema(raw_merged, "run_telemetry.schema.json")
        if errs:
            raise ValueError(f"Merged telemetry file failed schema validation: {errs}")
        return raw_merged
    raise ValueError(f"Unsupported telemetry format: {telemetry_format}")
