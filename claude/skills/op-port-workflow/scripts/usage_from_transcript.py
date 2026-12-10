"""Token usage per Claude Code session of this project, for notes/usage_log.md.

Sums message.usage over assistant messages, deduplicated by message id.
usage: python3 usage_from_transcript.py [project transcript dir]
default dir: ~/.claude/projects/<cwd with / and _ replaced by ->
"""
import json
import os
import sys
from datetime import datetime
from pathlib import Path

default = Path.home() / ".claude/projects" / os.getcwd().replace("/", "-").replace("_", "-")
root = Path(sys.argv[1]) if len(sys.argv) > 1 else default

print("| session | start | end | API calls | input | cache write | cache read | output | model |")
print("|---|---|---|---|---|---|---|---|---|")
for f in sorted(root.glob("*.jsonl"), key=lambda p: p.stat().st_mtime):
  seen, tot, times, models = set(), dict(i=0, cw=0, cr=0, o=0), [], set()
  for line in f.open():
    try:
      e = json.loads(line)
    except json.JSONDecodeError:
      continue
    if e.get("timestamp"):
      times.append(e["timestamp"])
    m = e.get("message") or {}
    if e.get("type") != "assistant" or not m.get("usage") or m.get("id") in seen:
      continue
    seen.add(m.get("id"))
    u = m["usage"]
    models.add(m.get("model", "?"))
    tot["i"] += u.get("input_tokens", 0)
    tot["cw"] += u.get("cache_creation_input_tokens", 0)
    tot["cr"] += u.get("cache_read_input_tokens", 0)
    tot["o"] += u.get("output_tokens", 0)
  if not seen:
    continue
  fmt = lambda t: datetime.fromisoformat(t.replace("Z", "+00:00")).strftime("%Y-%m-%d %H:%M")
  print(f"| {f.stem[:8]} | {fmt(min(times))} | {fmt(max(times))} | {len(seen)} | {tot['i']:,} | "
        f"{tot['cw']:,} | {tot['cr']:,} | {tot['o']:,} | {', '.join(sorted(models))} |")
