#!/usr/bin/env python3
"""PreToolUse hook: blind-to-results rule (CLAUDE.md). Denies Read / Grep / Glob / Bash calls
that would read result paths of the original code repo, listed in .claude/blind_paths.txt
(directory prefixes ending in '/', or globs; relative to the project root).

Best effort, not a sandbox: it checks paths named in the call and recursive searches rooted
above a blinded folder. Subagents run the same hooks. Fallback = the rule in CLAUDE.md.
Test: echo '{"tool_name":"Read","tool_input":{"file_path":"external/orig/plots/x.pdf"}}' | blind_guard.py
"""
import fnmatch
import json
import os
import re
import shlex
import sys

root = os.environ.get("CLAUDE_PROJECT_DIR") or os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    lines = open(os.path.join(root, ".claude", "blind_paths.txt")).read().splitlines()
except FileNotFoundError:
    sys.exit(0)
pats = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
prefixes = [p.rstrip("/") for p in pats if p.endswith("/")]
globs = [p for p in pats if not p.endswith("/")]

try:
    data = json.load(sys.stdin)
except Exception:
    sys.exit(0)
tool, inp = data.get("tool_name", ""), data.get("tool_input") or {}
cwd = data.get("cwd") or root


def rel(path):
    a = os.path.normpath(os.path.join(cwd, os.path.expanduser(path)))
    r = os.path.relpath(a, root)
    return None if r.startswith("..") else r


def blinded(r):
    if r is None:
        return False
    if any(r == p or r.startswith(p + "/") for p in prefixes):
        return True
    return any(fnmatch.fnmatch(r, g) or fnmatch.fnmatch(r, g.replace("**/", "")) for g in globs)


def search_hits_blinded(r, file_glob=None):
    """A recursive search rooted at r (project-relative dir) would read blinded files."""
    if r is None:
        return False
    if blinded(r):
        return True
    base = "" if r == "." else r + "/"
    for p in prefixes:
        if (p + "/").startswith(base):
            if file_glob is None:
                return True
            for _, _, files in os.walk(os.path.join(root, p)):
                if any(fnmatch.fnmatch(f, file_glob) for f in files):
                    return True
    for g in globs:
        gbase = g.split("**")[0].rstrip("/")
        if not ((gbase + "/").startswith(base) or r.startswith(gbase)):
            continue
        name_pat = os.path.basename(g)
        if file_glob is not None and not fnmatch.fnmatch("x" + os.path.splitext(g)[1], file_glob):
            continue
        walk_root = os.path.join(root, gbase if len(gbase) > len(r) else r)
        for d, _, files in os.walk(walk_root):
            if any(fnmatch.fnmatch(f, name_pat) for f in files):
                return True
    return False


def deny(why):
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse", "permissionDecision": "deny",
        "permissionDecisionReason": f"Blind-to-results rule (CLAUDE.md, .claude/blind_paths.txt): {why}. "
                                    "Read code and methods only; narrow the path or exclude the result folders."}}))
    sys.exit(0)


if tool == "Read":
    r = rel(inp.get("file_path", ""))
    if blinded(r):
        deny(f"{r} is a result path")
elif tool in ("Grep", "Glob"):
    r = rel(inp.get("path") or ".")
    g = inp.get("glob") or (f"*.{inp['type']}" if inp.get("type") else None)
    if tool == "Glob":
        # listing names is fine; only a Glob that names a blinded file pattern is denied
        pat = inp.get("pattern", "")
        if blinded(rel(os.path.join(inp.get("path") or ".", pat.replace("**/", "")))):
            deny(f"glob {pat} targets result files")
    elif search_hits_blinded(r, g):
        deny(f"search rooted at {r} would read result folders")
elif tool == "Bash":
    cmd = inp.get("command", "")
    try:
        toks = shlex.split(cmd, comments=False)
    except ValueError:
        toks = cmd.split()
    paths = [t for t in toks if ("/" in t or os.path.exists(os.path.join(cwd, t))) and not t.startswith("-")]
    for t in paths:
        if blinded(rel(t)):
            deny(f"command names result path {t}")
    recursive = re.search(r"\b(grep|egrep|zgrep)\b[^|;&]*\s-[a-zA-Z]*[rR]|\brg\b|\bag\b", cmd)
    excluded = re.search(r"--exclude-dir|--glob\s+['\"]?!|-g\s+['\"]?!", cmd)
    if recursive and not excluded:
        for t in (paths or ["."]):
            r = rel(t)
            if r is not None and os.path.isdir(os.path.join(root, r)) and search_hits_blinded(r):
                deny(f"recursive search over {r} would read result folders")
sys.exit(0)
