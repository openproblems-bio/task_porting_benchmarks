#!/usr/bin/env python3
"""Decision log + automatic mode (op-port-workflow SKILL.md, "Automatic mode").

usage (run from the project root, where notes/ lives):
  decisions.py mode                      print the mode (interactive | automatic)
  decisions.py mode automatic            switch mode (writes notes/MODE)
  decisions.py add --decision "..." --why "..." [--alternatives "..."]
                   [--kind faithful|forced|local|user] [--deviation A13]
                   [--question "what the user would have been asked"]
  decisions.py checkin                   markdown list for the check-in: every decision still
                                         "to review" (numbered D<n>) + open questions
  decisions.py resolve D7 [--note "..."] mark D7 reviewed by the user (keeps it as decided)

Kinds (automatic mode; the default kind is `faithful`):
  faithful  matches the original benchmark although it is not ideal (quirk, leak, bug kept)
  forced    the original cannot run as is in OP; nearest feasible behaviour chosen
  local     neither original nor OP decides it; smallest reversible choice
  user      decided by the user (interactive)
Rows live in notes/DECISIONS.md (table: Date | Decision | Why | Alternatives | By).
"""
import argparse
import datetime
import os
import re
import sys

NOTES = os.environ.get("PORT_NOTES", "notes")
DEC = os.path.join(NOTES, "DECISIONS.md")
QUE = os.path.join(NOTES, "QUESTIONS.md")
MODE = os.path.join(NOTES, "MODE")
HEADER = ("# Decisions\n\n| Date | Decision | Why | Alternatives | By (user / Claude, to review) |\n"
          "|---|---|---|---|---|\n")


def get_mode():
    try:
        return open(MODE).read().strip() or "interactive"
    except FileNotFoundError:
        return "interactive"


def cell(s):
    return (s or "—").replace("|", "\\|").replace("\n", " ").strip()


def rows():
    if not os.path.exists(DEC):
        return []
    out = []
    for line in open(DEC):
        if line.startswith("|") and not line.startswith("|---") and not line.startswith("| Date"):
            out.append(line.rstrip("\n"))
    return out


def split(row):
    return [c.strip() for c in re.split(r"(?<!\\)\|", row.strip())[1:-1]]


p = argparse.ArgumentParser()
sub = p.add_subparsers(dest="cmd", required=True)
m = sub.add_parser("mode"); m.add_argument("value", nargs="?", choices=["interactive", "automatic"])
a = sub.add_parser("add")
a.add_argument("--decision", required=True); a.add_argument("--why", required=True)
a.add_argument("--alternatives", default=""); a.add_argument("--deviation", default="")
a.add_argument("--kind", choices=["faithful", "forced", "local", "user"])
a.add_argument("--question", default="")
sub.add_parser("checkin")
r = sub.add_parser("resolve"); r.add_argument("id"); r.add_argument("--note", default="")
args = p.parse_args()

if args.cmd == "mode":
    if args.value:
        os.makedirs(NOTES, exist_ok=True)
        open(MODE, "w").write(args.value + "\n")
    print(get_mode())

elif args.cmd == "add":
    mode = get_mode()
    kind = args.kind or ("faithful" if mode == "automatic" else "local")
    if kind == "user":
        by = "user"
    else:
        by = f"auto ({kind}), to review" if mode == "automatic" else f"Claude ({kind}), to review"
    decision = args.decision + (f" [DEVIATIONS {args.deviation}]" if args.deviation else "")
    if args.question:
        decision += f" — question not asked: {args.question}"
    if not os.path.exists(DEC):
        os.makedirs(NOTES, exist_ok=True)
        open(DEC, "w").write(HEADER)
    line = f"| {datetime.date.today()} | {cell(decision)} | {cell(args.why)} | {cell(args.alternatives)} | {by} |\n"
    with open(DEC, "a") as f:
        f.write(line)
    print(f"D{len(rows())}: {by}")

elif args.cmd == "checkin":
    pending = [(i + 1, split(rw)) for i, rw in enumerate(rows()) if "to review" in rw]
    groups = {}
    for i, c in pending:
        k = re.search(r"\((faithful|forced|local)\)", c[4] if len(c) > 4 else "")
        groups.setdefault(k.group(1) if k else "other", []).append((i, c))
    titles = {"faithful": "Matched the original although not ideal (keep, or improve?)",
              "forced": "Original not possible as is: nearest feasible choice (OK?)",
              "local": "Small local choices (defaults)", "other": "Other"}
    print(f"## Possible decisions to make ({len(pending)} decided without you, awaiting review)\n")
    for k in ["faithful", "forced", "local", "other"]:
        if k not in groups:
            continue
        print(f"### {titles[k]}")
        for i, c in groups[k]:
            alt = f" Alternatives: {c[3]}." if len(c) > 3 and c[3] not in ("", "—") else ""
            print(f"- **D{i}** ({c[0]}) {c[1]} — *why:* {c[2]}.{alt}")
        print()
    if os.path.exists(QUE):
        openq = [rw for rw in open(QUE) if rw.startswith("|") and re.search(r"\|\s*open[^|]*\|\s*$", rw)]
        if openq:
            print(f"### Blocked on you ({len(openq)} open questions)")
            for rw in openq:
                c = split(rw)
                print(f"- **Q{c[0]}** {c[1]} (meanwhile: {c[2]})")
    print(f"\nResolve with: decisions.py resolve D<n> [--note ...]; change course by telling Claude.")

elif args.cmd == "resolve":
    n = int(args.id.lstrip("Dd"))
    lines = open(DEC).read().split("\n")
    idx = [j for j, l in enumerate(lines) if l.startswith("|") and not l.startswith("|---") and not l.startswith("| Date")]
    j = idx[n - 1]
    note = f": {args.note}" if args.note else ""
    lines[j] = lines[j].replace("to review", f"reviewed by user {datetime.date.today()}{cell(note) if note else ''}")
    open(DEC, "w").write("\n".join(lines))
    print(lines[j])
