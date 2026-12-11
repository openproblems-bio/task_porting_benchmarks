#!/usr/bin/env python3
"""Control separation check on a finished workflow run (SKILL.md section 5).

usage: python3 check_controls.py <task_repo> <run_results_dir> [--min-gap 0.1]
  <run_results_dir>: the folder holding score_uns.yaml (e.g. temp/results/<run>/results)

Control type and metric direction come from the task's src/ configs:
  - control_methods/*/config.vsh.yaml: summary contains "positive" or "negative"
  - metrics/*/config.vsh.yaml: info.metrics[].maximize
Per dataset x metric:
  FAIL  a control has a null value while some method has a value
  FAIL  the positive control is not better than every negative control
  WARN  relative gap (pos - best neg) / (|pos| + |best neg|) < --min-gap
  WARN  all values null (metric not applicable to this dataset?)
  INFO  methods scoring outside the [negative, positive] range
Exit 1 on any FAIL. Prints control values (controls are not results of the paper).
"""
import argparse
import glob
import math
import os
import sys
from collections import defaultdict

import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from checklib import Checker  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("task_repo")
p.add_argument("results_dir")
p.add_argument("--min-gap", type=float, default=0.1)
a = p.parse_args()

controls = {}
for f in glob.glob(os.path.join(a.task_repo, "src/control_methods/*/config.vsh.yaml")):
    cfg = yaml.safe_load(open(f))
    s = (cfg.get("summary") or "").lower()
    kind = "positive" if "positive" in s else "negative" if "negative" in s else None
    controls[cfg["name"]] = kind
maximize = {}
for f in glob.glob(os.path.join(a.task_repo, "src/metrics/*/config.vsh.yaml")):
    cfg = yaml.safe_load(open(f))
    for m in (cfg.get("info") or {}).get("metrics", []):
        maximize[m["name"]] = bool(m.get("maximize"))

c = Checker()
c.group("controls/config")
for name, kind in sorted(controls.items()):
    c.check(kind is not None, f"{name}: summary states positive or negative control")
c.check(any(k == "positive" for k in controls.values()), "at least one positive control")
c.check(any(k == "negative" for k in controls.values()), "at least one negative control")

scores = yaml.safe_load(open(os.path.join(a.results_dir, "score_uns.yaml")))
# (dataset, metric) -> {method_or_paramset: value}
table = defaultdict(dict)
for s in scores:
    run = s.get("paramset_name") or s["method_id"]
    for mid, v in zip(s["metric_ids"], s["metric_values"]):
        v = None if v is None or (isinstance(v, float) and not math.isfinite(v)) else float(v)
        table[(s["dataset_id"], mid)][(s["method_id"], run)] = v

for (ds, metric), vals in sorted(table.items()):
    c.group(f"{ds}/{metric}")
    if metric not in maximize:
        c.check(False, "metric direction unknown (not in any metrics config)", warn=True)
        continue
    sign = 1 if maximize[metric] else -1
    if all(v is None for v in vals.values()):
        c.check(False, "all values null (metric not applicable to this dataset?)", warn=True)
        continue
    pos = {r: v for (m, r), v in vals.items() if controls.get(m) == "positive"}
    neg = {r: v for (m, r), v in vals.items() if controls.get(m) == "negative"}
    for r, v in {**pos, **neg}.items():
        c.check(v is not None, f"control {r} has a value ({v})")
    pos_v = [v for v in pos.values() if v is not None]
    neg_v = [v for v in neg.values() if v is not None]
    if not pos_v or not neg_v:
        continue
    worst_pos = min(pos_v, key=lambda v: sign * v)
    best_neg = max(neg_v, key=lambda v: sign * v)
    better = sign * (worst_pos - best_neg) > 0
    c.check(better, f"positive ({worst_pos:.4g}) better than every negative (best {best_neg:.4g}), maximize={maximize[metric]}")
    if better:
        gap = abs(worst_pos - best_neg) / (abs(worst_pos) + abs(best_neg) + 1e-12)
        c.check(gap >= a.min_gap, f"relative gap {gap:.2f} >= {a.min_gap}", warn=True)
    lo, hi = sorted([worst_pos, best_neg])
    outside = [r for (m, r), v in vals.items() if m not in controls and v is not None and not lo <= v <= hi]
    if outside:
        c.info(f"outside the control range: {', '.join(sorted(outside))}")

sys.exit(c.done())
