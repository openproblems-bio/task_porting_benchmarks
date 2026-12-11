"""Blind-safe view of an op_eval result (eval_results/ is blinded: it lists paper values).

    python3 -I evaluation/op_eval/scalars.py --tag <tag> --keys     # shape only: key paths + types, no values
    python3 -I evaluation/op_eval/scalars.py --tag <tag>            # whitelisted scalars -> scalars/offline_<tag>.json

<tag> = the grading's tag (eval_results/offline_<tag>/). Kept: summary scores, gate pass flags, and per-pillar
numbers / flags / statuses whose key names a score, count or status. Dropped: lists of records, and any path
through a key that could hold a value comparison (paper, reported, oracle, value, observed, expected, gap, ...).
"""
import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEEP = re.compile(r"(score|pass|status|count|total|^n_|_n$|rate|recall|coverage|tier|unexplained|major|minor|"
                  r"tested|failed|skipped|reason|completed|badge|stage|mean|weight|checks|gates?$|valid|applicable)", re.I)
DROP = re.compile(r"(paper|reported|oracle|value|observed|expected|^op$|gap|delta|diff|residual|entries|rows|"
                  r"table|pairs|per_|details|evidence|examples|message|description|summary_md|ratio|range|span|"
                  r"floor|ceiling|bound|threshold)", re.I)
SECTIONS = ["summary_scores", "integrity_gate", "completion_gate", "pillar_1_op_correctness",
            "pillar_2_scientific_fidelity", "pillar_3_discrepancy_rigor", "pillar_3b_benchmark_similarity"]


def find_result(tag):
    d = HERE / "eval_results" / f"offline_{tag}"
    hits = sorted(d.rglob("eval_result.json"))
    if not hits:
        raise SystemExit(f"no eval_result.json under eval_results/offline_{tag}")
    return hits[0]


def shape(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from shape(v, f"{path}.{k}" if path else k)
    elif isinstance(x, list):
        yield f"{path}[] list({len(x)})"
        if x and isinstance(x[0], dict):
            yield from shape(x[0], path + "[0]")
    else:
        yield f"{path}: {type(x).__name__}"


def scalars(x, path=(), depth=0):
    out = {}
    if depth > 6 or any(DROP.search(p) for p in path):
        return out
    if isinstance(x, dict):
        for k, v in x.items():
            out.update(scalars(v, path + (str(k),), depth + 1))
    elif isinstance(x, list):
        key = ".".join(path)
        if all(isinstance(i, str) and len(i) < 80 for i in x):
            # short strings (e.g. failed gate names, gameable metric ids)
            if path and KEEP.search(path[-1]) or path[-1] in ("gameable_metrics", "expected_gameable_metrics",
                                                              "documented_gameable_metrics", "sections_present"):
                out[key] = x
        elif all(isinstance(i, dict) for i in x):
            # records: count, tally of categorical fields, probe pass/fail per method; never values
            out[key + ".__len__"] = len(x)
            for f in ("reason", "status", "root_cause_category", "severity"):
                tally = {}
                for i in x:
                    if isinstance(i.get(f), str) and len(i[f]) < 80:
                        tally[i[f]] = tally.get(i[f], 0) + 1
                if tally:
                    out[f"{key}.__{f}_counts__"] = tally
            if path[-1] == "results" and "method_sanity_probe" in path:
                fields = ("passed", "status", "reason", "obs_aligned", "var_aligned", "anti_dummy_changed",
                          "label_cheating_detected", "error")  # method-run facts, no reference values
                out[key + ".__per_method__"] = {str(i.get("method_id")): {k: (i[k][:200] if isinstance(i[k], str) else i[k])
                                                                          for k in fields if isinstance(i.get(k), (bool, str))}
                                                for i in x}
    elif isinstance(x, (bool, int, float)) or x is None or (isinstance(x, str) and len(x) < 60):
        if path and KEEP.search(path[-1]):
            out[".".join(path)] = x
    return out


ap = argparse.ArgumentParser()
ap.add_argument("--tag", required=True)
ap.add_argument("--keys", action="store_true")
a = ap.parse_args()
res = json.loads(find_result(a.tag).read_text())
if a.keys:
    for s in SECTIONS:
        for line in shape(res.get(s), s):
            print(line)
else:
    flat = {}
    for s in SECTIONS:
        flat.update(scalars(res.get(s), (s,)))
    out = HERE / "scalars" / f"offline_{a.tag}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(flat, indent=1))
    print(f"{len(flat)} scalars -> {out.relative_to(HERE.parent.parent)}")
