"""Build the op_eval private oracle + a paramset-aware score table for task_ambient_correction v1.

Outputs (paths given on the command line):
  --oracle-out   reported_results.json  (op_eval parity format: rankings[dataset x metric] -> entries[method])
  --scores-out   scores_by_paramset.csv (dataset_id, normalization_id, method_id, metric_id, metric_value)
  --provenance   provenance.yaml        (input/output sha256 + id mappings)

Why the score table: op_eval's parity evaluator groups OP scores by (dataset, metric, method_id) and
ignores `paramset_name`. Our run has two DecontX paramsets under method_id `decontx`, which the paper
reports as two methods. Without the split they would be averaged, and their spread would widen the
value tolerance. The table only renames ids (`decontx` -> `decontx_<paramset>`); values are copied as-is.

Paper values come from the reproduction step's comparison_values.csv (column value_paper), which
plot_reproduction.R extracted from external/scRNA-seq_Contamination/Analysis/files/benchmark_metrics.RDS.

usage: python3 -I build_oracle.py --paper-table <comparison_values.csv> --score-uns <score_uns.yaml>
         --oracle-out <reported_results.json> --scores-out <scores.csv> --provenance <provenance.yaml>
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
from collections import defaultdict

import yaml

DATASET_PREFIX = "janssen2023_kidney_"  # paper replicate rep1 -> janssen2023_kidney_rep1
# paper method2 -> OP method id (DecontX split by paramset, see module docstring)
METHOD = {
    "raw": "no_correction",
    "SoupX": "soupx",
    "CellBender": "cellbender",
    "DecontX_default": "decontx_resDefault_emptyFalse",
    "DecontX_background": "decontx_resDefault_emptyTrue",
}
# paper metric -> OP metric id
METRIC = {
    "tau": "kendall_tau",
    "rmsle": "rmsle",
    "kNN_overlap": "knn_overlap",
    "lfc": "lfc",
    "expression_fraction": "expression_fraction",
    "log_ratio_expression": "log_ratio_expression",
}
# direction as in the paper's figure scripts (same rule as plot_reproduction.R best_paper)
MINIMIZE = {"rmsle", "expression_fraction"}
# methods whose paramsets the paper reports as separate methods
SPLIT_BY_PARAMSET = {"decontx"}


def sha256(path):
  h = hashlib.sha256()
  with open(path, "rb") as fh:
    for chunk in iter(lambda: fh.read(1 << 20), b""):
      h.update(chunk)
  return h.hexdigest()


def as_float(text):
  if text in (None, "", "NA", "NaN", "nan"):
    return None
  v = float(text)
  return v if math.isfinite(v) else None


def build_reported(paper_table):
  groups = defaultdict(list)
  with open(paper_table, newline="") as fh:
    for row in csv.DictReader(fh):
      if row["method2"] not in METHOD or row["metric"] not in METRIC:
        raise SystemExit(f"unmapped paper label: {row['method2']!r} / {row['metric']!r}")
      key = (DATASET_PREFIX + row["replicate"], METRIC[row["metric"]])
      groups[key].append({"method_id": METHOD[row["method2"]], "value": as_float(row["value_paper"])})
  rankings = []
  for (dataset_id, metric_id), entries in sorted(groups.items()):
    ids = [e["method_id"] for e in entries]
    if len(ids) != len(set(ids)):
      raise SystemExit(f"duplicate method in paper table for {dataset_id}/{metric_id}")
    rankings.append({
        "dataset_id": dataset_id,
        "metric_id": metric_id,
        "split": "default",
        "maximize": metric_id not in MINIMIZE,
        "entries": sorted(entries, key=lambda e: e["method_id"]),
    })
  return {"rankings": rankings, "method_tiers": {"top": [], "median": [], "bottom": []}}


def build_scores(score_uns):
  records = yaml.safe_load(open(score_uns)) or []
  out = []
  for rec in records:
    mid = rec["method_id"]
    if mid in SPLIT_BY_PARAMSET and rec.get("paramset_name"):
      mid = f"{mid}_{rec['paramset_name']}"
    for metric_id, value in zip(rec["metric_ids"], rec["metric_values"]):
      out.append({
          "dataset_id": rec["dataset_id"],
          "normalization_id": rec.get("normalization_id") or "default",
          "method_id": mid,
          "metric_id": metric_id,
          "metric_value": "" if value is None else value,
      })
  keys = [(r["dataset_id"], r["method_id"], r["metric_id"]) for r in out]
  if len(keys) != len(set(keys)):
    raise SystemExit("score table still has duplicate (dataset, method, metric) keys")
  return out


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--paper-table", required=True)
  ap.add_argument("--score-uns", required=True)
  ap.add_argument("--oracle-out", required=True)
  ap.add_argument("--scores-out", required=True)
  ap.add_argument("--provenance", required=True)
  a = ap.parse_args()

  reported = build_reported(a.paper_table)
  os.makedirs(os.path.dirname(os.path.abspath(a.oracle_out)), exist_ok=True)
  with open(a.oracle_out, "w") as fh:
    json.dump(reported, fh, indent=2)
    fh.write("\n")

  scores = build_scores(a.score_uns)
  os.makedirs(os.path.dirname(os.path.abspath(a.scores_out)), exist_ok=True)
  with open(a.scores_out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(scores[0]))
    w.writeheader()
    w.writerows(scores)

  prov = {
      "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
      "script": os.path.relpath(__file__),
      "inputs": {a.paper_table: sha256(a.paper_table), a.score_uns: sha256(a.score_uns)},
      "outputs": {a.oracle_out: sha256(a.oracle_out), a.scores_out: sha256(a.scores_out)},
      "n_rankings": len(reported["rankings"]),
      "n_paper_entries": sum(len(g["entries"]) for g in reported["rankings"]),
      "n_score_rows": len(scores),
      "method_map": METHOD,
      "metric_map": METRIC,
      "minimize": sorted(MINIMIZE),
      "split_by_paramset": sorted(SPLIT_BY_PARAMSET),
  }
  with open(a.provenance, "w") as fh:
    yaml.safe_dump(prov, fh, sort_keys=False)
  print(f"rankings={prov['n_rankings']} paper_entries={prov['n_paper_entries']} score_rows={prov['n_score_rows']}")


if __name__ == "__main__":
  main()
