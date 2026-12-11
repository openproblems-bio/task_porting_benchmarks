"""Build the op_eval inputs for task_genetic_perturbation_prediction v1 (Ahlmann-Eltze et al. 2025).

Outputs (paths given on the command line):
  --oracle-out   reported_results.json  (op_eval parity format: rankings[dataset x metric] -> entries[method])
  --scores-out   scores_paired.csv      (dataset_id, normalization_id, method_id, metric_id, metric_value)
  --combined-run <dir>                  one results dir for --smoke-results-dir: results/score_uns.yaml
                                        (both runs concatenated, values as-is), trace.txt (merged, one header),
                                        report/<run>/quality_control.json (each run's platform QC)
  --provenance   provenance.yaml        (input/output sha256 + id mappings + counts)

Paper and port values both come from the reproduction report's paired_means.csv
(evaluation/test_subsets/results_<tag>/), which pair.py builds: original seed 1, held-out perturbations
present in both sources and for every compared method, the paper's conventions (Pearson delta of a constant
prediction undefined; LM on doubles and CPA on single data not compared; TPR-FDP area = mean TPR on the
101-point FDP grid). Column `original` -> oracle, column `port` -> score table. So the score table is the
like-for-like comparison; the combined run's score_uns.yaml keeps the raw platform scores
(all held-out perturbations, linear_model paramsets under one method id, which op_eval averages).

Why a separate score table: op_eval groups scores by (dataset, metric, method_id) and ignores
paramset_name (SUITE_FEEDBACK #1 of the ambient port); linear_model has 7 paramsets, of which only
`linear_model_training` is in the paper's main figure.

The agent that wrote this is blind to the paper's values: the script prints counts only.

usage: python3 -I build_oracle.py --paired-means <paired_means.csv> --run <run dir> [--run ...]
         --oracle-out <json> --scores-out <csv> --combined-run <dir> --provenance <yaml>
"""
import argparse
import csv
import datetime
import hashlib
import json
import math
import os
import shutil

import yaml

DATASET = {"norman_from_scfoundation": "norman_scfoundation_subset", "adamson": "adamson2016_subset"}
# original label -> port id (paramset-qualified where the port has paramsets)
METHOD = {
    "no_change": "no_change",
    "additive_model": "additive",
    "mean": "mean_baseline",
    "lpm_selftrained": "linear_model_training",
    "gears": "gears",
    "cpa": "cpa",
    "scgpt": "scgpt",
    "uce": "uce",
    "geneformer": "geneformer",
    "scfoundation": "scfoundation",
    "scbert": "scbert",
}
METRIC = {"l2": "l2", "pearson_delta": "pearson_delta", "pearson": "pearson", "tpr_fdp_auc": "interaction_tpr_fdp_auc"}
MINIMIZE = {"l2"}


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


def read_paired(path):
  rows, skipped = [], 0
  with open(path, newline="") as fh:
    for r in csv.DictReader(fh):
      for col, table in (("dataset", DATASET), ("method", METHOD), ("metric", METRIC)):
        if r[col] not in table:
          raise SystemExit(f"unmapped label in column {col!r}: {r[col]!r}")
      orig, port = as_float(r["original"]), as_float(r["port"])
      if orig is None:  # undefined in the paper (e.g. Pearson delta of No Change): not part of the oracle
        skipped += 1
        continue
      rows.append(dict(dataset_id=DATASET[r["dataset"]], method_id=METHOD[r["method"]],
                       metric_id=METRIC[r["metric"]], original=orig, port=port))
  return rows, skipped


def build_reported(rows):
  groups = {}
  for r in rows:
    groups.setdefault((r["dataset_id"], r["metric_id"]), []).append({"method_id": r["method_id"], "value": r["original"]})
  rankings = []
  for (dataset_id, metric_id), entries in sorted(groups.items()):
    ids = [e["method_id"] for e in entries]
    if len(ids) != len(set(ids)):
      raise SystemExit(f"duplicate method for {dataset_id}/{metric_id}")
    rankings.append({"dataset_id": dataset_id, "metric_id": metric_id, "split": "default",
                     "maximize": metric_id not in MINIMIZE,
                     "entries": sorted(entries, key=lambda e: e["method_id"])})
  return {"rankings": rankings, "method_tiers": {"top": [], "median": [], "bottom": []}}


def build_scores(rows):
  return [dict(dataset_id=r["dataset_id"], normalization_id="log_cp10k", method_id=r["method_id"],
               metric_id=r["metric_id"], metric_value="" if r["port"] is None else r["port"]) for r in rows]


def build_combined(runs, out):
  if os.path.exists(out):
    shutil.rmtree(out)
  os.makedirs(os.path.join(out, "results"))
  records, header, trace_rows = [], None, []
  for run in runs:
    records += yaml.safe_load(open(os.path.join(run, "results", "score_uns.yaml"))) or []
    with open(os.path.join(run, "trace.txt")) as fh:
      lines = fh.read().splitlines()
    if header is None:
      header = lines[0]
    elif lines[0] != header:
      raise SystemExit(f"trace header differs in {run}")
    trace_rows += [l for l in lines[1:] if l.strip()]
    qc = os.path.join(run, "report", "quality_control.json")
    if os.path.isfile(qc):
      d = os.path.join(out, "report", os.path.basename(run))
      os.makedirs(d)
      shutil.copy(qc, d)
  # the other results/*.yaml of the platform output: dataset_uns concatenated, the rest copied verbatim from the
  # first run (method_configs.yaml holds Groovy-tagged YAML that safe_load can't read)
  dsu = []
  for r in runs:
    dsu += yaml.safe_load(open(os.path.join(r, "results", "dataset_uns.yaml"))) or []
  with open(os.path.join(out, "results", "dataset_uns.yaml"), "w") as fh:
    yaml.safe_dump(dsu, fh, sort_keys=False)
  for name in ("method_configs.yaml", "metric_configs.yaml", "task_info.yaml"):
    src = os.path.join(runs[0], "results", name)
    if os.path.isfile(src):
      shutil.copy(src, os.path.join(out, "results", name))
  with open(os.path.join(out, "results", "score_uns.yaml"), "w") as fh:
    yaml.safe_dump(records, fh, sort_keys=False)
  with open(os.path.join(out, "trace.txt"), "w") as fh:
    fh.write("\n".join([header] + trace_rows) + "\n")
  return len(records), len(trace_rows)


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--paired-means", required=True)
  ap.add_argument("--run", action="append", required=True)
  ap.add_argument("--oracle-out", required=True)
  ap.add_argument("--scores-out", required=True)
  ap.add_argument("--combined-run", required=True)
  ap.add_argument("--provenance", required=True)
  a = ap.parse_args()

  rows, skipped = read_paired(a.paired_means)
  reported = build_reported(rows)
  os.makedirs(os.path.dirname(os.path.abspath(a.oracle_out)), exist_ok=True)
  with open(a.oracle_out, "w") as fh:
    json.dump(reported, fh, indent=2)
    fh.write("\n")

  scores = build_scores(rows)
  os.makedirs(os.path.dirname(os.path.abspath(a.scores_out)), exist_ok=True)
  with open(a.scores_out, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=list(scores[0]))
    w.writeheader()
    w.writerows(scores)

  n_records, n_trace = build_combined([os.path.abspath(r) for r in a.run], a.combined_run)

  prov = {
      "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
      "script": os.path.abspath(__file__),
      "inputs": {a.paired_means: sha256(a.paired_means),
                 **{os.path.join(r, "results", "score_uns.yaml"): sha256(os.path.join(r, "results", "score_uns.yaml"))
                    for r in a.run}},
      "outputs": {a.oracle_out: sha256(a.oracle_out), a.scores_out: sha256(a.scores_out),
                  os.path.join(a.combined_run, "results", "score_uns.yaml"):
                    sha256(os.path.join(a.combined_run, "results", "score_uns.yaml"))},
      "n_rankings": len(reported["rankings"]),
      "n_paper_entries": sum(len(g["entries"]) for g in reported["rankings"]),
      "n_skipped_undefined_in_paper": skipped,
      "n_paired_score_rows": len(scores),
      "n_combined_score_records": n_records,
      "n_combined_trace_rows": n_trace,
      "dataset_map": DATASET,
      "method_map": METHOD,
      "metric_map": METRIC,
      "minimize": sorted(MINIMIZE),
  }
  with open(a.provenance, "w") as fh:
    yaml.safe_dump(prov, fh, sort_keys=False)
  print(f"rankings={prov['n_rankings']} paper_entries={prov['n_paper_entries']} "
        f"skipped_undefined={skipped} paired_rows={len(scores)} combined_records={n_records} trace_rows={n_trace}")


if __name__ == "__main__":
  main()
