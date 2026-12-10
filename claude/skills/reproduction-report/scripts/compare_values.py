"""Pair the original publication's scores with the port's and compute agreement tables.

Inputs: two long CSVs (original, port) with columns  group, method, metric, value
  group  = the unit a figure compares within (dataset, replicate, split, ...)
  method = method / setting label in a shared vocabulary (map ids before calling this)
Outputs in --out:
  comparison_values.csv   one row per (group, method, metric) present in both, with value and
                          delta (effect vs the baseline method) for both sources, diff, rel_diff,
                          delta_sign_agrees
  comparison_ranking.csv  per (metric, group): Spearman over methods, same order, best method
  comparison_summary.csv  per metric: n, Pearson, Spearman, median/max |rel diff|, sign
                          agreement, mean within-group Spearman, same order / same best counts

Deltas follow the original's own definition: pass --baseline (method label) to get
value - value(baseline) per group x metric; metrics in --delta_is_value use the value itself
(e.g. error metrics that have no baseline). --lower_is_better decides the "best" method.

usage: python -I compare_values.py --original o.csv --port p.csv --out dir \
         [--baseline raw] [--delta_is_value m1,m2] [--lower_is_better m1,m3]
"""
import argparse
import os

import numpy as np
import pandas as pd


def with_delta(df, baseline, delta_is_value):
  df = df.copy()
  df["delta"] = np.nan
  for (g, m), sub in df.groupby(["group", "metric"]):
    if m in delta_is_value:
      df.loc[sub.index, "delta"] = sub["value"]
    elif baseline is not None and (sub["method"] == baseline).any():
      df.loc[sub.index, "delta"] = sub["value"] - sub.loc[sub["method"] == baseline, "value"].iloc[0]
  return df


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--original", required=True)
  ap.add_argument("--port", required=True)
  ap.add_argument("--out", required=True)
  ap.add_argument("--baseline")
  ap.add_argument("--delta_is_value", default="")
  ap.add_argument("--lower_is_better", default="")
  a = ap.parse_args()
  div = set(filter(None, a.delta_is_value.split(",")))
  lower = set(filter(None, a.lower_is_better.split(",")))
  os.makedirs(a.out, exist_ok=True)

  key = ["group", "method", "metric"]
  o = with_delta(pd.read_csv(a.original), a.baseline, div)
  p = with_delta(pd.read_csv(a.port), a.baseline, div)
  v = o[key + ["value", "delta"]].merge(p[key + ["value", "delta"]], on=key, suffixes=("_original", "_port"))
  v = v.dropna(subset=["value_original", "value_port"])
  v["diff"] = v["value_port"] - v["value_original"]
  v["rel_diff"] = v["diff"] / v["value_original"].abs()
  defined = ~v["metric"].isin(div) & (v["method"] != a.baseline) & v["delta_original"].notna() & v["delta_port"].notna()
  v["delta_sign_agrees"] = np.where(defined, np.sign(v["delta_original"]) == np.sign(v["delta_port"]), np.nan)
  v.loc[~defined, "delta_sign_agrees"] = np.nan
  v = v.sort_values(key)
  v.to_csv(os.path.join(a.out, "comparison_values.csv"), index=False)

  rows = []
  for (m, g), sub in v.groupby(["metric", "group"]):
    sign = -1 if m in lower else 1
    rows.append({"metric": m, "group": g, "n_methods": len(sub),
                 "spearman": sub["value_original"].corr(sub["value_port"], method="spearman") if len(sub) >= 3 else np.nan,
                 "same_order": bool((sub["value_original"].rank() == sub["value_port"].rank()).all()),
                 "best_original": sub.loc[(sign * sub["value_original"]).idxmax(), "method"],
                 "best_port": sub.loc[(sign * sub["value_port"]).idxmax(), "method"]})
  r = pd.DataFrame(rows)
  r["same_best"] = r["best_original"] == r["best_port"]
  r.to_csv(os.path.join(a.out, "comparison_ranking.csv"), index=False)

  rows = []
  for m, sub in v.groupby("metric"):
    rs = r[r["metric"] == m]
    sg = sub["delta_sign_agrees"].dropna()
    rows.append({"metric": m, "n": len(sub),
                 "pearson": sub["value_original"].corr(sub["value_port"]),
                 "spearman": sub["value_original"].corr(sub["value_port"], method="spearman"),
                 "median_abs_rel_diff": sub["rel_diff"].abs().median(),
                 "max_abs_rel_diff": sub["rel_diff"].abs().max(),
                 "delta_sign_agreement": sg.astype(float).mean() if len(sg) else np.nan,
                 "mean_within_group_spearman": rs["spearman"].mean(),
                 "same_order_groups": int(rs["same_order"].sum()), "same_best_groups": int(rs["same_best"].sum()),
                 "n_groups": len(rs)})
  s = pd.DataFrame(rows)
  s.to_csv(os.path.join(a.out, "comparison_summary.csv"), index=False)
  print(s.to_string(index=False, float_format=lambda x: f"{x:.3g}"))


if __name__ == "__main__":
  main()
