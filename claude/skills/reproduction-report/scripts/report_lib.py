"""Helpers for script-rendered, self-contained HTML reports (no values typed by hand).

Import from the report script of a port:
    sys.path.insert(0, ".claude/skills/reproduction-report/scripts"); import report_lib as R
Only pandas + PyYAML needed (e.g. the openproblems/base_python image).

  R.table(df, cols, header, row_class)  HTML table; numbers formatted to 3 significant digits
  R.figure(path, title, caption)        embedded PNG (base64), so the HTML is one file
  R.pair(left, right, ...)              two PNGs side by side (original | port)
  R.verdict(row, rule)                  strong / moderate / weak from a stated rule
  R.trace_summary(run_dirs)             tasks, failures, wall clock, slowest processes from Nextflow traces
  R.provenance_table(dict)              key/value table
  R.page(title, body)                   full HTML document with the CSS below
"""
import base64
import glob
import html
import os
import re

import pandas as pd
import yaml

CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;max-width:1150px;margin:2em auto;padding:0 1em;color:#222;line-height:1.45}
h1{font-size:1.6em;margin-bottom:.2em} h2{margin-top:1.8em;border-bottom:1px solid #ddd;padding-bottom:.2em} h3{margin-top:1.3em}
table{border-collapse:collapse;font-size:.86em;margin:.6em 0} th,td{border:1px solid #ddd;padding:.25em .55em;text-align:right}
th{background:#f4f4f4} td:first-child,th:first-child{text-align:left} .left td{text-align:left}
.strong{background:#e3f4e6} .moderate{background:#fff4d6} .weak{background:#fbe3e1}
.meta{color:#555;font-size:.9em} figure{margin:1.2em 0} figure img{max-width:100%;border:1px solid #eee}
figcaption{font-size:.88em;color:#444;margin-top:.3em} code{background:#f4f4f4;padding:0 .2em}
details{margin:.6em 0} summary{cursor:pointer;font-weight:600}
.pair{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:start} .pair figure{margin:0} .pair figcaption{text-align:center;font-weight:600}
.note{background:#f7f7f9;border-left:4px solid #999;padding:.5em .9em;margin:.8em 0}
"""

# Default verdict rule; state it in the report (it is a parameter, not a result).
RULE = {"strong_r": 0.95, "strong_sign": 0.9, "moderate_r": 0.8}


def esc(x):
  return html.escape(str(x))


def fmt(x, digits=3):
  if x is None or (isinstance(x, float) and pd.isna(x)):
    return "–"
  if isinstance(x, (bool,)) or str(x) in ("True", "False"):
    return "yes" if str(x) == "True" else "no"
  if isinstance(x, str):
    return esc(x)
  try:
    v = float(x)
  except (TypeError, ValueError):
    return esc(x)
  if isinstance(x, (int,)) or (hasattr(x, "dtype") and "int" in str(x.dtype)):
    return f"{int(v):d}"
  return f"{v:.{digits}g}"


def pct(x):
  return "–" if x is None or pd.isna(x) else f"{100 * x:.0f}%"


def table(df, cols, header=None, row_class=None, cls=""):
  header = header or cols
  out = [f'<table class="{cls}"><tr>' + "".join(f"<th>{esc(h)}</th>" for h in header) + "</tr>"]
  for _, r in df.iterrows():
    c = f' class="{row_class(r)}"' if row_class else ""
    out.append(f"<tr{c}>" + "".join(f"<td>{fmt(r[k])}</td>" for k in cols) + "</tr>")
  out.append("</table>")
  return "\n".join(out)


def data_uri(path):
  with open(path, "rb") as f:
    return "data:image/png;base64," + base64.b64encode(f.read()).decode()


def figure(path, title, caption=""):
  if not os.path.exists(path):
    return ""
  return (f'<figure><h3>{esc(title)}</h3><img src="{data_uri(path)}" alt="{esc(title)}">'
          f'<figcaption>{esc(caption)}</figcaption></figure>')


def pair(left, right, title, caption="", left_label="Original", right_label="Port"):
  """Two PNGs side by side; returns '' if either is missing (say so in the report)."""
  if not (os.path.exists(left) and os.path.exists(right)):
    return ""
  return (f'<h3>{esc(title)}</h3><div class="pair">'
          f'<figure><img src="{data_uri(left)}" alt="{esc(left_label)}"><figcaption>{esc(left_label)}</figcaption></figure>'
          f'<figure><img src="{data_uri(right)}" alt="{esc(right_label)}"><figcaption>{esc(right_label)}</figcaption></figure>'
          f'</div><p class="meta">{esc(caption)}</p>')


def verdict(row, rule=RULE):
  """row needs 'pearson' and 'delta_sign_agreement' (NaN if not defined)."""
  sign = row.get("delta_sign_agreement")
  if row["pearson"] >= rule["strong_r"] and (sign is None or pd.isna(sign) or sign >= rule["strong_sign"]):
    return "strong"
  if row["pearson"] >= rule["moderate_r"]:
    return "moderate"
  return "weak"


def rule_text(rule=RULE):
  return (f"Verdict rule: <b>strong</b> if Pearson r ≥ {rule['strong_r']} and the sign of the effect versus the "
          f"baseline agrees in ≥ {pct(rule['strong_sign'])} of the cases (where defined); <b>moderate</b> if "
          f"Pearson r ≥ {rule['moderate_r']}; otherwise <b>weak</b>. A weak verdict is a prompt to check the "
          f"catalogued sources of divergence, not by itself a porting error.")


def parse_duration(s):
  """Nextflow trace durations: '1h 2m 3s', '38m 21s', '3.5s', '21ms'."""
  total = 0.0
  for num, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s|d)", str(s)):
    total += float(num) * {"ms": 0.001, "s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
  return total


def trace_summary(run_dirs):
  """Facts from all trace*.txt of the run dirs. 'trace.txt' = last launch; earlier launches of a
  resumed run should be kept as trace_<timestamp>.txt (Nextflow refuses to overwrite)."""
  frames = []
  for run in run_dirs:
    for t in sorted(glob.glob(os.path.join(run, "trace*.txt"))):
      df = pd.read_csv(t, sep="\t")
      df["trace_file"] = os.path.basename(t)
      frames.append(df)
  if not frames:
    return None
  allt = pd.concat(frames, ignore_index=True)
  final = allt[allt["trace_file"] == "trace.txt"]
  ex = allt[allt["status"] != "CACHED"].copy()
  ex["submit_ts"] = pd.to_datetime(ex["submit"])
  ex["end_ts"] = ex["submit_ts"] + pd.to_timedelta(ex["duration"].map(parse_duration), unit="s")
  proc = final["name"].str.extract(r":(\w+_process) \(")[0]
  slow = (final.assign(process=proc, minutes=final["realtime"].map(parse_duration) / 60)
          .groupby("process")["minutes"].max().sort_values(ascending=False).head(5).reset_index())
  return {"n_tasks": len(final), "status_counts": final["status"].value_counts().to_dict(),
          "failed": final[~final["status"].isin(["COMPLETED", "CACHED"])][["name", "status", "exit"]],
          "n_launches": allt["trace_file"].nunique(), "start": ex["submit_ts"].min(), "end": ex["end_ts"].max(),
          "slowest": slow}


def provenance_table(prov):
  rows = pd.DataFrame([{"item": k, "value": v if not isinstance(v, (list, dict))
                        else yaml.safe_dump(v, default_flow_style=True).strip()} for k, v in prov.items()])
  return table(rows, ["item", "value"], cls="left")


def page(title, body):
  return f'<!doctype html><html><head><meta charset="utf-8"><title>{esc(title)}</title><style>{CSS}</style></head><body>{body}</body></html>'
