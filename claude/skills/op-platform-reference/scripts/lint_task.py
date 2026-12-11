#!/usr/bin/env python3
"""Static lint of an OpenProblems v2 task repo (rules in ../SKILL.md, sections Methods,
Controls, Metrics, Testing). Catches what `viash test` and `check_config` don't.

usage: python3 lint_task.py <task_repo>
Exit 1 on any FAIL. Each FAIL/WARN names the SKILL.md rule it enforces.
"""
import glob
import os
import re
import sys

import yaml

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "../../data-and-ground-truth-checks/scripts"))
from checklib import Checker  # noqa: E402

NORMS = {"log_cpm", "log_cp10k", "counts", "log_scran_pooling", "sqrt_cpm", "sqrt_cp10k", "l1_sqrt"}
TIME = {"lowtime", "midtime", "hightime", "veryhightime"}
MEM = {"lowmem", "midmem", "highmem", "veryhighmem"}
CPU = {"lowcpu", "midcpu", "highcpu", "veryhighcpu"}

repo = sys.argv[1]
c = Checker()


def load(path):
    with open(path) as f:
        return yaml.safe_load(f)


def kind_of(cfg):
    merge = cfg.get("__merge__", "") or ""
    for k in ["comp_control_method", "comp_method", "comp_metric", "comp_data_processor", "comp_data_loader"]:
        if k in merge:
            return k.replace("comp_", "")
    return None


comps = []
for f in sorted(glob.glob(os.path.join(repo, "src/**/config.vsh.yaml"), recursive=True)):
    cfg = load(f)
    ns = os.path.relpath(os.path.dirname(os.path.dirname(f)), os.path.join(repo, "src"))
    comps.append((f, ns, cfg, kind_of(cfg)))

# --- workflow lists and dependencies -------------------------------------------------
wf_dir = os.path.join(repo, "src/workflows/run_benchmark")
main_nf = open(os.path.join(wf_dir, "main.nf")).read() if os.path.exists(wf_dir) else ""
wf_cfg = load(os.path.join(wf_dir, "config.vsh.yaml")) if os.path.exists(wf_dir) else {}


def nf_list(name):
    m = re.search(rf"^{name}\s*=\s*\[(.*?)\]", main_nf, re.S | re.M)
    if not m:
        return None
    body = re.sub(r"//.*", "", m.group(1))
    return {x.strip() for x in body.split(",") if x.strip()}


methods_nf, metrics_nf = nf_list("methods"), nf_list("metrics")
deps = {d["name"] for d in wf_cfg.get("dependencies", []) if "repository" not in d}

c.group("workflow")
c.check(methods_nf is not None and metrics_nf is not None, "run_benchmark/main.nf has `methods = [...]` and `metrics = [...]`")
for f, ns, cfg, kind in comps:
    name = cfg.get("name")
    if kind in ("method", "control_method"):
        c.check(methods_nf is not None and name in methods_nf, f"{ns}/{name} in main.nf methods list [rule: add every method by hand]")
        c.check(f"{ns}/{name}" in deps, f"{ns}/{name} in run_benchmark dependencies")
    if kind == "metric":
        c.check(metrics_nf is not None and name in metrics_nf, f"{ns}/{name} in main.nf metrics list")
        c.check(f"{ns}/{name}" in deps, f"{ns}/{name} in run_benchmark dependencies")
known = {cfg.get("name") for _, _, cfg, _ in comps}
for x in sorted((methods_nf or set()) | (metrics_nf or set())):
    c.check(x in known, f"main.nf entry `{x}` has a component")

wf_norm = set(re.findall(r'normalization_id\s*==\s*"([^"]+)"', main_nf))
c.info(f"workflow keeps normalization(s): {sorted(wf_norm) or 'no filter found'}")

# --- per component --------------------------------------------------------------------
for f, ns, cfg, kind in comps:
    name = cfg.get("name", "?")
    c.group(f"{ns}/{name}")
    text = open(f).read()
    c.check("FILL IN" not in text, "no 'FILL IN:' left [check_config fails on it]")
    c.check(".h5ad" not in text or "h5ad" in name, "no .h5ad paths (task uses *.anndata.zarr) [create_component emits h5ad]", warn=True)
    c.check("base_python:1.0.0" not in text and "base_r:1.0.0" not in text, "image tag not the create_component default 1.0.0", warn=True)
    if kind is None:
        continue
    c.check(re.fullmatch(r"[a-z_][a-z0-9_]*", name or "") and len(name) <= 50, "name matches ^[a-z_][a-z0-9_]*$, <= 50 chars")
    if kind in ("method", "control_method"):
        s = cfg.get("summary") or ""
        c.check(15 <= len(s) <= 180, f"summary length {len(s)} in 15..180 [schema vs checker]")
        c.check(cfg.get("description"), "description present")
    info = cfg.get("info") or {}
    if kind in ("method", "control_method"):
        pn = info.get("preferred_normalization")
        c.check(pn in NORMS, f"info.preferred_normalization `{pn}` is an OP normalization")
        if wf_norm and pn:
            runs = pn in wf_norm or (pn == "counts" and "log_cp10k" in wf_norm)
            c.check(runs, f"preferred_normalization `{pn}` passes the workflow filter {sorted(wf_norm)} [else it silently never runs]")
        if kind == "method":
            c.check(cfg.get("references"), "references (doi/bibtex) present", warn=True)
            links = cfg.get("links") or {}
            c.check(links.get("repository") and links.get("documentation"), "links.repository + links.documentation present (else inherited, see B3)", warn=True)
        for vname, vargs in (info.get("variants") or {}).items():
            c.check("." not in vname, f"variant `{vname}`: no '.' in the name")
            c.check(isinstance(vargs, dict) and len(vargs) > 0, f"variant `{vname}`: at least one explicit argument [viash drops empty variants]")
        if kind == "control_method":
            s = (cfg.get("summary") or "").lower()
            c.check("positive" in s or "negative" in s, "summary states positive or negative control")
    if kind == "metric":
        for m in info.get("metrics", []):
            missing = [k for k in ["name", "label", "summary", "description", "min", "max", "maximize"] if k not in m]
            c.check(not missing, f"metric `{m.get('name')}` missing {', '.join(missing)}" if missing else f"metric `{m.get('name')}`: required fields present")
            ms = m.get("summary") or ""
            c.check(15 <= len(ms) <= 180, f"metric `{m.get('name')}` summary length {len(ms)} in 15..180")
    # runners
    nf = [r for r in cfg.get("runners", []) if r.get("type") == "nextflow"]
    ex = [r for r in cfg.get("runners", []) if r.get("type") == "executable"]
    if kind in ("method", "control_method", "metric", "data_processor"):
        labels = set()
        for r in nf:
            lab = (r.get("directives") or {}).get("label") or []
            labels |= set([lab] if isinstance(lab, str) else lab)
        c.check(labels & TIME and labels & MEM and labels & CPU, f"nextflow labels have time + mem + cpu ({sorted(labels)})")
        if "gpu" in labels:
            args = " ".join(sum([r.get("docker_run_args") or [] for r in ex], []))
            c.check("--gpus" in args, "gpu label: executable runner has docker_run_args --gpus all (viash test / viash run)")
    # docker setup: multi-line R scripts break the Dockerfile
    for eng in cfg.get("engines", []):
        for st in eng.get("setup", []) or []:
            if st.get("type") == "r" and isinstance(st.get("script"), str) and "\n" in st["script"].strip():
                c.check(False, "R setup `script:` is one multi-line string: use a list of one-line strings [Dockerfile parse error]")
    # file arguments pointing into the image
    for grp in cfg.get("argument_groups", []) + [{"arguments": cfg.get("arguments", [])}]:
        for arg in grp.get("arguments", []) or []:
            d = str(arg.get("default", ""))
            if arg.get("type") == "file" and d.startswith("/") and arg.get("direction", "input") == "input":
                c.check(False, f"{arg['name']}: type file with an absolute in-image default `{d}`: use type string [viash checks host paths]")

sys.exit(c.done())
