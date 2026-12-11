---
name: op-platform-reference
description: OpenProblems v2 reference for task ports - template skeleton, API files, component requirements, controls/metrics rules, testing gotchas (viash, Nextflow, images), containers and version pinning, R/Python zarr interop, LaminDB, machine setup checklist. Build against code, not docs.
---

# OpenProblems v2 reference (checked late 2026; verify against current code)

## Scripts (rules below are the fallback and explain the output)
- `scripts/lint_task.py <task_repo>`: Methods/Controls/Metrics/Testing rules that `viash test` and
  `check_config` miss: every method/metric in `main.nf` lists **and** `dependencies:`;
  `preferred_normalization` passes the workflow's normalization filter; variants non-empty, no
  `.`; summary 15–180; runner labels time+mem+cpu; `gpu` label ⇒ `--gpus all` on the executable
  runner; multi-line R setup scripts; `type: file` arguments with in-image defaults; `FILL IN`,
  `.h5ad`, `1.0.0` image tags. Run after every component added. FAIL = breaks or silently skips.
- `scripts/build_components.sh <task_repo>`: `viash ns build --parallel --setup cachedbuild`,
  exit 1 if the log has a docker ERROR (viash itself exits 0).
- `scripts/check_machine.sh [task_repo] [--gpu]`: the machine checklist at the end.
- `templates/labels_local_gpu.config`: gives `gpu`-labelled processes `--gpus all` in local runs
  (`labels_ci.config` has no `gpu` label) and raises `highmem` (CI caps all labels at 5 GB →
  SIGKILL / exit 137 for big models); pass with `-c` in `run_test_local.sh`.

## Build against code, not docs
The docs (openproblems.bio/documentation) lag the code (they still describe h5ad/S3).
`task_template` main uses `*.anndata.zarr` (zarr v3, sharded, `ANNDATA_AUTO_SHARD_ZARR_V3=1`,
anndata 0.13.x), JSON scores and `lamin://` test resources. Verify every requirement against
`task_template`, `core` (`check_config.py`, schemas) and `common_resources`; follow the newest
commit, satisfy the stricter of schema vs checker, record the commits you built against. Before
inventing a workaround, look for an OP component (other `task_*` repos, `datasets`) that solved
the same problem and cite it.

## Template skeleton
- `_viash.yaml`: task metadata, authors, `info.test_resources`, `config_mods` with Nextflow labels
  lowmem/midmem/highmem = 20/50/100 GB, lowcpu/midcpu/highcpu = 5/15/30, lowtime/midtime/hightime/
  veryhightime = 1/4/8/24 h; `repositories: openproblems@build/main`. `common/` submodule.
  `.lamin/current_instance`.
- `src/api/file_*.yaml` = file formats (slots + type/name/description/required);
  `comp_*.yaml` = component interfaces. Template flow: common_dataset → processor →
  train/test/solution → method → prediction → metric → score.json. Tasks may redefine the files.
- Field names must match `^[a-zA-Z_][a-zA-Z0-9_]*$`.
- `README.md` is generated: write the task description in `_viash.yaml` `description` (markdown,
  tables work; the schema has no `motivation` key) and render with `scripts/create_readme.sh`
  (OP `render_readme`, Docker; delete the `README.qmd` it leaves). A hand-written README is
  overwritten; the template's README must not survive to phase 4.

## Datasets and processor
- OP loaders (`openproblems-bio/datasets`) produce `file_raw` (CELLxGENE obs, filtered cells).
  Non-standard data gets a task-specific loader and `file_common_dataset` (log as deviation).
- Processor named `process_dataset`, using `common/helper_functions/subset_h5ad_by_format.py`, so
  only declared slots reach each output (optional slots that are absent are skipped).
- `process_datasets` validates with `validation/check_dataset_with_schema`.
- Method input must be able to feed **every** method of the paper: deep-learning models need
  cells (and raw counts where they exist). A pseudobulk-only training file is simpler but blocks
  them; give cells and let baselines pseudobulk in a shared helper. *Why:* a parallel port with
  pseudobulk input could only ever run the baselines.

## Methods
Required: `__merge__`, name (`^[a-z_][a-z0-9_]*$`, ≤ 50), label, summary (keep 15–180 chars: schema
vs checker conflict), description, info (`preferred_normalization` required), resources,
references (doi/bibtex), links (repository + documentation), runners with `directives.label`
containing time + mem + cpu.
- `preferred_normalization` ∈ {log_cpm, log_cp10k, counts, log_scran_pooling, sqrt_cpm, sqrt_cp10k,
  l1_sqrt}. A method runs only if dataset normalization == preferred (or preferred == counts on
  log_cp10k data); otherwise it **silently never runs**. The template's `run_benchmark` metadata
  filter keeps only `log_cp10k`: change it if the task uses another normalization.
- `info.variants` = named paramsets; **viash drops empty variants** (`name: {}`): give each ≥ 1
  explicit argument. No `.` in paramset names.
- **Add every method/metric by hand** to `methods = [...]` / `metrics = [...]` in
  `src/workflows/run_benchmark/main.nf` AND to that workflow's `dependencies:`.
- A method that legitimately needs extra data the others must not see (e.g. it used held-out
  cells in the original): optional input in `comp_method` (`required: false`), a flag in the
  component's `info`, and in `run_benchmark/main.nf` pass the input only
  `if (comp.config.info.<flag>)`. OP component tests pass **every** file input that has an
  `example`, optional ones included, so the example file must exist in the test resources.
- `check_config` fails on "FILL IN:", unresolvable DOIs, and links not returning HTTP OK.
  Components without own links inherit `links.repository` from `_viash.yaml`, which 404s until
  the org repo exists: expected failure; never point links elsewhere to pass.
- `create_component` still emits h5ad and `base_python:1.0.0`: fix by hand.
- A method's `## VIASH START` block lists only the arguments of `comp_method` (no
  `input_solution`, even though copied control/metric scripts have it). *Why:* the block is dead
  at run time, but graders' static leakage scans flag any solution path in a method as a leak
  (integrity gate failed on three baselines for this).

## Controls
- ≥ 1 positive (returns the solution / near-perfect) and ≥ 1 negative (random/trivial); the type
  is stated in the summary. Controls are QC for metrics and anchors for score scaling.
- **Every metric needs a positive and a negative control that both give a defined value, far
  apart.** A constant prediction makes a correlation undefined → add a random control. An
  approximate positive control that scores close to the negative floods the report QC. Check
  this per metric before building methods; if the data can't supply a real positive control, say
  what the dataset must contain.

## Metrics
- `info.metrics[]`: name, label, summary, description, references, links, min (number or
  "-.inf"), max ("+.inf"), maximize.
- `score.json`: dataset_id, normalization_id, method_id, metric_ids[], metric_values[].
  **Never write NaN/Infinity** (the Groovy JSON parser rejects them; Python `json.dump` and R→Py
  conversions emit them silently): map non-finite to `null`.
- Output absolute values; OP scales between controls. Run every metric on every control first.
- A metric that only applies to some datasets (e.g. genetic interactions on double perturbation
  data): write `null` values on the others and say so in the description; `check_controls.py`
  reports it as WARN "not applicable". The workflow keeps running (no exit-code tricks).

## Testing
- `viash test <config>`; `viash ns test --parallel`. `run_and_check_output.py` takes inputs from
  each argument's `example` path under `resources_test/<task>/<dataset>/`.
- `scripts/run_benchmark/run_test_local.sh` runs the workflow on test resources. Build all images
  first (`viash ns build --parallel --setup cachedbuild`): images built by `viash test` aren't
  tagged `:dev`, so Nextflow tries to pull and is denied (exit 125).
- `viash run <config> -- ---setup cachedbuild` only builds. **viash exits 0 when a docker build
  fails**: grep the log for `ERROR`.
- Nextflow ≥ 25: its strict parser rejects viash configs; the template's `run_test_local.sh`
  exports `NXF_SYNTAX_PARSER=v1` (26.10.7 works with it). Alternative: pin `NXF_VER=24.04.3`.
- Don't edit a script that a running workflow uses.
- Docker-free smoke test (`scripts/smoke_test.py`) next to the real test subsets: generate a toy
  dataset in the common-dataset format, exec each CPU component's `script.py` in-process with its
  VIASH START defaults plus overridden paths (cwd = repo root; insert `par.update(...)` before
  `## VIASH END`), check invariants (split vs the original code, file layouts, ground truth
  perfect, no change as documented). Under a minute, no images. It does not replace `viash test`
  on real subsets (symbol lookups, GPU methods). An R step (e.g. locfdr) can install into a
  gitignored library via `R_LIBS`.
- On a new machine `target/nextflow` is missing: `viash ns build --runner nextflow` (no setup)
  generates all modules; the workflow includes every module even when `--methods_include` runs
  only a few.
- `viash run <config>` uses the existing `:dev` image; after changing `setup`, rebuild with
  `viash run <config> -- ---setup cachedbuild` (else the old image runs silently).
- For a local run with more resources, a separate `-c` config with the local labels and
  `errorStrategy` is fine; keep it out of components.
- Long-training methods: estimate the test's run time (epochs × s/epoch on the test data) before
  starting `viash test`; a test that trains to `max_epochs` can take over an hour. Prefer a smaller
  epoch argument in the component test over changing the benchmark default.
- A wrapper script around a run must `exit` with the run's code (`rc=$?; …; exit $rc`), else
  anything gated on it sees success after a failed run.

## Containers and versions
- Order: OP base images + viash `setup` (`openproblems/base_python:1`: Debian trixie, Python 3.12;
  `openproblems/base_r:1`: rocker/r2u + python anndata/scanpy/rpy2 + reticulate etc.) → public
  images (BioContainers, Docker Hub, tool repo) → own Dockerfile. Convert Apptainer `.def` to Docker.
- Pin the paper's versions on current bases:
  - CRAN: current binary first (deps via r2u), then `remotes::install_version(pkg, ver, upgrade = "never")`.
  - Bioconductor: `bioc: [pkg]` for deps, then `remotes::install_url(<bioc src tarball>, upgrade =
    "never", dependencies = FALSE)`; add imports the old version needs.
  - Old Python stacks: a separate env in the image (uv venv with the original Python), the tool
    called via subprocess from a modern-Python wrapper that reads/writes zarr. Pin it exactly:
    turn every pip pin of the original env file into a constraints file, `uv pip compile` the
    top-level packages against it (`--python-version`, torch index for the CUDA build) into a
    `requirements.lock` in the component, list it under `resources:` (needed in the build
    context) and install it with docker setup `copy: ["requirements.lock /opt/x.lock"]` +
    `uv pip install --no-deps -r /opt/x.lock`. A torch pin whose CUDA build lacks the GPU's
    kernels (e.g. cu117 has no sm_90): same torch release, newer CUDA build; if that release has
    none, the nearest release that has one plus its companion pins (torchtext, torchdata, …);
    `forced`, logged. No versions in the paper → last releases that support that Python at the
    tool's release date; log it. Unpinned git/HF installs (`pip install .` from a clone): the
    last commit before the original script's last change (its git log), `forced`, to review.
  - CUDA extensions without wheels for the GPU (e.g. old flash-attn): compile at build in a conda
    env with `nvcc` and `gcc` matching the torch CUDA build, `TORCH_CUDA_ARCH_LIST` incl. the
    GPU's arch, `MAX_JOBS` limited (RAM); expect 5–15 min per build.
  - When the original's pinned package cannot run the original code as is (missing attribute,
    wrong data layout), look for state shared between the original's jobs first (cache folders
    written by another env/version, shared data dirs) and reproduce that mechanism explicitly
    (⚠ implicit dependency) before picking another version. *Why:* the pinned env alone never
    produced the paper's numbers.
  - Packages removed from CRAN can block an exact pin: closest installable version, logged.
- GPU: check inside the container that the framework has kernels for the GPU
  (`torch.cuda.get_arch_list()`); too-old torch can return wrong values silently on new GPUs.
  GPU components: `label: [.., gpu]` + executable runner `docker_run_args: ["--gpus all"]`.
- viash `setup` gotchas: an R `script:` must be a **list of one-line strings** (a multi-line
  block breaks the Dockerfile); an argument whose default is a path inside the image must be
  `type: string` (viash checks `type: file` paths on the host); downloads at build time go in a
  docker `run:` step with `curl -sSfL` so a failed download fails the build.
- `openproblems/base_r:1` also has Python 3 with anndata 0.13: a Python component that needs one
  R function (e.g. `locfdr`) can switch to this image and call `Rscript` on a small file.
- Data hosts: Harvard Dataverse returns 403 to Python's default User-Agent (send e.g.
  `User-Agent: curl/8.5.0`); figshare `ndownloader` links and the figshare API work without
  login; single public Google Drive files download with `gdown`; HF repos at a pinned commit
  (`huggingface_hub`, LFS files). SharePoint folder shares, WeChat/Weixin drives, "weights on
  request" and weights under a separate model licence need the user (never automatic).
- Pretrained weights and other large method inputs: download them **at image build** from the
  public link, check a sha256 pinned in the config in the same `run:` step (mismatch fails the
  build), record source + sha256 in DEVIATIONS/SPEC. *Why:* reproducible images, no network at
  run time, a silently changed upstream file can't slip in. Note image size (weights of several
  GB per model).
- Artifacts a cheap method derives from a big model (e.g. a gene embedding for a linear model):
  compute them at build from the pinned checkpoint, without installing the model's package if
  plain torch suffices, and verify once against the original library's function on the same
  ids (report max abs diff in DEVIATIONS).
- Calling the original's per-item script in-process (`runpy`) instead of one subprocess per item
  saves model loads, but free memory between calls (`del`, `gc.collect()`,
  `torch.cuda.empty_cache()`; else OOM), seed each call deterministically and save/restore the
  wrapper's RNG state around it.
- Shared GPU: check `nvidia-smi` memory before a GPU test; if other users' jobs are running,
  ask before starting (or use `--device cpu` where the method allows).

## R / Python interop
- R can't read sharded zarr with anndataR/Rarr. OP's pattern: `ad <- reticulate::import("anndata",
  convert = FALSE); adata <- ad$read_zarr(path)`, `py_to_r` per slot, `ad$AnnData(...)$write_zarr()`.
- reticulate converts scipy sparse only with float64 values → `$astype("float64")` first.
- In `base_r` images the Python packages are visible to the image's default user; running as
  another uid may hide them.
- Editing a written zarr store in place: anndata writes consolidated metadata (also per subgroup);
  open the subgroup with `use_consolidated=False`, write, then `zarr.consolidate_metadata(root)`.
- Big matrix I/O in Python; R (rpy2/reticulate) only for small pieces; free copies right away.
- zarr v3 strings come back as numpy `StringDType`: convert with a list comprehension, not `.astype(str)`.
- Old-Python venvs (anndata ≤ 0.10) can't read nullable string arrays: write their h5ad with
  object-dtype indexes/categories and `with ad.settings.override(allow_write_nullable_strings=False)`.

## LaminDB (deferred until the port works; uploads are outward-facing)
- Instance in `.lamin/current_instance` (OP: `openproblems-bio/openproblems-staging`, write access
  from the OP team). Helpers: `common/helper_functions/lamin_helpers.py` (`connect`, `track`,
  `save_collection`, `artifact_uri`). Test resources script = uv script that runs processor → one
  method → one metric and saves the outputs as a collection; pin the uri in `_viash.yaml`.
- `scripts/sync_resources.sh` needs a recent `common/` for `lamin://`.
- A trial round trip on a local instance (`lamin init --storage <dir>`) proves the mechanics before
  the real upload.

## Machine setup checklist (`scripts/check_machine.sh`; run it, report only failures)
docker running; viash version = `_viash.yaml`; Java ≥ 11; `NXF_VER` pinned; git; uv; architecture
(arm64 → `DOCKER_DEFAULT_PLATFORM=linux/amd64` in the shell only); CPUs/RAM Docker sees; GPU from
inside a container (`docker run --gpus all … nvidia-smi`); original code cloned at the pinned
commit; Claude memory linked to `notes/memory`.
