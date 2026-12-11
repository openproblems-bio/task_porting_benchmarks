# Two ports of the same benchmark: comparison and consolidation (2026-12-11)

Both repos port Ahlmann-Eltze, Huber & Anders (2025, Nature Methods, doi:10.1038/s41592-025-02772-6;
code `const-ae/linear_perturbation_prediction-Paper` @ `bfa6eee`) to OpenProblems v2, from the same
task template (`common` @ `223fd56`) and the same team skills (`op-port-workflow` etc.).

- **A**: github.com/yangyaxi4444/task_genetic_perturbation_prediction @ `6d45dd6` (Yaxi (April) Yang, 2026-12-10/11)
- **B**: Dana Lopez-Parra's port, github.com/dlopezparra/task_genetic_perturbation_port: branch `main` = before
  consolidation (`40474c5` + untracked `.pyc` = `bfab3dc`), branch `consolidate/yangyaxi-port` = after (`937b56d`)

Compared by reading code; A was not run by the B side. A's `results/` (paper values) was not opened
(blind rule); A's README states port-vs-paper correlations, no paper values were read.

## Side by side

| | A | B |
|---|---|---|
| Scope | Norman doubles only | doubles (Norman) + singles (Adamson, Replogle K562 / RPE1) |
| Data | GEARS `norman` (Dataverse 6154020) | `norman_from_scfoundation` (figshare 44477939), as the paper |
| GO filter before split | no | yes (as `PertData.load()`), verified 62/62 + 27/27 vs GEARS / original |
| Double split branch | always random test half (`norman_from_scfoundation` branch) | per dataset: `norman` = first half of sorted remaining doubles, `norman_from_scfoundation` = random half |
| Evaluated set | `test` only (`val` dropped) | `test ∪ val`, as the original's notebooks |
| Train file | pseudobulk per condition | single cells (+ optional held-out cells for methods that used them in the original) |
| Controls | ground_truth, no_change | + random_change |
| Methods | additive, linear_pca_adapted | additive, mean, LM (7 variants), GEARS, CPA, UCE, Geneformer, scGPT |
| Metrics | l2, pearson_delta, pearson (top 1000) | l2, pearson_delta, genetic_interaction (AUPRC / AUROC / TPR-FDP area) |
| Test data | synthetic `norman_toy` | real subsets (Norman scFoundation, Adamson) |
| Execution | viash test (Docker) 17/17; real data via plain Python; Nextflow not run | full local Nextflow run green on both test datasets |
| Blind to results | no (A's D8) | yes |

Same in both: L2 and Pearson delta on the 1000 genes most expressed in control (ties first),
undefined Pearson delta = 0 (A: D5, B: A12), the additive baseline, and the linear model extended to
doubles by summing gene embeddings with SVD instead of irlba (A: `linear_pca_adapted` / D4,
B: `linear_model_training` / A3, A4).

## Where A diverges from the original (checked against `prepare_perturbation_data.py` @ bfa6eee)

1. **Split branch.** Lines 88–94 (`norman`): `double_test = double_test[0:(len(double_test)//2)]`.
   Lines 104–110 (`norman_from_scfoundation`): `np.random.choice(...)`. A runs GEARS `norman`
   data with the random branch, so its `test` set is not the original's for the same seed.
2. **No GO filter.** Every original script loads data via `PertData.load()`, which drops
   conditions with genes outside GEARS' GO graph before the seeded split. Without it, the condition
   list (and so the seeded draw) differs. B found the same bug in itself (DEVIATIONS A26).
   A's "split identical to the paper's code" check ran on synthetic data, where neither point shows.
3. **Only `test` evaluated.** The notebooks evaluate `train != "train"` (test ∪ val).

Effect: none on no_change / additive (they don't depend on the split, so A's per-perturbation
match with the paper holds for them); split-dependent methods would not pair with the paper.
Note: the two double branches draw the same training half, so test ∪ val is identical between them;
only the test / val labels differ (B's smoke test checks this).

## Consolidation (applied 2026-12-11, task commit `937b56d`, branch `consolidate/yangyaxi-port`)

B is the base: A's pseudobulk API can't feed the cell-level deep-learning methods.

| From A | Into B | Status |
|---|---|---|
| README content (objective, design table, tested matrix) | `_viash.yaml` description, rendered into `README.md` with `create_task_readme` (B's README was still the template's) | done |
| `pearson_top1000` | `perturbation_effect` metric `pearson` (= original `r2`), reference only (QUESTIONS #6) | done; control gap 0.977–1.0 → check_controls WARN (A9) |
| `smoke_test.py` + `norman_toy.py` | `scripts/smoke_test.py` + `scripts/create_test_resources/toy_dataset.py`, rewritten for B's cell-level API; also covers single data, both double branches, genetic interactions; R locfdr installed into `output/smoke/r_lib` if missing | done; 71 checks pass in ~22 s |
| `linear_pca_adapted` | = B's `linear_model_training` | dropped |
| `additive`, `no_change`, `ground_truth` | B's equivalents | dropped |
| D1–D8 | D1 → B A11/A26 (resolved); D2 → B A1 + evaluated set; D3 → A7; D4 → A4; D5 → A12 + random_change (A10); D6 → ported in B (except scFoundation, scBERT); D7 → B runs Nextflow; D8 → B blind | mapped |
| `all_remaining` split option, `min_cells` | — | not ported (no counterpart in the original; can be added later) |
| Author | Yaxi (April) Yang as `author` in `_viash.yaml` | done; **to confirm with Yaxi** (role and listing) |

Not done (outward-facing or needs the user): telling Yaxi, agreeing on the author role, which repo
becomes the org repo, archiving A or pointing it at B.

## Verification (B, after consolidation)

`viash test` of the metric (only the known not-yet-existing-repo link failure), smoke test passed
(71 checks, ~22 s), Nextflow `run_benchmark` on the Norman test subset with the CPU methods and
controls (48 processes, 0 failed), `check_controls.py` 0 FAIL (new WARN: `pearson` control gap),
`lint_task.py` 0 FAIL.

## Lessons for the skills (added on this branch)

- data-and-ground-truth-checks §3: verify the split on the real source file with the dataset's own
  branch; take the evaluated set from the analysis code.
- data-and-ground-truth-checks §5: metrics with a tiny control gap (raw Pearson) as reference only.
- op-platform-reference: README generated from `_viash.yaml`; method input must feed every paper
  method (cells, not pseudobulk only); Docker-free smoke test; `target/nextflow` on a new machine.
- op-port-workflow: look for parallel ports in phase 0; how to compare and consolidate them.
