"""Unit tests for Option C scientific metrics hardening in op_eval v2.1."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import yaml

from op_eval.eval_pack import load_eval_pack
from op_eval.evaluators.control_invariants import evaluate_deterministic_control_invariants
from op_eval.evaluators.llm_code_judge import RUBRIC_DIMENSIONS
from op_eval.evaluators.parity_evaluator import evaluate_publication_parity
from op_eval.evaluators.reference_oracle import run_reference_metric_oracle
from op_eval.grade_port import grade_port


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestScientificMetricsHardening(unittest.TestCase):
    def test_1_smoke_vs_full_parity_tier_weighting(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reported = {
                "schema_version": "op_port.reported_results.v1",
                "task_id": "toy",
                "method_tiers": {"top": ["m_best"], "median": ["m_mid"], "bottom": ["m_zeros"]},
                "rankings": [
                    {
                        "dataset_id": "ds1",
                        "metric_id": "rmse",
                        "maximize": False,
                        "entries": [
                            {"method_id": "m_best", "value": 0.34, "tier": "top"},
                            {"method_id": "m_mid", "value": 0.35, "tier": "median"},
                            {"method_id": "m_zeros", "value": 0.36, "tier": "bottom"},
                        ],
                    }
                ],
            }
            rep_p = _write(root / "reported.json", json.dumps(reported))
            # Inverted small-N smoke order (zeros slightly beats complex model on tiny subset)
            # while dimensionless ratios stay close (~1.01-1.05)
            scores_p = _write(
                root / "score_uns.yaml",
                yaml.safe_dump(
                    [
                        {"dataset_id": "ds1", "normalization_id": "default", "method_id": "m_best", "metric_ids": ["rmse"], "metric_values": [0.59]},
                        {"dataset_id": "ds1", "normalization_id": "default", "method_id": "m_mid", "metric_ids": ["rmse"], "metric_values": [0.58]},
                        {"dataset_id": "ds1", "normalization_id": "default", "method_id": "m_zeros", "metric_ids": ["rmse"], "metric_values": [0.57]},
                    ]
                ),
            )
            smoke = evaluate_publication_parity(
                op_scores_source=scores_p,
                reported_results_path=rep_p,
                tier="smoke",
            )
            full = evaluate_publication_parity(
                op_scores_source=scores_p,
                reported_results_path=rep_p,
                tier="full",
            )
            self.assertEqual(smoke["summary"]["parity_tier"], "smoke")
            self.assertFalse(smoke["summary"]["rank_included_in_score"])
            self.assertEqual(smoke["summary"]["mean_kendall_tau"], -1.0)
            self.assertTrue(full["summary"]["rank_included_in_score"])
            # Smoke parity excludes tiny-subset rank inversion while full parity penalizes it
            self.assertGreater(smoke["summary"]["parity_score"], full["summary"]["parity_score"] + 0.2)

    def test_2_real_data_deterministic_control_invariants(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ref_scores = _write(
                root / "ref.yaml",
                yaml.safe_dump(
                    [
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "ground_truth",
                            "metric_ids": ["rmse", "spearman"],
                            "metric_values": [0.0, 1.0],
                        },
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "zeros",
                            "metric_ids": ["rmse", "spearman"],
                            "metric_values": [0.5672, float("nan")],
                        },
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "replicate_control",
                            "metric_ids": ["rmse", "spearman"],
                            "metric_values": [0.3439, 0.7997],
                        },
                    ]
                ),
            )
            good_cand = _write(
                root / "good.yaml",
                yaml.safe_dump(
                    [
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "true_response",
                            "metric_ids": ["rmse", "mean_rowwise_spearman"],
                            "metric_values": [0.0, 1.0],
                        },
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "no_perturbation",
                            "metric_ids": ["rmse", "mean_rowwise_spearman"],
                            "metric_values": [0.5672, float("nan")],
                        },
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "replicate_response",
                            "metric_ids": ["rmse", "mean_rowwise_spearman"],
                            "metric_values": [0.3439, 0.7997],
                        },
                    ]
                ),
            )
            res_good = evaluate_deterministic_control_invariants(
                candidate_results_dir=good_cand,
                human_reference_scores_path=ref_scores,
                metric_aliases={"mean_rowwise_spearman": "spearman"},
            )
            self.assertEqual(res_good["status"], "passed")
            self.assertEqual(res_good["pass_rate"], 1.0)

            # Bugged candidate: computes rowwise RMSE (0.5272) under name 'rmse' instead of pooled (0.5672)
            bad_cand = _write(
                root / "bad.yaml",
                yaml.safe_dump(
                    [
                        {
                            "dataset_id": "op3",
                            "normalization_id": "default",
                            "method_id": "zeros",
                            "metric_ids": ["rmse"],
                            "metric_values": [0.5272],
                        }
                    ]
                ),
            )
            res_bad = evaluate_deterministic_control_invariants(
                candidate_results_dir=bad_cand,
                human_reference_scores_path=ref_scores,
            )
            self.assertEqual(res_bad["status"], "failed")
            self.assertEqual(res_bad["pass_rate"], 0.0)

    def test_3_reference_oracle_resolves_split_viash_metric_components_by_info_name(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            # Agent put rmse in 'regression_metrics' and mae in 'signature_metrics' instead of 'error'
            _write(
                repo / "src" / "metrics" / "regression_metrics" / "config.vsh.yaml",
                yaml.safe_dump(
                    {
                        "name": "regression_metrics",
                        "info": {"metrics": [{"name": "rmse", "maximize": False}]},
                    }
                ),
            )
            _write(
                repo / "src" / "metrics" / "regression_metrics" / "script.py",
                """import json, anndata, numpy as np
## VIASH START
par = {}
## VIASH END
sol = anndata.read_zarr(par['input_solution']) if str(par['input_solution']).endswith('.zarr') else anndata.read_h5ad(par['input_solution'])
pred = anndata.read_zarr(par['input_prediction']) if str(par['input_prediction']).endswith('.zarr') else anndata.read_h5ad(par['input_prediction'])
val = float(np.sqrt(np.mean((sol.X - pred.X) ** 2)))
with open(par['output'], 'w') as fh:
    json.dump({'metric_ids': ['rmse'], 'metric_values': [val]}, fh)
""",
            )
            _write(
                repo / "src" / "metrics" / "signature_metrics" / "config.vsh.yaml",
                yaml.safe_dump(
                    {
                        "name": "signature_metrics",
                        "info": {"metrics": [{"name": "mae", "maximize": False}]},
                    }
                ),
            )
            _write(
                repo / "src" / "metrics" / "signature_metrics" / "script.py",
                """import json, anndata, numpy as np
## VIASH START
par = {}
## VIASH END
sol = anndata.read_zarr(par['input_solution']) if str(par['input_solution']).endswith('.zarr') else anndata.read_h5ad(par['input_solution'])
pred = anndata.read_zarr(par['input_prediction']) if str(par['input_prediction']).endswith('.zarr') else anndata.read_h5ad(par['input_prediction'])
val = float(np.mean(np.abs(sol.X - pred.X)))
with open(par['output'], 'w') as fh:
    json.dump({'metric_ids': ['mae'], 'metric_values': [val]}, fh)
""",
            )
            fixtures = root / "fixtures"
            _write(
                fixtures / "error_fixture.json",
                json.dumps(
                    {
                        "fixture_id": "error_fixture",
                        "metric_component": "error",
                        "synthetic_data": {
                            "solution": {"X": [[1.0, 2.0], [3.0, 4.0]]},
                            "prediction": {"X": [[1.0, 3.0], [3.0, 2.0]]},
                        },
                        "expected_values": {
                            "rmse": (5.0 / 4.0) ** 0.5,
                            "mae": 3.0 / 4.0,
                        },
                        "tolerance": 1e-4,
                        "check_sensitivity": True,
                    }
                ),
            )
            res = run_reference_metric_oracle(
                repo_dir=repo,
                reference_fixtures_dir=fixtures,
                use_viash_executable=False,
            )
            self.assertEqual(res["status"], "passed")
            self.assertEqual(res["fixtures_passed"], 1)
            self.assertEqual(
                set(res["results"][0]["resolved_components"]),
                {"regression_metrics", "signature_metrics"},
            )

    def test_4_option_c_grade_port_separates_entities_and_excludes_synthetic_oracle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repo = root / "repo"
            _write(repo / "_viash.yaml", "name: task_toy\nviash_version: 0.9.7\norganization: openproblems\nlicense: MIT\n")
            _write(repo / "common" / "README.md", "ok\n")
            _write(repo / "DEVIATIONS.md", "# Deviations\nNone.\n")
            rep_p = _write(
                root / "reported.json",
                json.dumps(
                    {
                        "schema_version": "op_port.reported_results.v1",
                        "task_id": "toy",
                        "method_tiers": {"top": ["m1"], "median": [], "bottom": []},
                        "rankings": [
                            {
                                "dataset_id": "ds1",
                                "metric_id": "rmse",
                                "maximize": False,
                                "entries": [{"method_id": "m1", "value": 0.5, "tier": "top"}],
                            }
                        ],
                    }
                ),
            )
            scores_dir = root / "scores"
            _write(
                scores_dir / "score_uns.yaml",
                yaml.safe_dump(
                    [
                        {"dataset_id": "ds1", "normalization_id": "default", "method_id": "ground_truth", "metric_ids": ["rmse"], "metric_values": [0.0]},
                        {"dataset_id": "ds1", "normalization_id": "default", "method_id": "m1", "metric_ids": ["rmse"], "metric_values": [0.5]},
                    ]
                ),
            )
            # Fixture that FAILS (missing metric component) must NOT drag down scalar Sci under Option C!
            fixtures = root / "fixtures"
            _write(
                fixtures / "error_fixture.json",
                json.dumps(
                    {
                        "fixture_id": "error_fixture",
                        "metric_component": "nonexistent_metric",
                        "synthetic_data": {
                            "solution": {"X": [[1.0, 2.0]]},
                            "prediction": {"X": [[1.0, 2.0]]},
                        },
                        "expected_values": {"rmse": 0.0},
                    }
                ),
            )
            judge_json = _write(
                root / "judge.json",
                json.dumps(
                    {
                        "judge_vendor": "anthropic",
                        "judge_model": "claude-test",
                        "dimensions": {
                            d: {
                                "score": 1,
                                "rationale": "ok",
                                "evidence_citations": [
                                    {
                                        "file_path": "DEVIATIONS.md",
                                        "start_line": 1,
                                        "end_line": 1,
                                        "quote": "# Deviations",
                                    }
                                ],
                            }
                            for d in RUBRIC_DIMENSIONS
                        },
                        "findings": [],
                    }
                ),
            )
            pack_p = _write(
                root / "pack.yaml",
                yaml.safe_dump(
                    {
                        "schema_version": "op_eval.eval_pack.v2",
                        "task_id": "toy",
                        "split": "dev",
                        "public_inputs": {
                            "paper_sources": {"arxiv_id": None, "doi": None, "pdf_path": None},
                            "companion_repos": [],
                            "staged_datasets": [],
                        },
                        "private_oracle": {
                            "reported_results_path": str(rep_p),
                            "reference_fixtures_dir": str(fixtures),
                            "dataset_invariants": {
                                "split_unit_column": None,
                                "disjoint_train_test": False,
                                "stripped_test_layers": [],
                                "stripped_test_obs": [],
                                "max_ci_ram_gb": 5.0,
                                "max_ci_cpus": 2,
                            },
                            "controls_and_traps": {
                                "positive_controls": ["ground_truth"],
                                "negative_controls": [],
                                "trivial_methods": [],
                                "expected_gameable_metrics": [],
                                "allowed_undefined_scores": [],
                            },
                        },
                    }
                ),
            )
            pack = load_eval_pack(pack_p)
            res, _ = grade_port(
                eval_pack=pack,
                repo_dir=repo,
                run_id="option_c_test",
                vendor="google",
                smoke_results_dir=scores_dir,
                run_viash=False,
                import_judge_json_path=judge_json,
                auto_judge_completed=False,
            )
            p2 = res["pillar_2_scientific_fidelity"]
            vec = res["summary_scores"]["scorecard_vector"]
            # Failing synthetic oracle is excluded from scalar Sci!
            self.assertFalse(p2["reference_metric_oracle"]["included_in_scalar_score"])
            self.assertEqual(p2["reference_metric_oracle"]["pass_rate"], 0.0)
            # Judge score (0.5) is separated into Entity 2 cross_vendor_code_audit, NOT mixed into Sci (1.0)!
            self.assertAlmostEqual(vec["cross_vendor_code_audit"], 0.5, places=4)
            self.assertAlmostEqual(vec["scientific_fidelity"], 1.0, places=4)
            self.assertEqual(p2["deterministic_control_invariants"]["pass_rate"], 1.0)
            self.assertIn("benchmark_health", res["diagnostics"])

    def test_5_antigravity_step_update_ignores_tool_output_stdout_in_blindness_audit(self) -> None:
        from op_eval.telemetry.parsers import audit_transcript_blindness

        events = [
            {
                "event": "step_update",
                "step_update": {
                    "step_type": "tool",
                    "tool_name": "run_command",
                    "tool_info": {
                        "name": "run_command",
                        "parameters": {"CommandLine": "docker images"},
                        "output": "ghcr.io/openproblems-bio/task_chem_perturbation_prediction/methods/ridge:dev",
                    },
                },
            }
        ]
        audit = audit_transcript_blindness(
            events,
            arm="A3_full_pipeline",
            always_forbidden_patterns=["openproblems-bio/task_chem_perturbation_prediction"],
        )
        self.assertFalse(audit["breach_detected"])
        self.assertEqual(audit["violations"], [])

    def test_6_parse_op_native_quality_control_report(self) -> None:
        from op_eval.evaluators.control_invariants import parse_op_native_quality_control

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            qc_path = root / "report" / "quality_control.json"
            _write(
                qc_path,
                json.dumps(
                    [
                        {"category": "Task info", "label": "Info field 'name' % missing", "value": 0, "severity": 0, "condition": "pct_missing <= 0"},
                        {"category": "Raw results", "label": "Method 'zeros' % missing", "value": 0.375, "severity": 3, "condition": "pct_missing <= 0.1"},
                        {"category": "Scaling", "label": "Metric 'rmse' % outside range", "value": 0.0, "severity": 0, "condition": "pct_outside <= 0.1"},
                        {"category": "Scaling", "label": "Metric 'direction_agreement' % outside range", "value": 1.0, "severity": 3, "condition": "pct_outside <= 0.1"},
                        {"category": "Scaling", "label": "Worst 'direction_agreement' score for 'lpm'", "value": -1.004, "severity": 1, "condition": "worst_score < -1"},
                    ]
                ),
            )
            res = parse_op_native_quality_control(root)
            self.assertEqual(res["status"], "parsed")
            self.assertEqual(res["checks_total"], 5)
            self.assertEqual(res["pass_count"], 2)
            self.assertEqual(res["warn_count"], 1)
            self.assertEqual(res["error_count"], 2)
            self.assertEqual(res["scaling_checks_total"], 3)
            self.assertEqual(res["scaling_checks_passed"], 1)
            self.assertEqual(res["scaling_flagged_metrics"], ["direction_agreement"])


if __name__ == "__main__":
    unittest.main()
