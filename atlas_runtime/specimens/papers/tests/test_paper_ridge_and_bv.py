"""Tests for foundation paper specs: G1.2 Ridge, G2.2 Bias/Variance, and Worker contracts."""
from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any, Dict

import pytest

ROOT = Path(__file__).resolve().parents[4]
for extra in (ROOT, ROOT / "python"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from atlas_runtime.native_context import AtlasContext
from atlas_runtime.specimens.papers.bias_variance import evaluate as bias_variance, resampling_evaluate
from atlas_runtime.specimens.papers.engine import assess_ridge_sampling, empirical_sampling_risk, ridge_family
from atlas_runtime.specimens.papers.registry import PAPER_REPRODUCTION_REGISTRY, paper_registry, query_groups
from atlas_runtime.specimens.papers.spec import PaperBenchmarkSpec, analytic_design, analytic_labels, analytic_truth
from worker_protocol import schema_id


def _run_spec(
    spec: PaperBenchmarkSpec, *, noise_sigma: float = 0.02, noise_seed: int = 5, repeats: int = 8, lambdas: Any = None
) -> Dict[str, Any]:
    fits = {}
    for case in spec.cases():
        dataset = spec.dataset(case.case_id)
        report = ridge_family(
            {
                "X": dataset["design"],
                "y": dataset["labels"],
                "ridge_lambdas": lambdas or [0.0, 0.1, 1.0],
                "noise": {"sigma": noise_sigma, "seed": noise_seed, "repeats": repeats},
                "provenance": {"case_id": case.case_id, "source": "tests"},
            }
        )
        if report["ols"]["status"] == "ready":
            report["ols"]["bias_variance"] = assess_ridge_sampling(
                dataset["design"], dataset["truth"]["beta"], ridge_lambda=0.0, noise_sigma=noise_sigma
            )
        fits[case.case_id] = report
    return fits


def test_registry_covers_original_twelve_topics() -> None:
    payload = paper_registry()
    assert payload["count"] == 23
    assert payload["claim_count"] == 25
    ids = {entry["group_id"] for entry in payload["groups"]}
    assert {"G1.1", "G1.2", "G2.1", "G2.2", "G3.1", "G3.2", "G3.3", "G3.4", "G4.1", "G4.2", "G4.3", "G4.4"} <= ids
    assert {"G5.1", "G5.2", "G5.3", "G5.4", "G5.5", "G5.6", "G6.1", "G6.2", "G6.3", "G6.4", "G6.5"} <= ids
    assert len(PAPER_REPRODUCTION_REGISTRY) == 23
    assert query_groups(paper="ridge")[0]["group_id"] == "G1.2"


def test_positive_ridge_case_recovers_truth_and_scores_triplet() -> None:
    spec = PaperBenchmarkSpec(samples=12, features=4, sigma=0.02, seed=5)
    fits = _run_spec(spec)
    scores = spec.score(fits)
    truth = spec.dataset("pos")["truth"]["beta"]
    weights = fits["pos"]["ols"]["weights"]
    assert max(abs(got - want) for got, want in zip(weights, truth)) < 0.03
    assert scores["scores"]["recovery"]["value"] > 0.8
    assert scores["scores"]["recovery"]["qualified"] is True
    assert scores["scores"]["rejection"]["value"] == 1.0
    assert scores["scores"]["rejection"]["accepted_when_expected_reject"] == []
    assert scores["scores"]["false_positive"]["value"] == 0.0
    assert fits["pos"]["ols"]["bias_variance"]["reference"] == "analytic_sampling_expectation"


def test_collinear_ols_variance_explodes_and_ridge_reduces_parameter_mse() -> None:
    # Hoerl & Kennard (1970) core theorem: collinear OLS parameter variance explodes as tr((X^T X)^{-1})
    collinear_x = [[1.0, 0.0], [1.0, 1e-3], [0.0, 1e-3], [1.0, -1e-3]]
    beta = [1.0, 1.0]
    ols_bv = assess_ridge_sampling(collinear_x, beta, ridge_lambda=0.0, noise_sigma=0.1)
    ridge_bv = assess_ridge_sampling(collinear_x, beta, ridge_lambda=0.05, noise_sigma=0.1)
    assert ols_bv["variance"] > 100.0
    assert ridge_bv["parameter_expected_mse"] < ols_bv["parameter_expected_mse"]
    mc = empirical_sampling_risk(collinear_x, beta, ridge_lambda=0.05, noise_sigma=0.1, repeats=200, seed=3)
    assert mc["status"] == "ready"
    assert abs(mc["parameter_expected_mse"] - ridge_bv["parameter_expected_mse"]) < 0.35 * ridge_bv["parameter_expected_mse"] + 0.02


def test_rank_deficient_ols_is_named_undetermined_without_zero_padding() -> None:
    spec = PaperBenchmarkSpec(samples=12, features=4, sigma=0.02, seed=5)
    dataset = spec.dataset("neg_assumption")
    report = ridge_family({"X": dataset["design"], "y": dataset["labels"], "ridge_lambdas": [0.0, 0.5]})
    assert report["design"]["rank"] == 3
    assert report["ols"]["status"] == "undetermined"
    assert report["ols"]["reason"] == "rank_deficient_ols"
    assert "weights" not in report["ols"]
    assert report["ridge"][0]["status"] == "ready"


def test_placebo_false_positive_is_counted() -> None:
    spec = PaperBenchmarkSpec(samples=12, features=4, sigma=0.02, seed=5)
    fits = _run_spec(spec)
    fits["placebo"]["ols"]["weights"] = [0.5, 0.0, 0.0, 0.0]
    score = spec.score(fits)
    assert score["scores"]["false_positive"]["count"] == 1
    assert score["scores"]["false_positive"]["value"] == 1.0


def test_ridge_reuses_new_input_without_shared_state() -> None:
    first_x, first_beta = analytic_design(12, 4), analytic_truth(4)
    second_x, second_beta = analytic_design(9, 3), analytic_truth(3)
    first_y, second_y = analytic_labels(first_x, first_beta, 0.0, 0), analytic_labels(second_x, second_beta, 0.0, 0)
    first = ridge_family({"X": first_x, "y": first_y, "ridge_lambdas": [0.0]})
    second = ridge_family({"X": second_x, "y": second_y, "ridge_lambdas": [0.0]})
    assert first["design"]["features"] == 4 and second["design"]["features"] == 3
    assert max(abs(got - want) for got, want in zip(first["ols"]["weights"], first_beta)) < 1e-8
    assert max(abs(got - want) for got, want in zip(second["ols"]["weights"], second_beta)) < 1e-8


def test_bias_variance_fixed_design_correlation_and_rank_gate() -> None:
    x = [[1, 0], [0, 1], [1, 1]]
    independent = bias_variance({"X": x, "beta": [1, 2], "noise_sigma": 0.5})
    shared = bias_variance({"X": x, "beta": [1, 2], "noise_sigma": 0.5, "source_correlation": 1})
    assert independent["irreducible_noise"] == 0.25
    assert shared["variance"] > independent["variance"]
    assert shared["assumptions"]["source_correlation"] == 1
    assert bias_variance({"X": [[1, 1], [2, 2]], "beta": [1, 2]})["status"] == "undetermined"
    with pytest.raises(ValueError, match="source_correlation"):
        bias_variance({"X": x, "beta": [1, 2], "source_correlation": 1.1})


def test_geman_1992_zero_noise_still_has_nonzero_resampling_variance() -> None:
    # Core correction from Geman et al. (1992): deterministic targets still exhibit
    # strictly positive estimator variance across varying finite training sets.
    indep = resampling_evaluate({"estimator_kind": "knn", "train_size": 8, "repeats": 24, "k_neighbors": 1, "noise_sigma": 0.0, "seed": 7})
    assert indep["status"] == "ready"
    assert indep["irreducible_noise"] == 0.0
    assert indep["variance"] > 1e-3

    # Reusing an identical source blocks independent-draw SE shrinkage and fails require_independent_draws.
    reused = resampling_evaluate({"estimator_kind": "knn", "train_size": 8, "repeats": 24, "k_neighbors": 1, "noise_sigma": 0.0, "replicated_source": True, "require_independent_draws": True, "seed": 7})
    assert reused["status"] == "rejected"
    assert reused["reason"] == "reused_identical_training_source"
    assert reused["effective_independent_replicates"] == pytest.approx(1.0)


def test_worker_actions_emit_addressable_receipts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import worker_op_paper_gauntlet as mod

    store_dir = tmp_path / "store"
    monkeypatch.setenv("ATLAS_STORE", str(store_dir))

    class FakeWorker:
        def atlas_context(self) -> AtlasContext:
            return AtlasContext(store_root=str(store_dir), workspace=str(ROOT))

    contract = schema_id("specimen_operator_report")
    result = mod.op_paper_gauntlet(
        FakeWorker(),
        {"op": "paper_gauntlet", "action": "run_triplet", "output_contract": contract, "persist_to_store": True, "spec": {"samples": 12, "features": 4, "sigma": 0.02, "seed": 5}},
    )
    report = result[0]["done"]["output"]["value"]
    assert report["family"] == "paper" and report["action"] == "run_triplet"
    assert report["scores"]["scores"]["recovery"]["value"] > 0.8
    assert report["scores"]["scores"]["rejection"]["accepted_when_expected_reject"] == []
    context = AtlasContext(store_root=str(store_dir), workspace=str(ROOT))
    assert context.get_json(report["receipt"]["digest"])["action"] == "run_triplet"
    assert "receipt" not in context.get_json(report["artifact_ref"]["digest"])
    response = mod.op_paper_gauntlet(
        FakeWorker(),
        {"op": "paper_gauntlet", "action": "bias_variance", "output_contract": contract, "persist_to_store": True, "X": [[1, 0], [0, 1], [1, 1]], "beta": [1, 2], "noise_sigma": 0.1},
    )
    reading = response[0]["done"]["output"]["value"]["reading"]
    assert reading["status"] == "ready" and math.isfinite(reading["expected_prediction_error"])


def test_worker_modes_are_discovered_as_planner_operations() -> None:
    from atlas_runtime.derivation_program import catalog_operations
    from worker_protocol import mode_index, operation_index

    rows = operation_index(discovery=True)
    parent = next(row for row in rows if row["name"] == "paper_gauntlet")
    assert parent["status"] == "ready"
    assert parent["extensions"]["worker"]["ports"]["output"] == schema_id("specimen_operator_report")
    indexed = catalog_operations([], set(), [*rows, *mode_index(rows)])
    for action in ("run_triplet", "fit", "bias_variance", "registry"):
        op = f"worker_mode:paper_gauntlet/{action}"
        assert op in indexed
        assert indexed[op]["automatic"] is True


def test_worker_rejects_unknown_action() -> None:
    import worker_op_paper_gauntlet as mod

    with pytest.raises(ValueError):
        mod.op_paper_gauntlet(None, {"op": "paper_gauntlet", "action": "unknown"})
