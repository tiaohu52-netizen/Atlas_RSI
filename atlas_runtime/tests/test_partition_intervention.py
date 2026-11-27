"""Independent dense-vocabulary controls for interventions inferred from compact forward observations."""
import math

import numpy as np
import pytest
import torch
from scipy.optimize import minimize
from scipy.special import softmax, xlogy

from atlas_runtime.forward_projections.partition_odds import project
from atlas_runtime.partition_intervention import law, response, solve


def fixture(seed):
    z = np.random.default_rng(seed).normal(0, 3, (7, 13))
    membership = np.array([0, 1, 2, 2, 1, 0, 2, 1, 2, 0, 2, 2, 1])
    groups = {name: np.flatnonzero(membership == i).tolist() for i, name in enumerate(["a", "b"])}
    observed = project(torch.tensor(z), {"groups": groups, "remainder": "other", "chunk_size": 2})
    return z, membership, law(observed)


@pytest.mark.parametrize("seed", [2, 11, 60])
def test_shared_bias_matches_full_vocabulary_and_independent_dual_minimization(seed):
    z, membership, measured = fixture(seed)
    names = measured["labels"]
    weights = np.arange(len(z), dtype=float)
    weights /= weights.sum()
    target = np.array([0.22, 0.13, 0.65])
    fitted = solve(measured, {"probabilities": dict(zip(names, target)), "row_weights": weights.tolist(),
                              "tolerance": 2e-12, "max_iterations": 3000})
    result = response(measured, fitted)
    shift = np.array([fitted["shifts"][name] for name in names])
    p = softmax(z, axis=1)
    q = softmax(z + shift[membership], axis=1)
    np.testing.assert_allclose(result["tv"], np.abs(p-q).sum(1)/2, atol=1e-14)
    np.testing.assert_allclose(result["kl_edited_to_parent"], (q*np.log(q/p)).sum(1), atol=1e-13)
    np.testing.assert_allclose(result["kl_parent_to_edited"], (p*np.log(p/q)).sum(1), atol=1e-13)
    assert max(abs(weights@np.array(result["probabilities"])-target)) <= 2e-12

    def objective(free):
        bias = np.r_[0., free]
        normalization = p@np.exp(bias[membership])
        value = weights@np.log(normalization) - target@bias
        dense = p*np.exp(bias[membership])/normalization[:, None]
        means = np.array([weights@dense[:, membership==k].sum(1) for k in range(len(names))])
        return value, (means-target)[1:]

    optimum = minimize(objective, np.zeros(2), jac=True, method="BFGS", options={"gtol": 1e-9})
    assert np.linalg.norm(optimum.jac) < 1e-8
    assert fitted["fit"]["dual_lower_nats"] == pytest.approx(-optimum.fun, abs=1e-12)
    assert abs(fitted["fit"]["numerical_duality_gap"]) < 2e-10


def test_excluded_support_and_primal_witness_after_one_iteration():
    z, membership, measured = fixture(4)
    fitted = solve(measured, {"probabilities": {"a": 0, "b": .4, "other": .6}, "max_iterations": 1})
    res = response(measured, fitted)
    assert fitted["fit"]["status"] == "iteration_limit"
    assert fitted["fit"]["primal_mass_residual"] < 1e-14
    assert fitted["fit"]["primal_row_residual"] < 1e-14
    assert fitted["fit"]["primal_nats"] >= fitted["fit"]["dual_lower_nats"] - 1e-13
    assert res["reverse_infinite"] and res["kl_parent_to_edited"] == [None]*len(z)
    p = softmax(z, axis=1)
    q = np.where(membership == 0, 0, p)
    q /= q.sum(1, keepdims=True)
    np.testing.assert_allclose(res["kl_edited_to_parent"], (xlogy(q,q)-q*np.log(p)).sum(1), atol=1e-13)


def test_same_partition_witness_cannot_identify_a_within_group_query():
    options = {"groups": {"both": [0, 1]}, "remainder": "rest"}
    laws = [law(project(torch.tensor([np.log(x).tolist()], dtype=torch.float64), options))
            for x in ([.6, .1, .3], [.1, .6, .3])]
    np.testing.assert_allclose(laws[0]["log_probabilities"], laws[1]["log_probabilities"], atol=2e-15)
    assert not math.isclose(.6, .1)
