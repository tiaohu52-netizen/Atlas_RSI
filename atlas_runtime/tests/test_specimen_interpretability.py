import math
from types import SimpleNamespace

import pytest

from atlas_runtime.adapters.executable import PolynomialModel
from atlas_runtime.model_exploration import explore
from atlas_runtime.specimens.active import Surface, interpolate, research
from atlas_runtime.specimens.envelope import declaration as envelope_declaration
from atlas_runtime.specimens.hypotheses import discriminate
from atlas_runtime.specimens.interpret import explain
from atlas_runtime.specimens.replay import verify


def test_group_screening_resolves_pure_cross_split_interaction():
    """A pure two-way term gives no signal to any proper subset group, yet
    the straddling-pair probe still recovers both member axes."""
    axes = tuple(f"x{i}" for i in range(16))
    calls = []

    def observe(active):
        calls.append(tuple(active))
        s = set(active)
        return (1.0 + 3.0 * ("x3" in s and "x11" in s),)

    surface = Surface(axes, observe, {}, forward_calls=lambda: len(calls))
    report = research(surface, 20, seed=41, max_axes=4, screen_axes=True)
    assert len(calls) <= 20
    assert "axis_screening" in report
    screening = report["axis_screening"]
    assert ["x3", "x11"] in screening["pair_axes"]
    assert {"x3", "x11"} <= set(report["axes"])
    assert screening["queries"][1]["decision"] == "pair_resolved"
    fitted = PolynomialModel(report["specimen"])
    assert fitted.forward(("x3", "x11")) == pytest.approx((4.0,))
    assert fitted.forward(()) == pytest.approx((1.0,))


def test_group_screening_recovers_hidden_active_axes_within_budget():
    axes = tuple(f"x{i}" for i in range(16))
    calls = []

    def observe(active):
        calls.append(tuple(active))
        s = set(active)
        # Main effects make the axes group-screenable; the joint term is
        # what the corner study has to falsify and then identify.
        return (1.0 + 2.0 * ("x3" in s) + 1.5 * ("x11" in s)
                + 3.0 * ("x3" in s and "x11" in s),)

    surface = Surface(axes, observe, {}, forward_calls=lambda: len(calls))
    report = research(surface, 20, seed=41, max_axes=4, screen_axes=True)
    assert len(calls) <= 20
    assert "axis_screening" in report
    assert {"x3", "x11"} <= set(report["axes"])
    assert report["axis_screening"]["assumption"] == "no_exact_group_cancellation"
    fitted = PolynomialModel(report["specimen"])
    assert fitted.forward(("x3", "x11")) == pytest.approx((7.5,))
    assert fitted.forward(()) == pytest.approx((1.0,))


def test_extended_hypotheses_propose_additive_and_gate_rivals():
    axes = ("a", "b", "c", "d")
    # Only the reference and the full conjunction are measured. The current
    # specimen predicts 0 on singletons; OR/XOR-gate and additive rivals
    # distribute the same effect differently on unmeasured masks.
    observed = {0: (0.,), 15: (1.,)}
    coefficients = interpolate(observed)
    pool = [m for m in range(16) if m not in observed]
    errors = []
    choice = discriminate(observed, coefficients, pool, 1e-6, 12, axes, (), errors)
    assert choice is not None and not errors
    _, info = choice
    names = {f["hypothesis"] for f in info["forecasts"]}
    assert any("additive" in name or "pairwise" in name or "gate" in name for name in names)


def test_commit_chain_is_independent_of_observations_and_detects_tampering(tmp_path):
    from atlas_runtime.model_exploration import _save

    axes = ("a", "b", "c")
    surface = Surface(axes, lambda s: (1.0 + 2.0 * ("a" in s) - 5.0 * ({"a", "b"} <= set(s)),), {})
    report = research(surface, 10, seed=7)
    assert "commit_chain" in report
    assert report["commit_chain"]["observation_independent"] is True
    assert report["commit_chain"]["count"] > 0

    path = _save(tmp_path, report["specimen"])
    replay = verify(path, report)
    assert replay["consistent"] and replay["commit_chain_valid"] is True

    # Editing a recorded readout afterwards cannot break the pre-observation
    # commitment, because observations never enter the chain.
    mutated_obs = {**report, "trials": [dict(r) for r in report["trials"]]}
    for row in mutated_obs["trials"]:
        if "prediction" in row and "observed" in row:
            row["observed"] = [999.0]
            break
    assert verify(path, mutated_obs)["commit_chain_valid"] is True

    # Editing a frozen prediction afterwards MUST fail the chain check.
    tampered = {**report, "trials": [dict(r) for r in report["trials"]]}
    for row in tampered["trials"]:
        if "prediction" in row:
            row["prediction"] = [row["prediction"][0] + 0.5]
            break
    assert verify(path, tampered)["commit_chain_valid"] is False


def test_exact_walsh_shapley_sobol_and_sign_reversal_explanation():
    axes = ("a", "b", "c")

    def observe(active):
        a = 1.0 if "a" in active else 0.0
        b = 1.0 if "b" in active else 0.0
        return (1.0 + a + b - 3.0 * a * b,)

    report = research(Surface(axes, observe, {}), 10, seed=41)
    assert report["exhaustive"]
    exp = explain(report["specimen"], result=report, tolerance=1e-6)
    assert exp["exact_decomposition"] is True
    assert exp["coverage_ratio"] == pytest.approx(1.0)
    out0 = exp["outputs"][0]
    # f(0,0,0)=1, f(1,1,1)=0; phi_a = 1 - 1.5 = -0.5, phi_b = -0.5, phi_c = 0.
    shapley = out0["shapley"]
    assert shapley["a"] == pytest.approx(-0.5)
    assert shapley["b"] == pytest.approx(-0.5)
    assert shapley["c"] == pytest.approx(0.0)
    assert sum(shapley.values()) == pytest.approx(-1.0)
    order_shares = out0["order_variance_share"]
    assert sum(order_shares.values()) == pytest.approx(1.0)
    assert order_shares[2] > 0.0
    assert out0["axis_roles"]["c"] == "inactive"
    assert out0["sign_reversals"]
    rev = out0["sign_reversals"][0]
    assert set(rev["axes"]) == {"a", "b"}
    assert out0["counterfactuals"]
    assert exp["summary_zh"]


def test_envelope_specimen_explanation_and_explore_wiring(tmp_path):
    samples = {
        (0.0, 0.0): (0.0,),
        (1.0, 0.0): (1.0,),
        (0.0, 1.0): (0.0,),
    }
    doc = envelope_declaration(samples, 1.5, ("u", "v"), ((0.0, 1.0), (0.0, 1.0)), {"quantity": "score"})
    exp_env = explain(doc, tolerance=1e-6)
    assert exp_env["format"] == "atlas-lipschitz-specimen-v1"
    assert exp_env["exact_decomposition"] is False
    assert exp_env["outputs"][0]["widest_uncertainty_probe"]["width"] > 0.0
    assert exp_env["summary_zh"]

    # Also verify explore() attaches explanation on a real artifact run.
    from examples.autonomous_models import emit
    from atlas_runtime import adapters

    emit(tmp_path / "models")
    worker = SimpleNamespace(
        device="cpu",
        load=lambda spec: adapters.load(spec, device="cpu"),
        unload=lambda spec: None,
    )
    res = explore(worker, dict(id="exp-explain", model=str(tmp_path / "models" / "interior.artifact"), trials=20))
    assert "explanation" in res
    assert res["explanation"]["outputs"]
    assert res["explanation"]["summary_zh"]
