import random
from fractions import Fraction

import pytest
import torch

from atlas_runtime.specimens.continuous.exact_graph import (
    Capture,
    capture_module,
    captured_sensitivity,
    certify_conditions_box,
)
from atlas_runtime.specimens.continuous.regional_operators import (
    derive_regions,
    regional_attribution,
)


def build_mlp():
    torch.manual_seed(11)
    model = torch.nn.Sequential(
        torch.nn.Linear(3, 6),
        torch.nn.ReLU(),
        torch.nn.Linear(6, 4),
        torch.nn.Tanh(),
        torch.nn.Linear(4, 2),
    ).double()
    return torch.jit.script(model.eval()), model


CENTER = [0.2, -0.1, 0.3]
RADIUS = 0.4


def capture(symbols=("x0", "x1", "x2"), shadows=CENTER):
    scripted, eager = build_mlp()
    cap = Capture()
    outputs = capture_module(cap, scripted, list(symbols), list(shadows))
    return cap, eager, outputs


def reference(eager, point):
    with torch.no_grad():
        return eager(torch.tensor([point], dtype=torch.float64))[0].tolist()


def small_box(radius=0.01):
    return [[Fraction(center) - Fraction(radius), Fraction(center) + Fraction(radius)] for center in CENTER]


def wide_box(radius=RADIUS):
    return [[Fraction(center) - Fraction(radius), Fraction(center) + Fraction(radius)] for center in CENTER]


def test_capture_matches_torch_forward_at_the_shadow():
    cap, eager, outputs = capture()
    expected = reference(eager, CENTER)
    got = [float(outputs[0][index].value) for index in range(2)]
    assert got == pytest.approx(expected, abs=1e-9)


def test_small_box_certifies_and_wide_box_keeps_three_valued_honesty():
    cap, _, _ = capture()
    small = certify_conditions_box(cap, small_box())
    assert small["certified"] is True
    wide = certify_conditions_box(cap, wide_box())
    assert wide["certified"] is False
    assert any(row["satisfied"] is False for row in wide["conditions"])
    assert all("margin_lower" in row for row in small["conditions"])


def test_sensitivity_enclosures_contain_autograd_gradients_inside_the_region():
    cap, eager, _ = capture()
    box = small_box()
    report = captured_sensitivity(cap, box, output=0)
    assert report["region_certified"] is True
    rng = random.Random(5)
    for _ in range(12):
        point = [float(low) + rng.random() * float(high - low) for low, high in box]
        tensor = torch.tensor([point], dtype=torch.float64, requires_grad=True)
        value = eager(tensor)[0][0]
        value.backward()
        gradient = tensor.grad[0].tolist()
        for index, name in enumerate(cap.symbol_names):
            interval = report["sensitivities"][name]
            assert interval["lower"] - 1e-9 <= gradient[index] <= interval["upper"] + 1e-9


def test_derive_regions_and_regional_composition_run_for_a_module_capture():
    cap, eager, _ = capture()
    derived = derive_regions(wide_box(), cap=cap, max_depth=4)
    assert derived["certified_boxes"]
    assert 0 < derived["certified_volume_fraction"] <= 1.0
    assert derived["boundary_candidate_boxes"] or derived["certified_volume_fraction"] == 1.0

    def certifier(box, shadow):
        return captured_sensitivity(cap, box, output=0)

    report = regional_attribution(
        cap, None, CENTER, derived["regions"], position=0, output=0, certifier=certifier
    )
    assert report["format"] == "atlas-regional-attribution-v1"
    assert report["regions_certified"] == len(derived["regions"])
    assert report["cross_region"]["sign_agreement"]
    assert "uniform" in next(iter(report["cross_region"]["sign_agreement"].values()))


def test_unsupported_ops_fail_closed():
    torch.manual_seed(3)
    model = torch.nn.Sequential(torch.nn.Linear(3, 3), torch.nn.Softplus()).double()
    scripted = torch.jit.script(model.eval())
    with pytest.raises(ValueError, match="unsupported module graph op"):
        capture_module(Capture(), scripted, ["x0", "x1", "x2"], CENTER)