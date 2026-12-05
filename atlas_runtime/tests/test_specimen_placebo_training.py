"""Placebo exams for the training instrument: symbolic gradient training must not create
dependence on an inert axis, and the training outcome must not depend on the placebo input value.
"""

import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from atlas_runtime.specimens.bridge import to_parametric, measured_values, to_multilinear
from atlas_runtime.specimens.polynomial_operators import study_polynomial

PLACEBO = {"format": "atlas-multilinear-specimen-v1", "axes": ["x", "y", "z"],
           "terms": [{"axes": sorted(a), "coefficient": c} for a, c in
                     [([], [2]), (["x"], [1]), (["y"], [3]), (["x", "y"], [5])]],
           "readout": {"leaves": []}, "reference": {"active": []}}


def corner_table(spec):
    table = {}
    n = len(spec["axes"])
    for corner in range(2 ** n):
        active = {axis for index, axis in enumerate(spec["axes"]) if (corner >> index) & 1}
        total = Fraction(0)
        for term in spec["terms"]:
            if all(a in active for a in term["axes"]):
                total += Fraction(term["coefficient"][0])
        table[corner] = total
    return table


def train(zval):
    declaration = to_parametric(PLACEBO)
    values = measured_values(PLACEBO)
    train_spec = {"kind": "gradient_step", "learning_rate": "1/10",
                  "samples": [{"inputs": {"x": "1", "y": "1", "z": zval}, "targets": ["9"], "weight": "2"}]}
    points = []
    for corner in range(8):
        point = {axis: str((corner >> index) & 1) for index, axis in enumerate(PLACEBO["axes"])}
        point.update({name: str(value) for name, value in values.items()})
        points.append(point)
    report = study_polynomial(declaration, declaration, {"constraints": [], "points": points},
                              {"train": train_spec}, ["train"], max_operations=10_000_000)
    assert report["status"] == "transportable"
    return report, declaration


def test_training_outcome_is_invariant_to_placebo_input_value():
    r0, _ = train("0")
    r1, _ = train("1")
    for key in ("parameters", "result"):
        assert key in r0 and key in r1
        assert r0[key] == r1[key], f"trained {key} must not depend on the placebo input value"


def test_trained_specimen_preserves_placebo_inertness_bitexactly():
    report, _declaration = train("0")
    rows = report["result"]["evaluations"]
    by_point = {tuple(sorted((k, v) for k, v in row["point"].items() if k in ("x", "y", "z"))): row["values"]
                for row in rows}
    matched = 0
    for key, values in by_point.items():
        point = dict(key)
        if point["z"] == "0":
            twin = dict(point)
            twin["z"] = "1"
            twin_key = tuple(sorted(twin.items()))
            if twin_key in by_point:
                assert by_point[twin_key] == values, (point, twin)
                matched += 1
    assert matched >= 4, "every (x,y) slice must have its z-twin evaluated"
    # non-vacuity control: training moved at least one corner away from the untrained surface
    untrained = {"00": Fraction(2), "10": Fraction(3), "01": Fraction(5), "11": Fraction(11)}
    moved = False
    for key, values in by_point.items():
        point = dict(key)
        xy = point["x"] + point["y"]
        if Fraction(values[0]) != untrained[xy]:
            moved = True
    assert moved, "control: training must not be a no-op"
