import random
from fractions import Fraction as F
from itertools import product

from atlas_runtime.specimens.monomial_lift import monomial_basis
from atlas_runtime.specimens.pwl_island import PiecewiseLinearSystem
from atlas_runtime.specimens.pwl_island import bounded_equivalence as linear_bounded_equivalence
from atlas_runtime.specimens.pwl_island import region_divergence as linear_region_divergence
from atlas_runtime.specimens.pwl_regions import (
    PiecewisePolynomialSystem,
    bounded_equivalence,
    box_equivalence,
    region_divergence,
)


def rand_fraction(rng):
    return F(rng.randint(-3, 3), rng.randint(1, 4))


def oracle_eval(terms, x):
    total = F(0)
    for term in terms:
        value = F(term["value"])
        for var, power in enumerate(term["powers"]):
            value *= x[var] ** power
        total += value
    return total


def oracle_run(spec, inputs):
    x = [F(v) for v in spec["initial"]]
    outputs = []
    trace = []
    for u in inputs:
        x[0] += F(u)
        signs = tuple(
            sum(F(g["coefficients"][j]) * x[j] for j in range(spec["dim"])) >= F(g["threshold"])
            for g in spec["guards"]
        )
        branch = next(b for b in spec["branches"] if tuple(b["signs"]) == signs)
        x = [oracle_eval(terms, x) for terms in branch["polynomials"]]
        outputs.append(oracle_eval(spec["readout"], x))
        trace.append(signs)
    return outputs, trace


def terms_to_poly(terms, dim):
    poly = {}
    for term in terms:
        mono = tuple(term["powers"])
        assert len(mono) == dim
        poly[mono] = poly.get(mono, F(0)) + F(term["value"])
    return poly


def build_system(spec):
    dim = spec["dim"]
    guards = [([F(c) for c in g["coefficients"]], F(g["threshold"])) for g in spec["guards"]]
    branches = {
        tuple(b["signs"]): [terms_to_poly(terms, dim) for terms in b["polynomials"]]
        for b in spec["branches"]
    }
    return PiecewisePolynomialSystem(
        dim, guards, branches, terms_to_poly(spec["readout"], dim), [F(v) for v in spec["initial"]]
    )


def random_spec(rng, dim=2, guard_count=2, degree=2):
    guards = [
        {"coefficients": [str(rand_fraction(rng)) for _ in range(dim)], "threshold": str(rand_fraction(rng))}
        for _ in range(guard_count)
    ]
    monos = monomial_basis(dim, degree)
    branches = []
    for signs in product((False, True), repeat=guard_count):
        polys = [
            [{"powers": list(m), "value": str(rand_fraction(rng))} for m in monos if rng.random() < 0.4]
            for _ in range(dim)
        ]
        branches.append({"signs": list(signs), "polynomials": polys})
    readout = [{"powers": list(m), "value": str(rand_fraction(rng))} for m in monos if rng.random() < 0.5]
    initial = [str(rand_fraction(rng)) for _ in range(dim)]
    return {"dim": dim, "guards": guards, "branches": branches, "readout": readout, "initial": initial}


def line_spec(scale_true, scale_false, readout_terms):
    return {
        "dim": 1,
        "guards": [{"coefficients": ["1"], "threshold": "0"}],
        "branches": [
            {"signs": [True], "polynomials": [[{"powers": [1], "value": scale_true}]]},
            {"signs": [False], "polynomials": [[{"powers": [1], "value": scale_false}]]},
        ],
        "readout": readout_terms,
        "initial": ["0"],
    }


def old_to_new_spec(guard, threshold, branches, readout, initial):
    dim = len(initial)

    def linear_terms(row):
        return [
            {"powers": [1 if j == k else 0 for j in range(dim)], "value": str(v)}
            for k, v in enumerate(row) if v
        ]

    return {
        "dim": dim,
        "guards": [{"coefficients": [str(g) for g in guard], "threshold": str(threshold)}],
        "branches": [
            {"signs": [True], "polynomials": [linear_terms(row) for row in branches[0]]},
            {"signs": [False], "polynomials": [linear_terms(row) for row in branches[1]]},
        ],
        "readout": linear_terms(readout),
        "initial": [str(v) for v in initial],
    }


def test_run_matches_independent_oracle():
    rng = random.Random(9)
    for _ in range(6):
        spec = random_spec(rng)
        system = build_system(spec)
        inputs = [rand_fraction(rng) for _ in range(5)]
        assert system.run(inputs) == oracle_run(spec, inputs)


def test_multiguard_bounded_equivalence_matches_stepwise_oracle():
    rng = random.Random(42)
    alphabet = [F(0), F(1), F(-1)]
    horizon = 3
    for _ in range(8):
        spec_a = random_spec(rng)
        spec_b = random_spec(rng)
        sys_a, sys_b = build_system(spec_a), build_system(spec_b)
        differing = None
        for length in range(1, horizon + 1):
            for seq in product(alphabet, repeat=length):
                out_a, _ = oracle_run(spec_a, seq)
                out_b, _ = oracle_run(spec_b, seq)
                if out_a != out_b:
                    differing = seq
                    break
            if differing is not None:
                break
        result = bounded_equivalence(sys_a, sys_b, alphabet, horizon)
        if differing is None:
            assert result["equivalent"] is True
            assert result["horizon"] == horizon
        else:
            assert result["equivalent"] is False
            witness = result["witness"]
            seq = witness["inputs"]
            out_a, _ = oracle_run(spec_a, seq)
            out_b, _ = oracle_run(spec_b, seq)
            position = witness["position"]
            assert out_a[position] != out_b[position]
            assert witness["values"] == [out_a[position], out_b[position]]


def test_equivalent_inequivalent_region_divergence_controls():
    rng = random.Random(31)
    spec = random_spec(rng)
    sys_base = build_system(spec)
    assert bounded_equivalence(sys_base, build_system(spec), [F(0), F(1)], 3)["equivalent"] is True
    shifted = {**spec, "readout": spec["readout"] + [{"powers": [0, 0], "value": "1"}]}
    result = bounded_equivalence(sys_base, build_system(shifted), [F(0), F(1)], 3)
    assert result["equivalent"] is False
    position = result["witness"]["position"]
    assert result["witness"]["values"][1] - result["witness"]["values"][0] == 1
    assert position == 0
    flat_branch = [[{"powers": [1, 0], "value": "1"}], [{"powers": [0, 1], "value": "1"}]]
    guards_a = [{"coefficients": ["1", "0"], "threshold": "0"},
                {"coefficients": ["0", "1"], "threshold": "1"}]
    guards_b = [guards_a[0], {"coefficients": ["0", "1"], "threshold": "1000"}]
    branches_all = [{"signs": list(signs), "polynomials": flat_branch}
                    for signs in product((False, True), repeat=2)]
    flat_a = {"dim": 2, "guards": guards_a, "branches": branches_all,
              "readout": [{"powers": [1, 0], "value": "1"}], "initial": ["0", "2"]}
    flat_b = {**flat_a, "guards": guards_b}
    sys_flat_a, sys_flat_b = build_system(flat_a), build_system(flat_b)
    assert bounded_equivalence(sys_flat_a, sys_flat_b, [F(0), F(1)], 3)["equivalent"] is True
    assert region_divergence(sys_flat_a, sys_flat_b, [F(0), F(1)], 3)["diverge"] is True


def test_box_same_system_certified_equivalent():
    spec = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    system = build_system(spec)
    box = [(F(1), F(2))] * 3
    result = box_equivalence(system, system, box, 3)
    assert result["status"] == "equivalent"
    assert result["horizon"] == 3
    assert result["region_sequences"] == 1
    assert result["certification"] == "exact-rational-interval-bounds"


def test_box_readout_shift_witness_exact():
    spec_a = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    spec_b = line_spec("2", "3", [{"powers": [1], "value": "1"}, {"powers": [0], "value": "1"}])
    box = [(F(1), F(2))] * 3
    result = box_equivalence(build_system(spec_a), build_system(spec_b), box, 3)
    assert result["status"] == "different"
    witness = result["witness"]
    inputs = witness["inputs"]
    assert all(lo <= u <= hi for u, (lo, hi) in zip(inputs, box))
    out_a, _ = oracle_run(spec_a, inputs)
    out_b, _ = oracle_run(spec_b, inputs)
    position = witness["position"]
    assert witness["values"] == [out_a[position], out_b[position]]
    assert out_b[position] - out_a[position] == 1


def test_box_guard_sign_change_is_undetermined():
    spec = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    system = build_system(spec)
    result = box_equivalence(system, system, [(F(-1), F(1))] * 2, 2)
    assert result["status"] == "undetermined"
    assert result["reason"] == "guard-sign-not-certified"


def test_box_excludes_infeasible_regions_soundly():
    spec_a = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    spec_b = line_spec("2", "5", [{"powers": [1], "value": "1"}])
    sys_a, sys_b = build_system(spec_a), build_system(spec_b)
    positive = box_equivalence(sys_a, sys_b, [(F(1), F(2))] * 2, 2)
    assert positive["status"] == "equivalent"
    negative = box_equivalence(sys_a, sys_b, [(F(-2), F(-1))] * 2, 2)
    assert negative["status"] == "different"
    inputs = negative["witness"]["inputs"]
    out_a, _ = oracle_run(spec_a, inputs)
    out_b, _ = oracle_run(spec_b, inputs)
    position = negative["witness"]["position"]
    assert negative["witness"]["values"] == [out_a[position], out_b[position]]


def vanishing_readout():
    roots = [F(0), F(1), F(1, 2), F(1, 3), F(2, 3), F(1, 4), F(3, 4), F(1, 5), F(2, 5), F(3, 5), F(4, 5)]
    poly = {(0,): F(1)}
    for root in roots:
        updated = {}
        for mono, coeff in poly.items():
            lifted = (mono[0] + 1,)
            updated[lifted] = updated.get(lifted, F(0)) + coeff
            updated[mono] = updated.get(mono, F(0)) - coeff * root
        poly = updated
    return [{"powers": [mono[0]], "value": str(coeff)} for mono, coeff in poly.items() if coeff]


def test_box_nonzero_difference_without_rational_witness_is_undetermined():
    identity_branch = [{"signs": [], "polynomials": [[{"powers": [1], "value": "1"}]]}]
    spec_a = {"dim": 1, "guards": [], "branches": identity_branch,
              "readout": vanishing_readout(), "initial": ["0"]}
    spec_b = {**spec_a, "readout": []}
    result = box_equivalence(build_system(spec_a), build_system(spec_b), [(F(0), F(1))], 1)
    assert result["status"] == "undetermined"
    assert result["reason"] == "witness-not-found"
    out_a, _ = oracle_run(spec_a, [F(1, 7)])
    out_b, _ = oracle_run(spec_b, [F(1, 7)])
    assert out_a != out_b


def test_degenerate_boxes_reproduce_single_sequence_decisions():
    spec_a = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    spec_b = line_spec("2", "5", [{"powers": [1], "value": "1"}])
    sys_a, sys_b = build_system(spec_a), build_system(spec_b)
    alphabet = [F(1), F(-1)]
    horizon = 2
    for seq in product(alphabet, repeat=horizon):
        result = box_equivalence(sys_a, sys_b, [(u, u) for u in seq], horizon)
        out_a, _ = oracle_run(spec_a, seq)
        out_b, _ = oracle_run(spec_b, seq)
        assert (result["status"] == "equivalent") == (out_a == out_b)
        if out_a != out_b:
            assert result["witness"]["inputs"] == list(seq)


def test_cross_validation_with_single_guard_piecewise_linear():
    rng = random.Random(17)
    alphabet = [F(0), F(1), F(-2)]
    horizon = 3
    dim = 2
    for _ in range(6):
        guard = [rand_fraction(rng) for _ in range(dim)]
        threshold = rand_fraction(rng)
        branches = [[[rand_fraction(rng) for _ in range(dim)] for _ in range(dim)] for _ in range(2)]
        readout = [rand_fraction(rng) for _ in range(dim)]
        initial = [rand_fraction(rng) for _ in range(dim)]
        guard_b = [rand_fraction(rng) for _ in range(dim)]
        threshold_b = rand_fraction(rng)
        branches_b = [[[rand_fraction(rng) for _ in range(dim)] for _ in range(dim)] for _ in range(2)]
        old_a = PiecewiseLinearSystem(dim, guard, threshold, branches, readout, initial)
        old_b = PiecewiseLinearSystem(dim, guard_b, threshold_b, branches_b, readout, initial)
        new_a = build_system(old_to_new_spec(guard, threshold, branches, readout, initial))
        new_b = build_system(old_to_new_spec(guard_b, threshold_b, branches_b, readout, initial))
        old_result = linear_bounded_equivalence(old_a, old_b, alphabet, horizon)
        new_result = bounded_equivalence(new_a, new_b, alphabet, horizon)
        assert old_result["equivalent"] == new_result["equivalent"]
        if not old_result["equivalent"]:
            assert old_result["witness"]["inputs"] == new_result["witness"]["inputs"]
            assert old_result["witness"]["position"] == new_result["witness"]["position"]
            assert old_result["witness"]["values"] == new_result["witness"]["values"]
        old_div = linear_region_divergence(old_a, old_b, alphabet, horizon)
        new_div = region_divergence(new_a, new_b, alphabet, horizon)
        assert old_div["diverge"] == new_div["diverge"]


def test_worker_op_box_equivalence():
    from python.worker_op_decidability_island import op_decidability_island

    spec = line_spec("2", "3", [{"powers": [1], "value": "1"}])
    shifted = line_spec("2", "3", [{"powers": [1], "value": "1"}, {"powers": [0], "value": "1"}])
    req = {"action": "pwl_box_equivalence", "left": spec, "right": shifted,
           "input_box": [["1", "2"], ["1", "2"]], "horizon": 2}
    done = op_decidability_island(None, req)[0]["done"]
    assert done["output"]["schema"] == "application/json"
    value = done["output"]["value"]
    assert value["status"] == "different"
    assert value["witness"]["values"] == [2, 3]
    req = {"action": "pwl_bounded_equivalence", "left": spec, "right": spec,
           "alphabet": ["0", "1"], "horizon": 2}
    value = op_decidability_island(None, req)[0]["done"]["output"]["value"]
    assert value["equivalent"] is True