from fractions import Fraction

operation_description = "在精确有理域上判定两个符号系统是否等价：单项式提升等价，或分段多项式的盒/有界等价。"
operation_when_not = "它只判定符号系统的等价，不碰真实权重：提升越出单项式闭包时只回 undetermined；action 拼错直接报错。"

operation_effect = "read"
operation_required = ["action", "left", "right"]
operation_goals = [
   "判定单项式提升或分段多项式系统的等价性", "可判定性孤岛等价判定", "decide monomial lifted and piecewise polynomial equivalence",
   "PWL box and bounded equivalence decision", "可判定性等价判定"]


def _fraction(value):
    return Fraction(str(value))


def _poly_terms(terms, dim):
    poly = {}
    for term in terms:
        powers = tuple(int(p) for p in term["powers"])
        if len(powers) != dim:
            raise ValueError("powers length must equal dim")
        poly[powers] = poly.get(powers, Fraction(0)) + _fraction(term["value"])
    return {mono: coeff for mono, coeff in poly.items() if coeff}


def _plain(value):
    if isinstance(value, Fraction):
        return value.numerator if value.denominator == 1 else str(value)
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _pwl_system(spec):
    from atlas_runtime.specimens.pwl_regions import PiecewisePolynomialSystem

    dim = int(spec["dim"])
    guards = [([_fraction(v) for v in g["coefficients"]], _fraction(g["threshold"])) for g in spec["guards"]]
    branches = {
        tuple(bool(s) for s in branch["signs"]): [_poly_terms(terms, dim) for terms in branch["polynomials"]]
        for branch in spec["branches"]
    }
    return PiecewisePolynomialSystem(
        dim, guards, branches, _poly_terms(spec["readout"], dim), [_fraction(v) for v in spec["initial"]]
    )


def _lifted_spec(spec, action):
    from atlas_runtime.specimens.monomial_lift import (
        lift_affine_transition, lift_initial, lift_polynomial_transition,
        lift_readout, wire_matrix, wire_vector,
    )

    dim = int(spec["dim"])
    degree = int(spec["degree"])
    if action == "affine_lift_equivalence":
        matrix = [[_fraction(v) for v in row] for row in spec["matrix"]]
        offset = [_fraction(v) for v in spec["offset"]]
        transition = lift_affine_transition(matrix, offset, dim, degree)
    else:
        transitions = [_poly_terms(terms, dim) for terms in spec["transitions"]]
        transition = lift_polynomial_transition(transitions, dim, degree)
    if transition is None:
        return None
    initial = [_fraction(v) for v in spec["initial"]]
    readout = _poly_terms(spec["readout"], dim)
    return {
        "initial": {"start": wire_vector(lift_initial(initial, dim, degree))},
        "transitions": {"advance": wire_matrix(transition)},
        "readout": {"y": wire_vector(lift_readout(readout, dim, degree))},
    }


def op_decidability_island(worker, req):
    from atlas_runtime.linear_equivalence import LinearRepresentation, compare
    from atlas_runtime.specimens.pwl_regions import bounded_equivalence, box_equivalence

    action = req["action"]
    if action in ("affine_lift_equivalence", "polynomial_lift_equivalence"):
        lifted = []
        for side in ("left", "right"):
            spec = _lifted_spec(req[side], action)
            if spec is None:
                value = {"action": action, "status": "undetermined",
                         "reason": "monomial-closure-escaped", "side": side}
                return [{"done": {"output": {"schema": "application/json", "value": value},
                                  "n_forward": 0, "device": "cpu"}}]
            lifted.append(spec)
        report = compare(LinearRepresentation(lifted[0]), LinearRepresentation(lifted[1]))
        value = {"action": action, "status": report["status"], "comparison": report}
    elif action in ("pwl_box_equivalence", "pwl_bounded_equivalence"):
        systems = [_pwl_system(req[side]) for side in ("left", "right")]
        horizon = int(req["horizon"])
        if action == "pwl_box_equivalence":
            box = [(_fraction(lo), _fraction(hi)) for lo, hi in req["input_box"]]
            report = box_equivalence(systems[0], systems[1], box, horizon, budget=int(req.get("budget", 256)))
        else:
            alphabet = [_fraction(v) for v in req["alphabet"]]
            report = bounded_equivalence(systems[0], systems[1], alphabet, horizon)
        value = {"action": action, **report}
    else:
        raise ValueError(f"unknown decidability_island action: {action!r}")
    return [{"done": {"output": {"schema": "application/json", "value": _plain(value)},
                      "n_forward": 0, "device": "cpu"}}]