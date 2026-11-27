"""Worst next-target loss and distance to a failure under finite total variation shifts."""
from fractions import Fraction
import math

import numpy as np
from .continuation_locality import _ratio
from .loss_panel import CONTRAST_SCHEMA



def log_probabilities(logits):
    scores = np.asarray(logits, dtype=np.float64)
    if scores.ndim != 1 or not len(scores) or not np.isfinite(scores).all():
        raise ValueError("supply a finite, nonempty score vector")
    centered = scores - scores.max()
    result = centered - math.log(math.fsum(np.exp(centered)))
    if not np.isfinite(result).all():
        raise ValueError("centered log probabilities exceed the numerical range")
    return result


def _number(value):
    if isinstance(value, bool):
        raise ValueError("expected a finite number")
    n,d=Fraction(value).as_integer_ratio()
    return Fraction(int(n),int(d))


def cost_curve(costs, reference_weights, radii, threshold=0):
    """The submitted costs and weights are exact rational values, including binary floats."""
    if not len(costs) or not reference_weights:
        raise ValueError("supply costs for all outcomes and positive reference mass")
    costs = [_number(c) for c in costs]
    mass = {}
    for tag, weight in reference_weights.items():
        i = int(tag)
        if isinstance(tag, bool) or str(i) != str(tag) or not 0 <= i < len(costs) or i in mass:
            raise ValueError("reference weights require distinct, valid outcome indices")
        mass[i] = _number(weight)
    if min(mass.values()) < 0 or sum(mass.values()) == 0:
        raise ValueError("reference weights must be nonnegative and have positive sum")
    total = sum(mass.values())
    mass = {i: w/total for i, w in mass.items() if w}
    radii = [_number(radius) for radius in radii]
    if any(r < 0 or r > 1 for r in radii):
        raise ValueError("TV is half the L1 distance and lies in [0,1]")

    nominal = sum(w*costs[i] for i, w in mass.items())
    sink = max(range(len(costs)), key=costs.__getitem__)
    ceiling = costs[sink]
    donors = sorted((i for i in mass if costs[i] < ceiling), key=lambda i: (costs[i], i))
    target = _number(threshold)
    def transport(radius, stop=None):
        used, mean, moves = Fraction(0), nominal, []
        for i in donors:
            if used >= radius or (stop is not None and mean >= stop):
                break
            slope = ceiling - costs[i]
            moved = min(mass[i], radius-used)
            if stop is not None:
                moved = min(moved, (stop-mean)/slope)
            mean += moved*slope
            used += moved
            moves.append({"from": i, "to": sink, "mass": _ratio(moved)["fraction"]})
        return {"tv": _ratio(used), "mean": _ratio(mean), "moves": moves}
    crossing = transport(Fraction(1), target) if ceiling >= target else None
    return {"outcomes": len(costs), "reference_support": len(mass), "nominal": _ratio(nominal),
            "maximum_cost": _ratio(ceiling), "minimum_cost": _ratio(min(costs)), "threshold": _ratio(target),
            "first_at_or_above": crossing,
            "balls": [{"radius": _ratio(r)["fraction"], **transport(r)} for r in radii]}


def measure(req):
    weights=req["reference_weights"]
    coordinates={}
    if "loss_changes" in req:
        if "parent_logits" in req or "edited_logits" in req:
            raise ValueError("supply either loss changes or paired logits")
        costs = req["loss_changes"]
        semantics = "submitted costs"
        if isinstance(costs,dict) and costs.get("schema")==CONTRAST_SCHEMA:
            panel=costs
            labels=sorted(panel["changes"])
            if set(weights)!=set(labels):
                raise ValueError("name a reference weight for every measured material")
            weights={str(i):weights[label] for i,label in enumerate(labels)}
            costs=[panel["changes"][label] for label in labels]
            coordinates={"outcome_labels":labels,"parent":panel["parent"],"alternative":panel["alternative"],
                         "panel_sha256":panel["panel_sha256"]}
            semantics="alternative minus parent log loss, mean per document within each material (nats)"
    else:
        parent, edited = map(log_probabilities, (req["parent_logits"], req["edited_logits"]))
        if parent.shape != edited.shape:
            raise ValueError("paired logits require the same ordered outcome coordinates")
        costs = (parent-edited).tolist()
        semantics = "binary64 log p_parent minus log p_edited, natural units"
    return {**cost_curve(costs, weights, req.get("radii", []), req.get("threshold", 0)),
            "cost_semantics": semantics, **coordinates}
