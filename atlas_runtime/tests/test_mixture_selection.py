import itertools
import json
import math
import random
from fractions import Fraction

import pytest

from atlas_runtime.mixture_selection import select


def test_nominal_and_robust_choices_have_replayable_witnesses_and_the_same_budget():
    losses = {"one": {"ordinary": 0, "rare": 8}, "two": {"ordinary": 2, "rare": 2},
              "three": {"ordinary": 3, "rare": 0}, "expensive": {"ordinary": -50, "rare": -60}}
    request = dict(losses=losses, costs={"one": 11, "two": 10, "three": 12, "expensive": 20}, budget=12,
                   nominal={"ordinary": .97, "rare": .03})
    row = select(request)
    assert row["status"] == "selected"
    assert row["nominal"]["candidate"] == "one" and row["robust"]["candidate"] == "two"
    assert row["nominal"]["worst_regret"] == 8 and row["robust"]["worst_regret"] == 2
    for summary in row["candidates"].values():
        witness = summary["witness"]
        p = witness["mixture"]
        scores = {a: sum(p[s]*losses[a][s] for s in p) for a in row["eligible_candidates"]}
        assert min(scores.values()) == witness["competitor_loss"] == scores[witness["competitor"]]
        assert summary["worst_regret"] == scores[summary["candidate"]] - min(scores.values())
    shifted = dict(request, losses={a: {s:v + (10**19 if s == "rare" else 10**18) for s,v in row.items()}
                                    for a,row in losses.items()})
    assert select(shifted)["robust"]["worst_regret"] == 2
    assert select(shifted)["robust"]["candidate"] == "two"


def test_budget_retains_integer_byte_precision():
    big = 2**60
    row = select(dict(losses={"A":{"x":1}, "B":{"x":0}}, costs={"A":big, "B":big+1}, budget=big))
    assert row["eligible_candidates"] == ["A"] and row["robust"]["worst_regret"] == 0


def test_exact_loss_below_float_range_never_turns_into_zero_regret():
    r = select(dict(losses={"a":{"s":0}, "b":{"s":"1e-400"}}))
    assert Fraction(r["candidates"]["b"]["worst_regret"]) == Fraction("1e-400")
    with pytest.raises(ValueError, match="summing to one"):
        select(dict(losses={"a":{"s":0}}, nominal={"s":"0.99999999999999999999999"}))


def test_oracle_cannot_switch_actions_within_a_fixed_mixture():
    row = select(dict(losses={"left":{"a":0,"b":4}, "right":{"a":4,"b":0}, "both":{"a":1.5,"b":1.5}},
                      bounds={"a":[.5,.5],"b":[.5,.5]}, nominal={"a":1,"b":0}))
    assert row["robust"]["candidate"] == "both" and row["robust"]["worst_regret"] == 0
    assert row["nominal"]["candidate"] == "left" and row["nominal"]["worst_regret"] == .5


def _vertices(lo, hi):
    # All vertices of a box cut by one equality have at most one non-bound coordinate.
    points = set()
    for free in range(len(lo)):
        choices = [(lo[i], hi[i]) if i != free else (Fraction(0),) for i in range(len(lo))]
        for corner in itertools.product(*choices):
            mass = 1 - sum(corner)
            if lo[free] <= mass <= hi[free]:
                points.add(corner[:free] + (mass,) + corner[free+1:])
    return points


def test_box_solver_matches_exhaustive_independent_vertices_and_every_witness():
    rng = random.Random(107)
    for _ in range(75):
        d, n = rng.randrange(1, 6), rng.randrange(1, 8)
        sources, names = [f"s/{i}" for i in range(d)], [f"c.{j}" for j in range(n)]
        lo = [Fraction(rng.randrange(16), 15*d) for _ in sources]
        hi = [min(1, Fraction(1, d) + Fraction(rng.randrange(16), 15*d)) for _ in sources]
        values = {k:[Fraction(rng.randrange(-10, 18), rng.randrange(1, 10)) for _ in sources] for k in names}
        raw = {k:dict(zip(sources,map(str,row))) for k,row in values.items()}
        bounds = {s:[str(a),str(b)] for s,a,b in zip(sources,lo,hi)}
        result = select(dict(losses=raw, bounds=bounds, exact=True))
        vertices = _vertices(lo, hi)
        for name, candidate in result["candidates"].items():
            value = lambda k, p: sum(x*y for x,y in zip(values[k],p))
            regret = lambda p: value(name,p) - min(value(k,p) for k in names)
            worst = max(map(regret,vertices))
            witness = candidate["witness"]
            p = tuple(Fraction(witness["exact_mixture"][s]) for s in sources)
            assert Fraction(witness["exact_regret"]) == worst == regret(p)
            assert p in vertices
            assert value(witness["competitor"],p) == min(value(k,p) for k in names)


def test_pairing_inside_sources_and_order_invariance():
    losses = {"x":{"short":{"α/2":1, "α/1":3}, "tail":5}, "y":{"tail":4, "short":{"α/1":6, "α/2":0}}}
    result = select(dict(losses=losses, costs={"x":30,"y":20}))
    assert result["source_unit_counts"] == {"short":2,"tail":None}
    assert result["nominal"]["candidate"] == "y" and result["robust"]["candidate"] == "y"
    reversed_rows = {k:dict(reversed(list(v.items()))) for k,v in reversed(list(losses.items()))}
    assert result == select(dict(losses=reversed_rows, costs={"x":30,"y":20}))
    losses["y"]["short"] = {"α/2":0,"α/3":6}
    with pytest.raises(ValueError, match="paired units"):
        select(dict(losses=losses))


def test_missing_or_infeasible_sets_are_distinguished():
    data = {"candidate":{"a":1,"b":2}}
    assert select(dict(losses=data, costs={"candidate":20}, budget=19))["status"] == "infeasible_budget"
    assert select(dict(losses=data, bounds={"a":[0,.3], "b":[0,.4]}))["status"] == "infeasible_mixture"
    assert select(dict(losses=data, bounds={"a":[.75,1], "b":[.5,1]}))["status"] == "infeasible_mixture"
    assert select(dict(losses=data, bounds={"a":[.75,.3]}))["status"] == "infeasible_mixture"
    with pytest.raises(ValueError, match="requires a measured cost"):
        select(dict(losses=data, budget=3))
    with pytest.raises(ValueError, match="cover the measured sources"):
        select(dict(losses=data, nominal={"a":1}))
    with pytest.raises(ValueError, match="must be probabilities"):
        select(dict(losses=data, nominal={"a":.8,"b":.3}))
    with pytest.raises(ValueError, match="bounds may only name"):
        select(dict(losses=data, bounds={"unseen":[0,1]}))
    with pytest.raises(ValueError, match="finite number"):
        select(dict(losses={"q":{"a":math.nan}}))
    with pytest.raises(ValueError, match="different set of sources"):
        select(dict(losses={"q":{"a":1},"r":{"b":2}}))
    with pytest.raises(ValueError, match="nonnegative"):
        select(dict(losses=data, costs={"candidate":-1}))


def test_published_worker_returns_the_same_result_without_a_model():
    from python.worker_op_mixture_selection import op_mixture_selection

    request = {"op":"mixture_selection", "losses":{"plain":{"a":1}, "other":{"a":3}}, "exact":True}
    done, = op_mixture_selection(None, request)
    assert done["done"]["n_forward"] == 0
    assert json.loads(json.dumps(done["done"]["output"]["value"])) == select(request)


def _check_game_certificate(raw, result):
    # Reconstruct the matrix independently and enumerate every feasible source vertex.
    names = result["eligible_candidates"]
    sources = sorted(raw["losses"][names[0]])
    limits = [raw.get("bounds", {}).get(s, [0, 1]) for s in sources]
    lo, hi = zip(*[tuple(Fraction(str(v)) for v in b) for b in limits])
    vertices = _vertices(lo, hi)
    def loss(a, p):
        return sum(Fraction(str(raw["losses"][a][s])) * w for s,w in zip(sources,p))
    def parse(weights, keys):
        w = [Fraction(weights.get(k, "0")) for k in keys]
        assert min(w) >= 0 and sum(w) == 1
        return w
    def regret(a, p):
        return loss(a,p) - min(loss(b,p) for b in names)
    cert = result["randomized"]
    policy = parse(cert["exact_policy"], names)
    upper = max(sum(w*regret(a,p) for w,a in zip(policy,names)) for p in vertices)
    adverse = tuple(parse(cert["witness"]["exact_mixture"], sources))
    assert adverse in vertices
    assert upper == sum(w*regret(a,adverse) for w,a in zip(policy,names))
    assert min(loss(a,adverse) for a in names) == loss(cert["witness"]["competitor"],adverse)
    dual = [(Fraction(item["exact_weight"]),tuple(parse(item["exact_mixture"],sources))) for item in cert["dual"]]
    assert all(w > 0 and p in vertices for w,p in dual)
    assert sum(w for w,p in dual) == 1
    lower = min(sum(w*regret(a,p) for w,p in dual) for a in names)
    assert cert["exact_bounds"] == {"lower":str(lower), "upper":str(upper), "gap":str(upper-lower)}
    assert 0 <= lower <= upper <= Fraction(result["robust"]["witness"]["exact_regret"])
    return lower, upper


def test_randomized_complete_requests_have_strict_advantage_within_each_request_budget():
    pytest.importorskip("scipy.optimize")
    request = dict(losses={"a":{"short":0,"long":1}, "b":{"short":1,"long":0}, "oracle":{"short":-1,"long":-1}},
                   costs={"a":7, "b":9, "oracle":12}, budget=9, randomized=True, exact=True)
    r = select(request)
    assert r["robust"]["worst_regret"] == 1
    assert _check_game_certificate(request,r) == (Fraction(1,2),Fraction(1,2))
    game = r["randomized"]
    assert game["status"] == "exact" and game["policy"] == {"a":.5, "b":.5}
    assert game["max_realized_cost"] == 9 and game["expected_cost"] == 8


def test_interrupted_randomized_solve_still_reports_valid_two_sided_bounds():
    raw = dict(losses={"a":{"x":0,"y":2}, "b":{"x":3,"y":0}}, exact=True,
               bounds={"x":[.1,.8],"y":[.15,1]}, randomized={"max_iterations":0})
    r = select(raw)
    assert r["randomized"]["status"] == "bounded" and r["randomized"]["stop_reason"] == "iteration_budget"
    assert _check_game_certificate(raw,r)[0] == 0
    pytest.importorskip("scipy.optimize")
    r = select(dict(raw, randomized={"absolute_gap":"1/100000000"}))
    lower, upper = _check_game_certificate(raw,r)
    assert upper-lower < Fraction(1,10**8)


def test_random_games_with_source_bounds_achieve_verifiable_small_gaps():
    pytest.importorskip("scipy.optimize")
    rng = random.Random(73)
    for _ in range(18):
        values = {str(a):{str(s):rng.randrange(-10,20) for s in range(4)} for a in range(5)}
        bounds = {str(s):[rng.randrange(5)/20, (rng.randrange(10)+7)/20] for s in range(4)}
        request = dict(losses=values, bounds=bounds, randomized={"absolute_gap":"1/100000000"}, exact=True)
        r = select(request)
        lower, upper = _check_game_certificate(request,r)
        assert upper-lower <= Fraction(1,10**8)
