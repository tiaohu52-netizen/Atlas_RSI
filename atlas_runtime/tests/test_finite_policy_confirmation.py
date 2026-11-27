from copy import deepcopy
from fractions import Fraction
from itertools import combinations
from math import comb

import pytest

from atlas_runtime.cooperative_lineage import digest
from atlas_runtime.finite_policy_confirmation import confirm, frame_entry, sample_ids, upper_population_count


def test_upper_count_has_declared_coverage_for_every_finite_population():
    n, sample, confidence = 8, 4, Fraction(4,5)
    for true_count in range(n+1):
        covered = 0
        for subset in combinations(range(n), sample):
            k = sum(i < true_count for i in subset)
            covered += upper_population_count(n, sample, k, confidence) >= true_count
        assert Fraction(covered, comb(n,sample)) >= confidence
    assert upper_population_count(9,9,4,.95) == 4


def test_confirm_freezes_action_before_measuring_the_disjoint_complement():
    queries = [dict(id=s, source=s, tokens=[t]) for s,t in [("a",17),("b",18)]]
    inputs = {str(i): dict(id=str(i), prefix=[i], queries=queries) for i in range(12)}
    frame = {i:frame_entry(r) for i,r in inputs.items()}
    cfg = dict(frame=frame, seed=73, sample_prefixes=9, margin_nats=0, confidence=.9,
               maximum_excess_fraction=.3, incumbent="nominal", contender="robust")
    study = dict(confirmation=cfg, budget={"bytes":12})
    fit = dict(selected=dict(nominal="A",robust="B"), protocol=digest(study), sources=["a","b"],
               experiment_implementation={"test":"codec"}, model={"state":"example","identity_version":2}, prefixes=[])
    frozen = dict(payload=fit, sha256=digest(fit))
    def request(which, violation=None, over=None):
        panel = [inputs[i] for i in sorted(which)]
        r = dict(frozen_sha256=frozen["sha256"], model=fit["model"], shared_prefixes=0, missing_sources=[],
                 experiment_implementation=fit["experiment_implementation"], identity_comparison="matched recorded execution bindings",
                 frame_units={k:frame[k] for k in which}, panel_sha256=digest(panel), candidates={})
        for name, fixed in [("A",{"a":0.,"b":1.}),("B",{"a":.2,"b":.3})]:
            records = {}
            for k in which:
                values = {"a":3.,"b":3.} if name=="B" and k==violation else fixed
                q = {s:dict(positions=1, mean_kl_nats=v, source=s, position_kl_nats=[[v]]) for s,v in values.items()}
                records[k] = dict(losses=values, queries=q, bytes={"original":20,"payload":14 if k==over and name=="B" else 10})
            means = {s:sum(p["losses"][s] for p in records.values())/len(records) for s in fixed}
            r["candidates"][name] = dict(prefixes=records, losses=means)
        return dict(frozen=frozen, study=study, report=r, panel=panel)
    sample = sample_ids(frame,9,73)
    first = request(sample)
    outcome = confirm(first)
    assert outcome["status"] == "decided" and outcome["decision"]["payload"]["adopted"] == "B"
    assert outcome["violations"] == 0 and outcome["upper_fraction"] <= .30
    decision = dict(decision=outcome["decision"],sample_report=first["report"],sample_panel=first["panel"])
    with pytest.raises(ValueError,match="registered sample"):
        confirm(dict(first,**decision))
    remaining = set(frame)-sample
    last = request(remaining, violation=sorted(remaining)[0])
    final = confirm(dict(last, **decision))
    assert final["adopted"] == "B" and final["population_violations"] == 1 and final["bound_covered"]
    cost_change = confirm(dict(request(remaining, over=sorted(remaining)[1]), **decision))
    assert cost_change["adopted"] == "B" and cost_change["frame_budget_violations"]["B"] == 1
    forged = deepcopy(outcome["decision"]["payload"])
    forged.update(adopted="unmeasured", upper_count=999, sample_violations=-2)
    with pytest.raises(ValueError, match="does not reproduce"):
        confirm(dict(last, **dict(decision,decision={"payload":forged, "sha256":digest(forged)})))
    corrupted = deepcopy(first)
    key = next(iter(sample))
    corrupted["report"]["frame_units"][key] = dict(frame[key], queries="another observation")
    with pytest.raises(ValueError,match="registered sample"):
        confirm(corrupted)
    incompatible = deepcopy(first)
    incompatible["report"]["experiment_implementation"] = {"test":"different"}
    with pytest.raises(ValueError,match="frozen fit"):
        confirm(incompatible)
