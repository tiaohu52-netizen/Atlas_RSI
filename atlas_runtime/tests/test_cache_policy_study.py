from copy import deepcopy

import pytest

from atlas_runtime.cache_policy_search import explore, regions
from atlas_runtime.cache_policy_study import read_panel, run
from examples.cache_query_model import closed_form_kl, specimen


def recipe():
    return dict(space=dict(where={"kind": ["value"]}, partition=["head"], head_axis=1,
                           choices=[dict(bits=b, axis=-1) for b in (2,4,8)], trials=9),
                budget={"fraction": .609375}, mixture=dict(nominal={"a": .985, "b": .015}),
                max_control_logit_error=1e-5, holdout_unit="prefix")


def panel(prefix, extra=False):
    queries = [dict(id="x", source="a", tokens=[17]), dict(id="y", source="b", tokens=[18])]
    if extra:
        queries.append(dict(id="difference", source="unseen", tokens=[19]))
    return [dict(id="unit-" + str(prefix[0]), prefix=prefix, queries=queries)]


def test_discovered_heads_and_actual_suffix_forwards_match_closed_form():
    model = specimen(345)
    study = recipe()
    fit = run(model, dict(study=study, panel=panel(list(range(16)))))
    assert fit["search"]["exhaustive"] and fit["search"]["measured"] == 9
    freeze = fit["frozen"]
    assert freeze["payload"]["selected"] == {"nominal":"2.0", "robust":"1.1"}
    assert [g["labels"] for g in freeze["payload"]["regions"]] == [{"head":0}, {"head":1}]
    ids = list(range(15, -1, -1))
    audit = run(model, dict(study=study, panel=panel(ids, True), frozen=freeze))
    assert audit["selected"] == freeze["payload"]["selected"] and audit["new_sources"] == ["unseen"]
    assert audit["shared_prefixes"] == audit["shared_queries"] == audit["emitted_tokens"] == 0
    rows = model.values.weight.detach().view(20, 2, 16)[ids].tolist()
    for name, trial in audit["candidates"].items():
        bits = [(2,4,8)[int(k)] for k in name.split(".")]
        for src, gates in [("a", (1,0)), ("b", (0,1)), ("unseen", (1,-1))]:
            assert trial["losses"][src] == pytest.approx(closed_form_kl(rows, gates, bits), abs=2e-7)
        size = trial["prefixes"]["unit-15"]["bytes"]
        expected = len(ids) * (2*16*4 + (2*4) + (16*sum(bits)//8))
        assert size["payload"] == expected
    risk = audit["frozen_policy_readings"]
    assert risk["robust"]["worst_regret"] < risk["nominal"]["worst_regret"]
    assert set(audit["audit_oracle"]["source_bounds"]) == {"a","b"}
    with pytest.raises(ValueError, match="overlaps calibration"):
        aliased = panel(list(range(16)))
        aliased[0]["prefix"] = [aliased[0]["prefix"]]
        run(model, dict(study=study, panel=aliased, frozen=freeze))
    forged = deepcopy(freeze)
    forged["payload"]["selected"]["nominal"] = "0.0"
    with pytest.raises(ValueError, match="digest"):
        run(model, dict(study=study, panel=panel(ids), frozen=forged))


def test_prefix_batch_is_counted_as_independent_units_and_aliases_cannot_leak():
    rows = [{"id":"batch", "prefix":[[2,3],[5,7]], "queries":[dict(id="s",source="text",tokens=[[11],[13]])]}]
    normalized, prefixes, pairs = read_panel(rows)
    assert [r["id"] for r in normalized] == ["batch[0]","batch[1]"]
    assert len(prefixes) == len(pairs) == 2
    duplicate = dict(normalized[0], id="other spelling", prefix=[[2,3]])
    with pytest.raises(ValueError, match="same prefix"):
        read_panel([*rows, duplicate])
    with pytest.raises(ValueError, match="each observed prefix"):
        read_panel([dict(rows[0], queries=[dict(id="s",source="text",tokens=[11])])])


def test_measurements_change_which_joint_intervention_is_examined_with_a_fixed_budget():
    slots = [dict(layer=i, kind="novel", shape=[1,1,4,8]) for i in range(3)]
    cells = regions(slots, {"partition":["layer"]})
    def search(effects):
        def evaluate(state):
            loss = 1. - sum(effect for x,effect in zip(state,effects) if x)
            return dict(losses={"one":loss, "two":loss}, cost=sum(state))
        return explore(cells, [None,{"bits":3,"axis":-1}], 5, evaluate, limit=2)
    for effects, expected in [([.15,.3,.01], (1,1,0)), ([.01,.3,.15], (0,1,1))]:
        readings, trace = search(effects)
        assert len(readings) == 5 and expected in readings and not trace["exhaustive"]
        assert trace["observations"][-1]["reason"] == "measured-neighbour forecast"
        assert max(abs(x) for x in trace["observations"][-1]["interaction"].values()) < 1e-14


def test_partial_search_honours_the_declared_source_range():
    def evaluate(state):
        a, b, c = state
        return dict(cost=sum(state), losses={"ordinary": 10-4*a-3*b, "other": 10-5*c})
    unrestricted, _ = explore([1,2,3], [0,1], 5, evaluate, 2)
    bounded, _ = explore([1,2,3], [0,1], 5, evaluate, 2, {"other":[0,0]})
    assert (1,0,1) in unrestricted and (1,1,0) in bounded
