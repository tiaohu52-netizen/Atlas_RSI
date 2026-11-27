import weakref

import pytest
import torch

from atlas_runtime import cache_policy_study as study
from examples.cache_query_model import specimen


def _rows(start, end):
    return [dict(id=f"prefix-{i}",prefix=[i,3,i,5],
                 queries=[dict(id="a",source="first",tokens=[17]),dict(id="b",source="second",tokens=[18,19])])
            for i in range(start,end)]


def test_one_prepared_prefix_reproduces_the_complete_panel_without_extra_forwards(monkeypatch):
    model=specimen(73)
    config=dict(space=dict(partition=["head"],where={"kind":["value"]},head_axis=1,
                           choices=[dict(bits=3,axis=-1),dict(bits=5,axis=-1)],trials=4))
    fit=study.run(model,dict(study=config,panel=_rows(0,2)))
    audit=dict(study=config,panel=_rows(2,8),frozen=fit["frozen"])
    construct=study._experiments
    refs=[]
    peaks=[]
    def measured(*args):
        out=construct(*args)
        refs.extend(weakref.ref(exp) for _,exp in out[0])
        peaks.append(sum(r() is not None for r in refs))
        return out
    monkeypatch.setattr(study,"_experiments",measured)
    panel=study.run(model,dict(audit,resident_prefixes=6))
    assert max(peaks)==6
    mem=panel.pop("cache_residency")
    assert mem["max_prepared_prefixes"]==6 and mem["peak_retained_tensor_bytes"]>0
    for limit in [1,2,4]:
        peaks.clear()
        current=study.run(model,dict(audit,resident_prefixes=limit))
        observed=current.pop("cache_residency")
        assert max(peaks)==observed["max_prepared_prefixes"]==limit
        assert observed["peak_retained_tensor_bytes"] * 6 == mem["peak_retained_tensor_bytes"] * limit
        assert current==panel
        assert all(ref() is None for ref in refs)
    with pytest.raises(ValueError,match="positive integer"):
        study.run(model,dict(audit,resident_prefixes=0))


def test_frozen_coordinates_follow_labels_across_different_slot_enumerations(monkeypatch):
    model = specimen(73)
    config = dict(space=dict(partition=["kind"], choices=[None, dict(bits=3, axis=-1)], trials=4))
    fit = study.run(model, dict(study=config, panel=_rows(0, 2)))
    request = dict(study=config, panel=_rows(2, 5), frozen=fit["frozen"], resident_prefixes=2)
    expected = study.run(model, request)
    assert expected["candidates"]["0.1"]["losses"] != expected["candidates"]["1.0"]["losses"]
    discover = study.regions
    seen = []

    def reordered(slots, space):
        groups = discover(slots, space)
        seen.append(1)
        return list(reversed(groups)) if len(seen) % 2 else groups

    monkeypatch.setattr(study, "regions", reordered)
    assert study.run(model, request) == expected
    monkeypatch.setattr(study, "regions", lambda slots, space: discover(slots, space)[:-1])
    with pytest.raises(ValueError, match="frozen cache partitions"):
        study.run(model, request)


def test_provider_can_report_custom_retained_tensors_and_shared_views_are_counted_once():
    allocation = torch.zeros(64)

    class Provider:
        def atlas_retained_tensors(self):
            return iter((allocation[:1], allocation[1:]))

    assert study._retained_storage([(None, Provider()), (None, Provider())]) == allocation.untyped_storage().nbytes()
    assert study._retained_storage([(None, object())]) is None


def test_adaptive_fit_can_recompute_controls_with_one_resident_prefix(monkeypatch):
    model = specimen(73)
    request = dict(study=dict(space=dict(partition=["kind"], choices=[None, dict(bits=3, axis=-1)],
                                         trials=4)), panel=_rows(0, 3))
    calls = []
    model.register_forward_pre_hook(lambda model, args: calls.append(1))
    complete = study.run(model, request)
    assert len(calls) == complete["forwards"] == 39
    calls.clear()
    construct = study._experiments
    refs = []

    def measured(*args):
        result = construct(*args)
        refs.extend(weakref.ref(exp) for _, exp in result[0])
        assert sum(ref() is not None for ref in refs) == 1
        return result

    monkeypatch.setattr(study, "_experiments", measured)
    streamed = study.run(model, dict(request, resident_prefixes=1))
    assert len(calls) == streamed["forwards"] == 84
    assert streamed["repeated_setup_forwards"] == 45
    for key in ("controls", "candidates", "search", "selection", "frozen"):
        assert streamed[key] == complete[key]
    assert all(ref() is None for ref in refs)
