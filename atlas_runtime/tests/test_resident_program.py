import json
import math
from types import SimpleNamespace

import pytest
import torch

from atlas_runtime.prequential import update
from atlas_runtime.resident_research import CheckedRows
from atlas_runtime.tests.test_worker_live import PrefixModel, at, station, worker
from atlas_runtime.weight_coordinates import WeightCoordinates


def test_posterior_regret_matches_direct_joint_and_preserves_tiny_expert():
    prior = {"a": .05, "b": .95}
    result = None
    probabilities = [(.99, .02), (.1, .6), (.8, .4)]
    for pa, pb in probabilities:
        result = update({"a": -math.log(pa), "b": -math.log(pb)},
                        state=result["state"] if result else None, prior=None if result else prior)
    expected = -math.log(sum(w*math.prod(row[i] for row in probabilities)
                             for i,w in enumerate(prior.values())))
    assert result["state"]["mixed_nll"] == pytest.approx(expected)
    assert result["mixture_nll_upper"] >= expected
    huge = update({"a": 1e100, "b": 1e100}, prior=prior)
    assert {k: math.exp(v) for k,v in huge["state"]["log_weights"].items()} == pytest.approx(prior)
    with pytest.raises(ValueError):
        update({"c": 0.}, state=huge["state"])


def test_physical_coordinate_bits_are_independent_of_journal_and_tile(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    model = torch.nn.Linear(17,1,bias=False,dtype=torch.bfloat16)
    with torch.no_grad():
        model.weight.fill_(1)
    axis = dict(parameter="weight", start=2, stop=16, seed=2**64-1, scale=.5)
    original = model.weight.detach().view(torch.uint8).clone()
    cases = []
    for journal, tile in [("disk",1),("cpu",7)]:
        with pytest.raises(ArithmeticError):
            with WeightCoordinates(model,[axis],tile,journal) as path:
                assert path.physical_key([0]) == path.physical_key([1e-9])
                path.apply([-1])
                cases.append((path.physical_key([-1]),path.receipts(),model.weight.detach().clone()))
                assert path.peak_elements <= tile and path.bytes == 28
                path.kept = True
                raise ArithmeticError("interrupted")
        assert torch.equal(model.weight.view(torch.uint8),original)
    assert cases[0][:2] == cases[1][:2] and torch.equal(cases[0][2],cases[1][2])
    model.register_parameter("tied", model.weight)
    with pytest.raises(ValueError,match="overlap"):
        WeightCoordinates(model,[axis,dict(axis,parameter="tied")],3)
    assert list(tmp_path.iterdir()) == []


def test_screen_uses_real_bfloat_resolution_instead_of_duplicate_forwards(tmp_path,monkeypatch):
    from atlas_runtime.resident_research import _screen
    monkeypatch.setenv("ATLAS_TMPDIR",str(tmp_path))
    model = PrefixModel(dtype=torch.bfloat16)
    with torch.no_grad():
        model.readout.weight.fill_(2.)
    live = SimpleNamespace(model=model, device="cpu", _tail={}, _cache_kwargs=False, _expected_vocab=3)
    screen = dict(parameters=["readout.weight"],candidates=1,keep=1,block_elements=6,scale=.00001,seed=1)
    req = dict(screen=screen,fit=[dict(prefix=[0,1],target=2)],tile_elements=3,vocab_chunk=2)
    _,fixed = _screen(live,req)
    assert len(model.calls)==1 and fixed["trials"][0]["richardson_slope"] is None
    model.calls.clear()
    screen["max_probe_radius"] = 8192.
    axes, adaptive = _screen(live,req)
    trial = adaptive["trials"][0]
    assert trial["distinct_stored_states"]==5 and len(model.calls)==1+trial["additional_fit_passes"]
    assert trial["probe_radius"]>1 and axes[0]["scale"]>screen["scale"]
    assert torch.all(model.readout.weight==2)


def test_reopened_panel_cannot_silently_change(tmp_path):
    path = tmp_path / "panel.jsonl"
    rows = CheckedRows({"path": str(path)})
    path.write_text('{"prefix":[1],"target":2}\n')
    assert len(list(rows)) == rows.receipt["rows"] == 1
    path.write_text('{"target":2, "prefix":[1]}\n')
    list(rows)
    path.write_text('{"prefix":[1],"target":1}\n')
    with pytest.raises(ValueError, match="changed"):
        list(rows)


def test_research_reads_arbitrary_nested_output_and_rejects_wrong_continuation(monkeypatch):
    request, _ = station(PrefixModel(),monkeypatch)
    state = request("open", model="check",input_ids=[0,1])
    def study(state, method, **kwargs):
        return request("research",**at(state),study=dict(method=method,**kwargs))
    r = study(state, "reference_loss", objective=dict(kind="coordinate_mse",path=["logits"],coordinates=[0,1]),
              panel=[dict(inputs={"input_ids":[[0,1]]},target=[3,2])])
    assert r["research"]["value"] == pytest.approx(2.5)
    args = dict(axes=[dict(parameter="readout.weight",start=0,stop=1,scale=.1)],
                tile_elements=1,vocab_chunk=2,policies=dict(a=[0],b=[1]),target=2)
    score = study(state,"prequential_compare",**args)["research"]
    advanced = request("step",**at(state),reference_token=0)
    with pytest.raises(ValueError,match="same observed token"):
        study(advanced,"prequential_compare",**args,previous=score["continuation"])


def test_program_spills_shared_projections_and_releases_on_failure(tmp_path, monkeypatch):
    monkeypatch.setenv("ATLAS_TMPDIR", str(tmp_path))
    from worker_op_compute_sequence import op_compute_sequence
    runner = worker.Worker(SimpleNamespace(device="cpu"))
    steps=[dict(id="first",request=dict(op="prequential",events=[{"a":1,"b":2}])),
           dict(id="second",request=dict(op="prequential",events=[{"a":3,"b":1}]),
                bindings={"/state":{"step":"first","pointer":"/output/value/state"}})]
    outputs={"state": {"step":"first","pointer":"/output/value/state"},
             "result": {"step":"second","pointer":"/output/value"}}
    reports = [op_compute_sequence(runner,dict(steps=steps,outputs=outputs,preload_limit=1,
                projection_storage=storage))[0]["done"]["output"]["value"] for storage in ("memory","disk")]
    assert reports[0]["outputs"] == reports[1]["outputs"] and reports[1]["peak_spilled_bytes"] > 0
    assert reports[1]["load_counts"]["loads"] == 0 and reports[1]["final_memory"]["process_peak_rss_bytes"] > 0
    steps[-1]["request"]["events"] = [{"wrong":0}]
    with pytest.raises(ValueError):
        op_compute_sequence(runner,dict(steps=steps,outputs=outputs,preload_limit=1,projection_storage="disk"))
    assert runner._models.preload_limit is None and not list(tmp_path.iterdir())


def test_preload_evicts_before_construction_and_preserves_most_recent():
    from worker_model_cache import ModelCache
    cache = ModelCache()
    dropped = []
    cache.drop = dropped.append
    cache.put(("first",""), "first")
    cache.put(("second",""), "second")
    cache.get(("first",""))
    cache.preload_limit = 2
    cache.prepare_load()
    assert dropped == ["second"] and cache.resident() == ["first"]
