import json
import math
from pathlib import Path

import pytest
import torch

from atlas_runtime.quantization_study import measure, sequence_ids
from atlas_runtime.specimens.quantized_readout import pack_codes
from external.executors.specimen_quantization import artifact


def study(tmp):
    case = dict(id="readout", parent=artifact(tmp, Path("parent"), {"weight":torch.zeros(2,2)}),
                training_sequences=[], max_head_bytes=9, candidates=[], panels={})
    for name, axis in [("toward-y",1), ("toward-x",0)]:
        q = torch.zeros(2,2,dtype=torch.int8)
        q[:,axis] = torch.tensor([1,-1])
        stored = artifact(tmp,Path(name),dict(packed=pack_codes(q,2),scales=torch.ones(2,1)))
        case["candidates"].append(dict(stored, id=name, group=2, bits=2))
    tokens = 10
    for panel in ("fit","test"):
        sources = {}
        for source, length, vector in [("short",2,[1,0]),("tail",3,[0,3])]:
            if panel == "test":
                vector = [3,0] if source == "short" else [0,1]
            values = torch.tensor(vector,dtype=torch.float32).reshape(1,1,2).expand(2,length,2)
            ids = torch.arange(tokens,tokens+2*length).reshape(2,length)
            tokens += 2*length
            sources[source] = artifact(tmp,Path(panel+source),dict(inputs=values.contiguous(),tokens=ids,
                                                                  logits=torch.zeros(2,length,2)))
        case["panels"][panel] = dict(sources=sources)
    config = dict(cases=[case], selection_panel="fit", seed=2,
                  mixture_selection=dict(choice="robust",nominal={"short":.95,"tail":.05},exact=True))
    path = tmp/"manifest.json"
    path.write_text(json.dumps(config),encoding="utf8")
    return config,path


def test_ragged_sources_freeze_both_choices_then_score_them_even_when_audit_reverses_order(tmp_path):
    spec,path = study(tmp_path)
    fit = measure(dict(manifest=path,panel="fit"))
    selected = fit["cases"][0]
    s = selected["mixture_selection"]
    assert selected["positions"] == 10 and selected["sequences"] == 4
    assert fit["candidate_head_calls"] == 4 and fit["reference_head_calls"] == 2
    assert set(s["costs"].values()) == {9} and s["source_counts"] == {"short":2,"tail":2}
    assert s["nominal"]["candidate"] == "toward-y" and s["robust"]["candidate"] == "toward-x" == selected["selected"]
    assert s["robust"]["worst_regret"] == pytest.approx(math.log(math.cosh(1)))
    assert s["nominal"]["worst_regret"] == pytest.approx(math.log(math.cosh(3)))
    assert set(selected["scores"]["toward-x"]["source_metrics"]) == {"short","tail"}
    test = measure(dict(manifest=path,panel="test",frozen=fit["freeze"]))
    row = test["cases"][0]
    audit = row["mixture_selection"]
    assert audit["status"] == "evaluated" and row["selected"] == s["robust"]["candidate"]
    assert audit["robust"]["worst_regret"] > audit["nominal"]["worst_regret"]
    assert audit["robust_minus_nominal_by_source"]["short"]["mean_delta_kl_nats"] > 0
    assert audit["robust_minus_nominal_by_source"]["tail"]["mean_delta_kl_nats"] < 0
    assert "freeze" not in test
    spec["mixture_selection"]["choice"] = "nominal"
    path.write_text(json.dumps(spec),encoding="utf8")
    assert measure(dict(manifest=path,panel="fit"))["cases"][0]["selected"] == s["nominal"]["candidate"]
    with pytest.raises(ValueError,match="manifest"):
        measure(dict(manifest=path,panel="test",frozen=fit["freeze"]))


def test_archived_goal_keeps_frozen_comparators_and_cost_scope(tmp_path):
    from python.worker_op_mixture_selection import REPORT_SCHEMA, op_mixture_selection
    from python.worker_op_quantization_study import SELECTION_SCHEMA

    _, manifest = study(tmp_path)
    selection = {"schema": SELECTION_SCHEMA, **measure({"manifest": manifest, "panel": "fit"})}
    request = {"quantization": selection, "output_contract": REPORT_SCHEMA}
    done = op_mixture_selection(None, request)[0]["done"]
    report = done["output"]["value"]
    assert done["n_forward"] == 0 and done["output"]["schema"] == REPORT_SCHEMA
    assert report["budget"] is None and report["source_bounds"] == {"readout": [0, 1]}
    assert report["archive_comparison"]["cases"]["readout"] == {
        "original_candidate": selection["cases"][0]["selected"],
        "candidate_bytes": {"toward-x": 9, "toward-y": 9},
    }
    with pytest.raises(ValueError, match="full simplex"):
        op_mixture_selection(None, dict(request, budget=9))
    selection["cases"][0]["selected"] = "different-case"
    with pytest.raises(ValueError, match="selection changed"):
        op_mixture_selection(None, request)


def test_new_or_missing_sources_retain_observations_but_scope_the_mixture_comparison(tmp_path):
    spec,path = study(tmp_path)
    case = spec["cases"][0]
    case["panels"]["test"]["sources"]["new"] = case["panels"]["test"]["sources"].pop("tail")
    path.write_text(json.dumps(spec),encoding="utf8")
    fit = measure(dict(manifest=path,panel="fit"))
    r = measure(dict(manifest=path,panel="test",frozen=fit["freeze"]))["cases"][0]
    assert r["selected"] == fit["cases"][0]["selected"]
    scoped = r["mixture_selection"]
    assert scoped["status"] == "incomplete_source_panel" and scoped["missing_sources"] == ["tail"]
    assert scoped["additional_sources"] == ["new"] and "new" in scoped["losses"]["toward-x"]
    assert "worst_regret" not in scoped and "robust" not in scoped


def test_reused_sequences_and_invalid_or_incomplete_source_labels_are_detected(tmp_path):
    spec,path = study(tmp_path)
    case = spec["cases"][0]
    short = case["panels"]["fit"]["sources"]["short"]
    case["panels"]["test"]["sources"]["short"] = short
    path.write_text(json.dumps(spec),encoding="utf8")
    fit = measure(dict(manifest=path,panel="fit"))
    with pytest.raises(ValueError,match="training or selection"):
        measure(dict(manifest=path,panel="test",frozen=fit["freeze"]))
    case["panels"]["fit"] = dict(short,sequence_sources={})
    path.write_text(json.dumps(spec),encoding="utf8")
    with pytest.raises(ValueError,match="label the measured sequence hashes"):
        measure(dict(manifest=path,panel="fit"))
    case["panels"]["fit"]["sequence_sources"] = dict(zip(sequence_ids(torch.tensor([[10,11],[12,13]])),["short","tail"]))
    path.write_text(json.dumps(spec),encoding="utf8")
    fit = measure(dict(manifest=path,panel="fit"))
    assert fit["cases"][0]["mixture_selection"]["source_counts"] == {"short":1,"tail":1}
    assert fit["reference_head_calls"] == 1 and fit["candidate_head_calls"] == 2
