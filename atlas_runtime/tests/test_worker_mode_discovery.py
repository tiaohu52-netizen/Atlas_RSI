from copy import deepcopy
from pathlib import Path

import pytest

from atlas_runtime.derivation_program import catalog_operations,compile_program


def source():
    return {"name":"unfamiliar","status":"ready","extensions":{"worker":{
        "operation":"unfamiliar","module":"unfamiliar_plugin","modes":{
            "assess":{"request":{"action":"evaluate"},"ports":{"inputs":{"panel":{"schema":"external.panel/3","required":True}},
                       "output":"external.assessment/2"},"required":["panel"],"effect":"pure"},
            "apply":{"request":{"action":"apply"},"ports":{"inputs":{},"output":"external.commit/1"},"required":[],"effect":"write"}}}}}


def discover(row,monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2]/"python"))
    from worker_protocol import mode_index
    return catalog_operations([],set(),[row,*mode_index([row])])


def test_new_mode_flows_into_search_without_importing_model_and_cannot_change_action(monkeypatch):
    ops=discover(source(),monkeypatch)
    study={"inputs":{"external.panel/3":{"schema":"external.panel/3","value":[1]}},
           "targets":["external.assessment/2","external.commit/1"]}
    result=compile_program({"derive":study},ops)
    assert result["plan"]["status"]=="partial"
    assert result["plan"]["unresolved"]==["external.commit/1"]
    computed=result["program"]["steps"][0]
    assert computed["request"]=={"op":"unfamiliar","action":"evaluate"}
    assert computed["output_schema"]=="external.assessment/2"
    assert computed["bindings"]["panel"]["value"]["value"]==[1]
    change=deepcopy(study)
    change["methods"]={"override":{"operation":"worker_mode:unfamiliar/assess","request":{"action":"apply"}}}
    with pytest.raises(ValueError,match="contradicts"):
        compile_program({"derive":change},ops)


def test_duplicate_or_spoofed_dispatch_does_not_advertise_two_methods(monkeypatch):
    row=source()
    variants=row["extensions"]["worker"]["modes"]
    variants["apply"]["request"]=variants["assess"]["request"]
    with pytest.raises(ValueError,match="identical"):
        discover(row,monkeypatch)
    variants["apply"]["operation"]="other"
    with pytest.raises(ValueError,match="invalid"):
        discover(row,monkeypatch)
