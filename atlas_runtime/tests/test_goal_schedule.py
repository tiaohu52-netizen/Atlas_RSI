"""A research question chooses installed calculations, never an operator named in the question."""
import hashlib
import json
from pathlib import Path
import pytest
from atlas_runtime.goal_schedule import compile_goal
from atlas_runtime.research_context import checkpoint_fingerprint,frame_fingerprint


def operation(name, result, ports=None, **extras):
    return dict(kind="worker",operation=name,schema=result,version=None,automatic=True,
                fixed={},required=[],constraints=[],ports={k:{"schema":v,"required":True} for k,v in (ports or {}).items()},**extras)


def methods():
    return {
        "worker:gather":operation("gather","lab.readings",context={"model":"/model","frame":"/frame"},
                                  subject="/subject",source_calls=1),
        "worker:compare":operation("compare","lab.distance",{"values":"lab.readings"}),
        "worker:reduce":operation("reduce","lab.answer",{"distances":"lab.distance"},
                                  goals=["测量未注册名称的差值","Measure distances in the unfamiliar fixture"])}


def receipt(root,name,revision, *, value=3, source="gather", checkpoint=None, frame="f"):
    store=root/"experiment"/"store"
    collection=root/"experiment"/"tasks"/name
    collection.mkdir(parents=True,exist_ok=True)
    subject={"model":"fixture","revision":revision,"frame":frame,"checkpoint":checkpoint,"device":"cpu"}
    data=json.dumps({"schema":"lab.readings","subject":subject,"value":value}).encode()
    obj=hashlib.sha256(data).hexdigest()
    blob=store/"objects"/obj[:2]/obj
    blob.parent.mkdir(parents=True,exist_ok=True)
    blob.write_bytes(data)
    (collection/"task.json").write_text(json.dumps({"schema":"atlas.agent_task/1","id":name,"store":str(store),
        "steps":[{"id":"source","attempts":[{"status":"ready","number":1,"request":{"kind":"worker","request":{"op":source}},
                  "binding":{"kind":"artifact","schema":"lab.readings","object":obj}}]}]}),encoding="utf8")
    return obj


def plan(root,ops=None,goal="测量未注册名称的差值",ctx=None,**settings):
    if ctx is not None:settings["current"]=ctx
    r={"id":"t","goal":goal,"budget":20,"derive":settings}
    return compile_goal(r,ops or methods(),root,root)


def test_goal_only_an_unfamiliar_provider_is_proposed_and_costed(tmp_path):
    p=tmp_path/"checkpoint";p.mkdir();(p/"params").write_bytes(b"123")
    ctx={"model":str(p),"device":"cpu","frame":{"input_ids":[3]}}
    r=plan(tmp_path,ctx=ctx)
    assert r["plan"]["status"]=="ready"
    steps=r["program"]["steps"]
    assert [s["request"]["op"] for s in steps]==["gather","compare","reduce","derive_results"]
    assert steps[0]["options"]["device"]=="cpu" and steps[0]["request"]["model"]==str(p)
    assert r["plan"]["declared_cost"]["source_calls"]==1
    assert plan(tmp_path,ctx=ctx,limits={"source_calls":0})["plan"]["status"]=="cost_budget"


def test_archive_cases_run_separately_and_spoofed_source_never_enters(tmp_path):
    receipt(tmp_path,"first","revision_A")
    receipt(tmp_path,"second","revision_B")
    receipt(tmp_path,"forged","revision_C",source="generic_wrapper")
    r=plan(tmp_path)
    assert r["plan"]["status"]=="ready" and r["plan"]["declared_cost"]["source_calls"]==0
    assert r["plan"]["goal_resolution"]["archive_search"]["unknown_producer"]==1
    cases=r["plan"]["goal_resolution"]["subjects"]
    assert len(cases)==2 and {s["subject"]["revision"] for s in cases}=={"revision_A","revision_B"}
    for answer in r["plan"]["targets"]:
        prefix=answer.split("/")[0]+"/"
        for node in r["plan"]["graph"]:
            if node["product"].startswith(prefix): assert all(k.startswith(prefix) for k in node["dependencies"])
    assert plan(tmp_path,max_subjects=1)["plan"]["status"]=="subject_budget"


def test_stale_revision_and_changed_source_are_not_bound_to_current_frame(tmp_path):
    path=tmp_path/"weights";path.write_bytes(b"a")
    frame={"input_ids":[3]}
    ctx={"model":str(path),"frame":frame,"device":"cpu"}
    receipt(tmp_path,"first","r1",checkpoint=checkpoint_fingerprint(str(path)),frame=frame_fingerprint(frame))
    assert plan(tmp_path,ctx=ctx)["plan"]["declared_cost"]["source_calls"]==0
    assert plan(tmp_path,ctx=dict(ctx,revision="r2"))["plan"]["declared_cost"]["source_calls"]==1
    path.write_bytes(b"b")
    assert plan(tmp_path,ctx=ctx)["plan"]["declared_cost"]["source_calls"]==1


def test_colliding_goal_names_incomplete_scan_and_nonmatching_goals(tmp_path):
    ops=methods()
    ops["worker:other"]=operation("other","incompatible",goals=["测量未注册名称的差值"])
    assert plan(tmp_path,ops)["plan"]["status"]=="needs_method_selection"
    assert plan(tmp_path,goal="don't measure distances in the unfamiliar fixture")["plan"]["status"]=="unknown_goal"
    receipt(tmp_path,"t","r")
    assert plan(tmp_path,archive_limits={"directories":0})["plan"]["status"]=="archive_budget"
