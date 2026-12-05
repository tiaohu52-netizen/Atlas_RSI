"""Prepare or summarize a native Agent study of exact mathematical representations of a learned projection."""
import argparse
import json
from pathlib import Path


def delayed_example():
    # Both systems emit zero until the third successive pulse; a reset clears the memory.
    zero = dict(initial={"rest":[1]},transitions={"pulse":[[1]],"reset":[[1]]},readout={"signal":[0]})
    shift = dict(initial={"rest":[1,0,0,0]},transitions={
        "pulse":{"entries":[[0,1,1],[1,2,1],[2,3,1],[3,3,1]]},
        "reset":{"entries":[[i,0,1] for i in range(4)]}},readout={"signal":[0,0,0,1]})
    words = [[]]
    for size in (1,2):
        words.extend([word+[a] for word in list(words) if len(word)==size-1 for a in zero["transitions"]])
    return dict(op="linear_equivalence",left=zero,right=shift,probes=[dict(start="rest",word=w) for w in words])


def prepare(model, panel, freeze, directory):
    selected = json.loads(freeze.read_bytes())
    axes = selected["axes"]
    name = axes[0]["parameter"].removesuffix(".bias")
    rows = list(range(axes[0]["start"],axes[0]["stop"]))
    cases = [dict(inputs={"input_ids":[json.loads(line)["input_ids"][:-1]]},position=[0,-1])
             for line in panel.read_text(encoding="utf8").splitlines() if line.strip()]
    request = dict(op="affine_representation",model=str(model.resolve()),module=name,weight_layout="out_in",
                   rows=rows,axes=axes,tile_elements=4,expected_parent_sha256=selected["base_model_digest"],
                   arms={"original":[0]*len(axes),"frozen":selected["candidate"]}, initial="original",
                   expected_edits_sha256={"frozen":selected["candidate_edits_sha256"]},
                   alternative_output=rows[0],cases=cases,directory=str(directory.resolve()))
    extract = dict(id="extract",request=request)
    def ref(key):
        return dict(step="extract",pointer="/output/value/"+key)
    steps=[extract]
    for label,arm in (("equivalence","right"),("ambiguity","alternative")):
        steps.append(dict(id=label,request={"op":"linear_equivalence"},bindings={"/left":ref("left"),"/right":ref(arm)}))
    steps.append(dict(id="delayed",request=delayed_example()))
    outputs={s["id"]:dict(step=s["id"],pointer="/output/value") for s in steps if s is not extract}
    for field in ("observations","interpolation","edits","state_sha256","artifacts"):
        outputs[field]=ref(field)
    program=dict(op="compute_sequence",steps=steps,outputs=outputs,projection_storage="disk",preload_limit=1)
    return dict(id="learned-affine-equivalence",goal="比较实际学习权重的纯数学表示并给出可区分的干预",
                budget=1,steps=[dict(kind="worker",id="proof",options={"device":"cpu"},request=program)])


def provision_reload(report,directory):
    path=report["outputs"]["artifacts"]["right"]
    request=dict(op="explore_model",id="reload-exact-model",model=path,trials=8,specimen_dir=str(directory.resolve()),
                 experiment=dict(initial_state="unit-0",action_sequence=["original","frozen","original"],
                    recursion=dict(depth=2, virtual_trials=3,
                                   points=[[0,0,0],[0,1,0],[0,1,1],[1,1,0],[1,0,1],[1,1,1]],
                                   audit_points=[[0,0,1]])))
    return dict(id="reload-exact-model",goal="研究纯数学模型的干预顺序",budget=1,
                steps=[dict(kind="worker",id="study",options={"device":"cpu"},request=request)])


def command_control(report):
    from atlas_runtime.specimens.linear_model import read_definition
    paths=report["outputs"]["artifacts"]
    right=read_definition({"path":paths["right"]})
    right["transitions"]["frozen"]=right["transitions"]["original"]
    return dict(op="linear_equivalence",left={"path":paths["left"]},right=right,
                probes=[dict(start=s,word=[]) for s in right["initial"]])


def summary(report,reload=None,control=None,direct=None):
    rows=report["outputs"]
    exact, alt = rows["equivalence"],rows["ambiguity"]
    assert exact["status"]=="equivalent" and alt["status"]=="different"
    samples=rows["observations"]
    assert [r["input_sha256"] for r in samples["original"]] == [r["input_sha256"] for r in samples["frozen"]]
    delayed=rows["delayed"]
    assert all(p["equal"] for p in delayed["probes"]) and delayed["witness"]["word"]==["pulse"]*3
    extra={}
    if reload is not None:
        extra["reloaded_mathematical_model"]=dict(model_artifact=Path(reload["model"]).stem,
                target=reload["observation_target"], mathematical_model_calls=reload["model_forward_calls"],
                independent_checkpoint_forwards=0,recursive_status=reload["recursive_study"]["status"],
                depth=reload["recursive_study"]["requested_depth"],virtual_calls=reload["recursive_study"]["virtual_calls"])
    if control is not None:
        assert control["status"]=="different" and all(p["equal"] for p in control["probes"])
        extra["unmapped_intervention"]=dict(unaltered_initial_generators=len(control["probes"]),
                distinguishing_word=control["witness"]["word"],start=control["witness"]["start"])
    if direct is not None:
        extra["agent_research_model"]=dict(model_artifact=Path(direct["model"]).stem,
                calls=direct["model_forward_calls"],status=direct["replay"]["consistent"])
    return dict(**extra,source_model_sha256=rows["state_sha256"],module="TinyStories-1M, transformer.h.1.mlp.c_fc",
                mathematical_artifact_sha256={k:Path(v).stem for k,v in rows["artifacts"].items()},
                frozen_edit=rows["edits"]["frozen"],load_counts=report["load_counts"],
                model_forwards=sum(s["forwards"] for s in report["steps"]), fitted_inputs=len(samples["original"]),
                input_width=samples["original"][0]["input_width"],observed_coordinates=exact["output_names"],
                maximum_absolute_backend_error={arm:max(r["maximum_absolute_error"] for r in obs) for arm,obs in samples.items()},
                actual_backend_dtype=sorted({r["output_dtype"] for obs in samples.values() for r in obs}),
                physical_intervention_max_backend_change=max(abs(x-y) for a,b in zip(samples["original"],samples["frozen"])
                                                            for x,y in zip(a["backend"],b["backend"])),
                represented_initial_family="origin and all coordinate unit inputs; closed under all affine combinations",
                equivalence={k:exact[k] for k in ("status","state_dimensions","reachable_rank","applied_action_pairs","actions")},
                fitted_alternative={"observed_affine_rank":rows["interpolation"]["affine_rank"],"known_exact_residual":0,
                                    "perturbed_output":rows["interpolation"]["output"],"distinguishing_input":alt["witness"]},
                delayed_counterexample=dict(matching_probes=len(delayed["probes"]),witness=delayed["witness"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="action",required=True)
    prep=modes.add_parser("prepare")
    for key in ("model","panel","freeze","destination"):
        prep.add_argument(key,type=Path)
    report=modes.add_parser("summarize")
    for key in ("report","destination"):
        report.add_argument(key,type=Path)
    for key in ("reload","control","direct"):
        report.add_argument("--"+key,type=Path)
    for command in ("prepare-reload","prepare-control"):
        p=modes.add_parser(command)
        for key in ("report","destination"):
            p.add_argument(key,type=Path)
    args=parser.parse_args()
    if args.action=="prepare":
        value=prepare(args.model,args.panel,args.freeze,args.destination.parent/"models")
    else:
        data=json.loads(args.report.read_bytes())
        if args.action=="prepare-reload":
            value=provision_reload(data,args.destination.parent/"fitted")
        elif args.action=="prepare-control":
            value=command_control(data)
        else:
            optional=[json.loads(p.read_bytes()) if p else None for p in (args.reload,args.control,args.direct)]
            value=summary(data,*optional)
    args.destination.write_text(json.dumps(value,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
