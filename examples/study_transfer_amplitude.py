"""Prepare competing virtual predictions along a frozen physical direction on previously opened panels."""
import argparse
import hashlib
import json
from pathlib import Path


def prepare(previous,root,target):
    initial=json.loads((previous/"report.json").read_bytes())["outputs"]
    original=json.loads((previous/"task.json").read_bytes())
    program=original["steps"][0]["request"]
    source=program["steps"][2]["request"]["study"]
    frozen=json.loads(target.read_bytes())
    if frozen["expected_weight_chain"]!=source["parent_sha256"]:
        raise ValueError("the declared endpoints must share a parent")
    root.mkdir(parents=True,exist_ok=True)
    groups={}
    for label,panel in source["panels"].items():
        groups[label]={}
        for name,ref in panel.items():
            effects=initial["exchange"]["arms"]["original"]["sources"][name]["natural_rows"][label]
            rows=[json.loads(line) for line in Path(ref["path"]).read_bytes().splitlines()]
            for row,effect in zip(rows,effects,strict=True):
                if row["document"]!=effect["document"] or row["target"]!=effect["target"]:
                    raise ValueError("historical position identity mismatch")
                row["stratum"]="harmed" if effect["loss"]>0 else "preserved_or_improved"
            groups[label][name]=rows
    request=dict(method="transfer_mechanism",phase="amplitude",tested_direction=dict(axes=frozen["axes"],
                 point=frozen["candidate_point"],edits_sha256=frozen["expected_candidate_sha256"]),
                 panels=groups,parent_sha256=source["parent_sha256"],source_prior=source["source_prior"],
                 events_path=str((root/"events.ndjson").resolve()),h=.0625,levels=[-.5,-.25,.03125,.125,.25,.375,.5,.75],
                 max_gradient_elements=1024,boundary_probe=dict(factors=[.5,1.5],maximum_alpha=1.),
                 physical_trials=5,journal="disk",tile_elements=4,vocab_chunk=2048)
    steps=[program["steps"][0],dict(id="measure",request=dict(op="live",action="research",study=request)),program["steps"][-1]]
    job=dict(op="compute_sequence",steps=steps,outputs=dict(amplitude=dict(step="measure",pointer="/live/research")),
             preload_limit=1,projection_storage="disk")
    task=dict(id="amplitude-models",goal="Select interventions from disagreement of virtual response curves",
              budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=job)])
    (root/"task.json").write_text(json.dumps(task,indent=2)+"\n",encoding="utf8")


def verify(root,evidence):
    report=(root/"report.json").read_bytes()
    study=json.loads(report)
    result=study["outputs"]["amplitude"]
    events=[json.loads(line)["reading"] for line in (root/"events.ndjson").read_bytes().splitlines()]
    arms=[e["alpha"] for e in events if e["event"]=="proposed_physical_amplitude"]
    seen=[e["alpha"] for e in events if e["event"]=="measured_physical_amplitude"]
    assert arms==seen==[r["alpha"] for r in result["rounds"]]
    for r in result["rounds"]:
        assert r["observed"]==result["amplitudes"][str(r["alpha"])]
        assert r["alpha"] not in r["prior_witnessed_amplitudes"]
    probes=result["boundary_probe"]["probes"]
    group=result["groups"].index(result["boundary_probe"]["group"])
    for p in probes:
        assert p["observed"]==result["amplitudes"][str(p["alpha"])][group]
    task=json.loads((root/"task.json").read_bytes())["steps"][0]["request"]["steps"][1]["request"]["study"]
    output=dict(report_sha256=hashlib.sha256(report).hexdigest(),load_counts=study["load_counts"],
                physical_forwards=result["measured_forward_calls"],backward_calls=result["vjp_backwards"],
                endpoint_sha256=result["endpoint_sha256"],calibration_h=result["h"],panels=result["panels"],
                arms=arms,requested_pool=task["levels"],local=result["local"],groups=result["groups"],
                physical=result["amplitudes"],boundary_probe=result["boundary_probe"],
                trials=[{k:r[k] for k in ("alpha","disagreement","max_error")} for r in result["rounds"]])
    evidence.write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("previous","directory","target"):
        parser.add_argument(key,type=Path)
    parser.add_argument("--evidence",type=Path)
    args=parser.parse_args()
    if args.evidence is None:
        prepare(args.previous,args.directory,args.target)
    else:
        verify(args.directory,args.evidence)
