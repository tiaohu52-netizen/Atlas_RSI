"""Independently exercise physical switches and split their gains by prior prefix exposure."""
import argparse
import json
import math
from pathlib import Path

from atlas_runtime.prefix_predicates import decisions
from examples.transfer_confirmation import freeze, read
from examples.confirm_prefix_policy import read_rows


def evaluate(study,physical=False):
    directory=study/"conditional-confirmation"
    policy=read(directory/"policy-lock.json")["policy"]
    docs=read_rows(directory/"documents.jsonl")
    report=read(directory/"report.json")
    previous=set()
    for name in ("fit","selection"):
        for line in (study/"round2"/"panels"/(name+".jsonl")).read_bytes().splitlines():
            row=json.loads(line)
            # Later rows contain every shorter fit/selection prefix used to learn this policy.
            x=row["prefix"]+[row["target"]]
            previous.update(tuple(x[:i]) for i in range(1,len(x)))
    chosen=set(sorted(docs)[:32])
    totals={}
    document_changes=[]
    boundary_steps=[]
    controls=[]
    for key,ids in docs.items():
        data=report["position_losses"][key]
        flags=list(decisions(policy,ids[:-1]))
        individual=[]
        for j,on in enumerate(flags):
            length=j+1
            if on:
                prefix=tuple(ids[:length])
                group=(length,prefix in previous)
                vals=totals.setdefault(group,[])
                vals.append(data["delta_nll"][j])
            individual.append(data["delta_nll"][j] if on else 0.)
            near=(on or (j and flags[j-1]) or (j+1<len(flags) and flags[j+1]) or length==65)
            if key in chosen and near:
                boundary_steps.append(dict(prefix=ids[:length],target=ids[length]))
                controls.append((on,(data["candidate_nll"] if on else data["parent_nll"])[j]))
        document_changes.append(math.fsum(individual)/len(individual))
    result=dict(documents_improved=sum(v<0 for v in document_changes),
        documents_worse=sum(v>0 for v in document_changes),
        hit_strata=[dict(prefix_length=s,seen_in_fit_or_selection=k,hits=len(v),mean_change_on_hits=math.fsum(v)/len(v))
                    for (s,k),v in sorted(totals.items())])
    path=directory/"physical-task.json"
    if not physical:
        settings=read(study/"round2"/"prefix-policy"/"physical-request.json")
        settings.update(policy=policy,steps=boundary_steps)
        freeze(path,dict(id="conditional-switch-replay",goal="核对独立文档的实际逐边界写入与复原",
               budget=1,steps=[dict(id="study",kind="worker",options={"device":"cpu"},request=settings)]))
        return
    replay=read(directory/"physical-report.json")
    if len(controls)!=len(replay["results"]) or not replay["parent_restored"]:
        raise ValueError("partial or unrestored physical replay")
    errors=[]
    for (expected,loss),row in zip(controls,replay["results"],strict=True):
        if row["enabled"] is not expected:
            raise ValueError("physical execution disagrees with observable-prefix policy")
        errors.append(abs(row["reference_nll"]-loss))
    tolerance=read(directory/"protocol.json")["resource"]["control_max_abs_nll_error"]
    assert max(errors)<=tolerance
    result.update(physical_replay=dict(documents=len(chosen),boundaries=len(controls),hits=sum(v for v,_ in controls),
         transitions=len(replay["transitions"]),max_abs_nll_error=max(errors),control_tolerance=tolerance,
         parent_restored=replay["parent_restored"],candidate_sha256=replay["expected_candidate_sha256"]))
    freeze(directory/"policy-effects.json",result)
    print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",type=Path)
    p.add_argument("--verify",action="store_true")
    args=p.parse_args()
    evaluate(args.study,args.verify)
