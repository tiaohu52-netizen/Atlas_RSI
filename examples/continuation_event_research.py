"""Independently exhaust DFA outcomes and reproduce two declared lexical events on a physical model."""
import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path
import subprocess

import numpy as np

from examples.measure_edit_locality import checksum,save


def exhaustive():
    from atlas_runtime.continuation_event import evaluate
    n_trees=n_reports=n_endpoints=0
    for family in (0,1):
        # Different histories can visit the same DFA state with different model conditionals.
        def read(path):
            index=sum((j+1)*(z+1) for j,z in enumerate(path))
            if family:
                return ([index%3,2], [3,(index+1)%4])
            return ([2,1+(index%2)],[1+(index%3),3])
        for four in product(range(2),repeat=4):
            delta=[four[:2],four[2:]]
            edges={str(i):{"rules":[{"tokens":[j],"to":str(delta[i][j])} for j in range(2)]} for i in range(2)}
            for start, accepting, stops in product(range(2),range(4),range(4)):
                terminals={i for i in range(2) if stops>>i&1}
                yes={i for i in range(2) if accepting>>i&1}
                dfa={"initial":str(start),"accepting":list(map(str,sorted(yes))),"transitions":edges}
                n_trees+=1
                for budget in range(8):
                    result=evaluate(read,dict(event=dfa,stop_ids=sorted(terminals),alphabet_size=2,horizon=3,node_budget=budget))
                    known={tuple(o["suffix"]) for o in result["trace"]}
                    def extreme(path,state,arm,rule):
                        if len(path)==3 or (path and path[-1] in terminals):
                            return F(state in yes)
                        children=[extreme(path+(i,),delta[state][i],arm,rule) for i in range(2)]
                        if path not in known:
                            # Reach each endpoint by a Dirac conditional on its extremizing child.
                            return rule(children)
                        weights=read(path)[arm]
                        return sum(w*c for w,c in zip(weights,children))/sum(weights)
                    bounds=[[extreme((),start,arm,rule) for rule in (min,max)] for arm in range(2)]
                    pair=[bounds[1][0]-bounds[0][1],bounds[1][1]-bounds[0][0]]
                    for key,oracle in zip(("parent","edited","edited_minus_parent"),[*bounds,pair],strict=True):
                        assert [F(result[key][k]["fraction"]) for k in ("lower","upper")]==oracle
                        n_endpoints+=2
                    n_reports+=1
    return dict(alphabet=2, states=2, all_transition_tables=16, all_start_states=2,
                all_accepting_subsets=4, all_stop_subsets=4, history_law_pairs=2,
                horizon=3, budgets=list(range(8)), event_law_combinations=n_trees,
                interval_reports=n_reports, independently_attained_endpoints=n_endpoints)


def seal(study,directory):
    directory.mkdir(parents=True,exist_ok=True)
    if (directory/"protocol.json").exists():
        raise ValueError("choose a fresh event study directory")
    source=study/"locality"/"source-request.json"
    protocol=json.loads((source.parent/"protocol.json").read_bytes())
    if checksum(source)!=protocol["models"]["source"]["request_sha256"]:
        raise ValueError("physical source request no longer matches its original protocol")
    old=json.loads(source.read_bytes())
    config=json.loads((Path(old["model"])/"config.json").read_bytes())
    width,vocab=config["hidden_size"],config["vocab_size"]
    ids=[]
    for row in old["edit"]["axes"]:
        if row["parameter"]!="lm_head.weight" or row["start"]%width or row["stop"]-row["start"]!=width:
            raise ValueError("this specimen needs whole rows of the submitted output edit")
        ids.append(row["start"]//width)
    if len(ids)!=len(set(ids)) or len(ids)<3:
        raise ValueError("require distinct physical rows")
    yes,no={"default":"accept"},{"default":"reject"}
    full=dict(initial="first",accepting=["accept"],transitions={
        "first":dict(default="reject",rules=[dict(tokens=ids,to="accept")]),"accept":yes,"reject":no})
    pair=dict(initial="first",accepting=["accept"],transitions={
        "first":dict(default="reject",rules=[dict(tokens=ids[:3],to="second")]),
        "second":dict(default="reject",rules=[dict(tokens=ids,to="accept")]),
        "accept":yes,"reject":no})
    jobs={}
    for label,event,budget in (("first",full,1),("partial-pair",pair,2),("resolved-pair",pair,4)):
        req={k:old[k] for k in ("model","edit","tile_elements","fingerprint_chunk_bytes")}
        req.update(op="continuation_locality",horizon=8,stop_ids=[],alphabet_size=vocab,node_budget=budget,event=event,
                   cases=[{k:d[k] for k in ("name","prefix")} for d in old["cases"]])
        task=directory/(label+"-request.json")
        save(task,req)
        jobs[label]=checksum(task)
    save(directory/"protocol.json",dict(first_token_ids=ids[:3],edited_token_ids=ids,horizon=8,
         event_first=full,event_pair=pair, original_request_sha256=checksum(source),requests=jobs,
         selection="first three rows in the previously frozen physical intervention order; second token any edited row",
         material_scope="one previously observed prefix per material; mechanism demonstration"))


def run(study,directory,binary):
    protocol=json.loads((directory/"protocol.json").read_bytes())
    summary=dict(protocol=protocol,protocol_sha256=checksum(directory/"protocol.json"),jobs={})
    for label,binding in protocol["requests"].items():
        path=directory/(label+"-request.json")
        if checksum(path)!=binding:
            raise ValueError("event protocol changed")
        with (directory/(label+".stderr")).open("wb") as logs:
            response=subprocess.check_output([str(binary),"worker","--device","cpu","--request-file",str(path.resolve())],stderr=logs)
        data=json.loads(response.splitlines()[-1])["done"]["output"]["value"]
        save(directory/(label+".json"),data)
        assert data["parent_restored"] and data["emitted_tokens"]==0
        job=dict(parent_sha256=data["parent_sha256"],candidate_sha256=data["candidate_sha256"],
                 forwards=data["forward_calls"], cases={})
        summary["jobs"][label]=job
        for key,row in data["cases"].items():
            r=row["continuation"]
            assert len(row["rows"])==r["queried_prefixes"]
            job["cases"][key]=dict(prefix=row["prefix"],observed_prefixes=[o["suffix"] for o in row["rows"]],
                **{k:r[k] for k in ("parent","edited","edited_minus_parent","determined_mass_by_reason")})
        print(label,job["forwards"],flush=True)
    census=json.loads((study/"census"/"report.json").read_bytes())["census"]
    report=json.loads((study/"census"/"protocol.json").read_bytes())
    parent=summary["jobs"]["first"]
    assert census["parent_sha256"]==parent["parent_sha256"] and census["candidate_sha256"]==parent["candidate_sha256"]
    example=parent["cases"][report["case"]]
    assert census["prefix"]==example["prefix"]
    raw=census["first_token_integrals"]
    if checksum(Path(raw["path"]))!=raw["sha256"]:
        raise ValueError("different first-token census integrals")
    with np.load(raw["path"],allow_pickle=False) as f:
        # The independent float64 torch-softmax arithmetic is reported at its own precision.
        census_means={k:float(f["root_"+k][protocol["edited_token_ids"]].sum()) for k in ("parent","edited")}
    differences={k:float(F(example[k]["lower"]["fraction"]))-p for k,p in census_means.items()}
    summary["independent_census"]=dict(sha256=raw["sha256"],vocabulary=census["vocabulary"],case=report["case"],
                                       probabilities=census_means,absolute_error={k:abs(v) for k,v in differences.items()})
    for key,final in summary["jobs"]["resolved-pair"]["cases"].items():
        first=summary["jobs"]["partial-pair"]["cases"][key]
        for term in ("parent","edited","edited_minus_parent"):
            val=F(final[term]["lower"]["fraction"])
            assert val==F(final[term]["upper"]["fraction"])
            assert F(first[term]["lower"]["fraction"])<=val<=F(first[term]["upper"]["fraction"])
    save(directory/"summary.json",summary)


def decompose(directory, output):
    result=json.loads((directory/"summary.json").read_bytes())
    raw=json.loads((directory/"resolved-pair.json").read_bytes())
    result["pair_decomposition"]={}
    for key,section in raw["cases"].items():
        obs=section["continuation"]
        job=result["jobs"]["resolved-pair"]
        assert raw["parent_sha256"]==job["parent_sha256"] and raw["candidate_sha256"]==job["candidate_sha256"]
        prior=[F(0),F(0)]
        moved=conditional=singular=F(0)
        parts=[]
        for step in obs["trace"][1:]:
            assert len(step["suffix"])==1
            p,q=[F(step[k+"_path_mass"]["fraction"]) for k in ("parent","edited")]
            accepted=[F(step[k]["accepted_mass"]["fraction"]) for k in ("parent","edited")]
            a,b=[x-y for x,y in zip(accepted,prior)]
            prior=accepted
            item=dict(first_token=step["suffix"][0],root_parent=float(p),root_edited=float(q),
                      joint_change=float(b-a))
            if p and q:
                r,s=a/p,b/q
                first=(q-p)*(s+r)/2
                second=(q+p)*(s-r)/2
                assert first+second==b-a
                moved+=first
                conditional+=second
                item.update(parent_conditional=float(r),edited_conditional=float(s),
                            first_mass_term=float(first),conditional_term=float(second))
            else:
                singular+=b-a
                item["one_sided_support_term"]=float(b-a)
            parts.append(item)
        truth=F(job["cases"][key]["edited_minus_parent"]["lower"]["fraction"])
        assert moved+conditional+singular==truth
        result["pair_decomposition"][key]=dict(first_mass_term=float(moved),conditional_term=float(conditional),
            one_sided_support_term=float(singular),sum_equals_exact_joint_change=True,first_tokens=parts)
    save(output,result)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    subs=ap.add_subparsers(dest="action",required=True)
    for mode,params in (("exhaustive",("out",)),("prepare",("study","work")),("run",("study","work","binary")),
                        ("decompose",("work","out"))):
        sub=subs.add_parser(mode)
        for p in params:
            sub.add_argument(p,type=Path)
    opt=ap.parse_args()
    if opt.action=="exhaustive":
        save(opt.out,exhaustive())
    elif opt.action=="prepare":
        seal(opt.study,opt.work)
    elif opt.action=="run":
        run(opt.study,opt.work,opt.binary.resolve())
    else:
        decompose(opt.work,opt.out)

