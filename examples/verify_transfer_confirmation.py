"""Verify paired losses, stored interventions, split independence and the activation decision from actual receipts."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def paired(root, directory, protocols, arms, panels, task, lock):
    from atlas_runtime.group_shift import group_shift
    frozen=read(protocols)
    report=read(task)
    binding=read(lock)
    if binding["protocol_sha256"]!=sha(protocols):
        raise ValueError("protocol differs from the lock")
    total=0
    for panel in panels:
        ref=frozen["panels"][panel]
        assert sha(directory/ref["path"])==ref["sha256"]
        names=set(ref["documents"])
        for arm in arms:
            row=report["outputs"][arm+"_"+panel]
            g=row["block_changes"]
            expected=binding["arms"][arm]
            assert expected["expected_base_digest"]==row["parent_weight_chain"]
            assert expected["expected_candidate_sha256"]==row["candidate_edits_sha256"]
            assert not row["committed"] and set(g)==names
            for group,value in row["changes"].items():
                mean=math.fsum(values[group] for values in g.values())/len(g)
                assert math.isclose(value,mean,rel_tol=0,abs_tol=1e-10)
            entries=sum(v["rows"] for v in row["panels"].values())
            assert row["measured_forward_calls"]==entries*2
            total+=entries*2
    measures=report["outputs"]["confirmation"]
    sensitivity={}
    for arm in arms:
        scores=measures["versus_parent"][arm]
        for panel in panels:
            changes=report["outputs"][arm+"_"+panel]["block_changes"]
            doc=[sum(values.values())/len(values) for values in changes.values()]
            assert math.isclose(scores["panels"][panel]["mean"],sum(doc)/len(doc),abs_tol=1e-12)
        ls=[scores["panels"][p]["mean"] for p in measures["primary"]]
        assert (all(x<0 for x in ls) and scores["primary_interval"][1]<0)==scores["primary_pass"]
        n=sum(scores["panels"][p]["documents"] for p in measures["primary"])
        groups={g:math.fsum(scores["panels"][p]["group_means"][g]*scores["panels"][p]["documents"]
                    for p in measures["primary"])/n for g in measures["group_weights"]}
        sensitivity[arm]=[group_shift(groups,measures["group_weights"],rho) for rho in (0.,.02,.25,2.)]
    assert total==sum(s["forwards"] for s in report["steps"]) and report["load_counts"]["loads"]==1
    return dict(native_report_sha256=sha(task),candidate_lock_sha256=sha(lock),protocol_sha256=sha(protocols),
                load_counts=report["load_counts"],forwards=total,scores=measures,
                conditional_primary_position_sensitivity=sensitivity)


def verify(root):
    first,controls,follow=root,root/"ablation",root/"round2"
    sources={}
    for directory in (first,controls,follow):
        rel=directory.relative_to(root).as_posix()
        for name,p in read(directory/"protocol.json")["panels"].items():
            ids=set(p["documents"])
            if len(ids)!=len(p["documents"]) or any(ids & s for s in sources.values()):
                raise ValueError("reused document between research phases")
            sources[rel+"/"+name]=ids
    report=dict(documents={k:len(v) for k,v in sources.items()},
      first=paired(root,first,first/"protocol.json",["old","selected"],["audit_a","audit_b","other_file"],
                   first/"audit.json",first/"candidate-lock.json"),
      controls=paired(root,first,controls/"protocol.json",["selected","unconditional","position_only"],["diagnostic"],
                      controls/"report.json",controls/"lock.json"),
      followup=paired(root,follow,follow/"protocol.json",["first","selected"],["audit_a","audit_b","other_file","unseen_positions"],
                      follow/"audit.json",follow/"candidate-lock.json"))
    # New documents can still begin with a prefix shared by many fitting stories.
    # Each stratum's contribution uses the original denominator, so the contributions add to the panel mean.
    for directory,key in ((first,"first"),(follow,"followup")):
        protocol=read(directory/"protocol.json")
        outputs=read(directory/"audit.json")["outputs"]
        development={}
        for name in ("fit","selection"):
            for line in (directory/protocol["panels"][name]["path"]).read_bytes().splitlines():
                row=json.loads(line)
                development.setdefault(tuple(row["prefix"]),set()).add(row["target"])
        by_panel={}
        for panel in report[key]["scores"]["versus_parent"]["selected"]["panels"]:
            blocks=outputs["selected_"+panel]["block_changes"]
            strata={}
            for line in (directory/protocol["panels"][panel]["path"]).read_bytes().splitlines():
                row=json.loads(line)
                prefix=tuple(row["prefix"])
                label=("unseen_prefix" if prefix not in development else "seen_prefix_new_target"
                       if row["target"] not in development[prefix] else "seen_prefix_and_target")
                values=strata.setdefault(label,[])
                values.append((prefix,blocks[row["document"]][row["group"]]))
            total=sum(len(v) for v in strata.values())
            by_panel[panel]={s:dict(rows=len(v),unique_prefixes=len(set(p for p,_ in v)),
                              within_stratum_mean=math.fsum(x for _,x in v)/len(v),
                              contribution_to_panel_mean=math.fsum(x for _,x in v)/total)
                             for s,v in strata.items()}
            exact=math.fsum(x["contribution_to_panel_mean"] for x in by_panel[panel].values())
            assert math.isclose(exact,report[key]["scores"]["versus_parent"]["selected"]["panels"][panel]["mean"],abs_tol=1e-12)
        report[key]["exposure_to_development_prefixes"]=by_panel
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("result",type=Path)
    a=p.parse_args()
    result=verify(a.root)
    a.result.write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
