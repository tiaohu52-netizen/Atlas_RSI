"""Pick same-length disagreements and consecutive switching examples without consulting any target loss."""
import argparse
import json
from pathlib import Path

import numpy as np
from atlas_runtime.state_control import actions
from atlas_runtime.state_policy_evaluation import read_bank
from examples.transfer_confirmation import read


def trace(policy,names,x):
    def value(k):
        return float(x[names.index(k)])
    for k,(lo,hi) in policy.get("support",{}).items():
        if not lo<=value(k)<=hi:
            return [dict(feature=k,value=value(k),outside=[lo,hi])]
    node=policy["tree"]
    path=[]
    while "feature" in node:
        k=node["feature"]
        left=value(k)<=node["threshold"]
        path.append(dict(feature=k,value=value(k),threshold=node["threshold"],lower=left))
        node=node["low" if left else "high"]
    path.append(dict(action=node["action"]))
    return path


def witness(root,key,policy):
    r=read(root/"audit"/key/"bank.json")
    bank=read_bank(r["bank"])
    a=actions(policy,bank.names,bank.x)
    panels=read(root/"protocol.json")["panels"]
    groups={i:g for g,reg in panels.items() for i in reg["ids"]}
    order=sorted(range(len(bank.ids)),key=lambda j:bank.ids[j])
    def at(doc,t):
        i=bank.offsets[doc]+t-1
        return dict(document=bank.ids[doc],material=groups[bank.ids[doc]],prefix_length=t,
            dose=a[i],tree_path=trace(policy,bank.names,bank.x[i]),
            reference_delta_after_decision=float(bank.changes[i,bank.alphas.index(a[i])]))
    same={}
    for t in (4,5,14,24):
        first={}
        for i in order:
            if bank.lengths[i]<t:
                continue
            action=a[bank.offsets[i]+t-1]
            if action not in first:first[action]=at(i,t)
        same[str(t)]=list(first.values())
    transitions={}
    for i in order:
        levels=a[bank.offsets[i]:bank.offsets[i+1]]
        for pos,(before,after) in enumerate(zip(levels,levels[1:]),1):
            if before==after:
                continue
            kind="enter" if before==0 else "withdraw" if after==0 else "resize"
            if kind not in transitions:
                transitions[kind]={"previous":at(i,pos),"current":at(i,pos+1)}
    return dict(same_position=same,first_transition_in_document_order=transitions,
                selection="first document in hash order showing each observable action; external targets are read only after selection")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path);p.add_argument("out",type=Path)
    a=p.parse_args();policy=read(a.root/"policy/frozen.json")["policy"]
    a.out.write_text(json.dumps({k:witness(a.root,k,policy) for k in ("source","pythia","smol")},indent=2,ensure_ascii=False)+"\n",encoding="utf8")
