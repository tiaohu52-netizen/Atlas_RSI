"""Enumerate every pair of two-state/two-symbol transition functions and binary readouts."""
from collections import Counter
from itertools import product
import argparse
import json
from pathlib import Path

from atlas_runtime.kv_reuse_equivalence import certify


def first_bad_depth(a,b):
    """Independent backward elimination over the entire eight-state product, including unreachable triples."""
    triples=set(product(("0","1"), repeat=3))
    safe=triples.copy()
    depth=0
    while True:
        depth+=1
        retained=set()
        for mixed,pa,pb in safe:
            survives=True
            for token in ("x","y"):
                na=a["transition"][pa][token]
                nb=b["transition"][pb][token]
                for model,pure in ((a,na),(b,nb)):
                    trial=model["transition"][mixed][token]
                    if model["readout"][trial]!=model["readout"][pure] or (trial,na,nb) not in safe:
                        survives=False
            if survives:retained.add((mixed,pa,pb))
        if ("0","0","0") not in retained:return depth
        if retained==safe:return None
        safe=retained


def sweep():
    symbols=["x","y"]
    bits=("0","1")
    components=[]
    for t in product(bits,repeat=4):
        step={s:{a:t[2*i+j] for j,a in enumerate(symbols)} for i,s in enumerate(bits)}
        for read in product((0,1),repeat=2):
            components.append(dict(transition=step,readout={s:[0,read[i]] for i,s in enumerate(bits)}))
    decisions=Counter()
    distances=Counter()
    hidden_readouts=Counter()
    longest=None
    total=0
    for a,b in product(components,repeat=2):
        req=dict(variants={"a":a,"b":b},initial_state="0",tokens=symbols)
        answer=certify(req)
        reverse=first_bad_depth(a,b)
        if reverse!=(len(answer["trace"]) if answer["status"]=="counterexample" else None):
            raise ArithmeticError("forward search and backward elimination disagree")
        total+=answer["checked_transitions"]
        decisions[answer["status"]]+=1
        if answer["status"]=="counterexample":
            size=len(answer["trace"])
            distances[size]+=1
            if longest is None or size>len(longest["audit"]["trace"]):
                longest={"request":req,"audit":answer}
        elif answer["first_different_cache"] is not None:
            decisions["equivalent_despite_different_cache"]+=1
            count=sum(model["readout"]["0"]!=model["readout"]["1"] for model in (a,b))
            hidden_readouts[str(count)]+=1
    return dict(scope="All ordered pairs, two states, two tokens, two weight settings, shared initial state 0, readouts [0,b] for b in {0,1}. Any history length.",
                component_count=len(components),variant_pairs=len(components)**2,outcomes=decisions,
                edge_checks=total,independent_backward_crosschecks=len(components)**2,
                equivalent_with_different_cache_by_number_of_injective_readouts=hidden_readouts,
                shortest_counterexample_lengths=distances,longest_witness=longest)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output",type=Path)
    args=cli.parse_args()
    args.output.write_text(json.dumps(sweep(),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
