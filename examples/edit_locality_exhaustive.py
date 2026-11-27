"""Exhaust finite three-outcome target shifts and binary two-step conditional models."""
import argparse
from fractions import Fraction as F
from itertools import product
import json
from pathlib import Path

from atlas_runtime.continuation_locality import bound
from atlas_runtime.target_shift_radius import cost_curve


def target_grid():
    grid = [(a,b,4-a-b) for a in range(5) for b in range(5-a)]
    variations = [(q,[sum(abs(i-j) for i,j in zip(q,t))//2 for t in grid]) for q in grid]
    n = 0
    for costs in product((-1,0,1),repeat=3):
        means = [sum(F(i*j,4) for i,j in zip(t,costs)) for t in grid]
        for q, distances in variations:
            result = cost_curve(costs,dict(enumerate(q)),[F(r,4) for r in range(5)])
            for r, ball in enumerate(result["balls"]):
                assert F(ball["mean"]["fraction"]) == max(m for d,m in zip(distances,means) if d<=r)
                witness = [F(v,4) for v in q]
                for move in ball["moves"]:
                    mass = F(move["mass"])
                    witness[move["from"]] -= mass
                    witness[move["to"]] += mass
                assert min(witness)>=0 and sum(witness)==1
                assert sum(w*c for w,c in zip(witness,costs))==F(ball["mean"]["fraction"])
                assert sum(abs(x-F(y,4)) for x,y in zip(witness,q))/2 <= F(r,4)
                n+=1
    return {"outcomes":3,"reference_grid_denominator":4,"cost_values":[-1,0,1],"extrema_checked":n}


def _binary_paths(parameters):
    first, after_zero, after_one = (F(k,2) for k in parameters)
    return [first*after_zero,first*(1-after_zero),(1-first)*after_one,(1-first)*(1-after_one)]


def sequence_grid():
    laws = list(product(range(3), repeat=3))
    checks = 0
    hidden = None
    for p,q in product(laws,repeat=2):
        truth = sum(abs(x-y) for x,y in zip(_binary_paths(p),_binary_paths(q)))/2
        def heads(suffix):
            i = 0 if not suffix else 1+suffix[0]
            return [p[i],2-p[i]],[q[i],2-q[i]]
        result = bound(heads,horizon=2,node_budget=3,probability_bits=4)
        assert all(F(r["lower"]["fraction"])<=truth<=F(r["upper"]["fraction"]) for r in result["trace"])
        assert F(result["lower"]["fraction"])==F(result["upper"]["fraction"])==truth
        if p[0]==q[0]==1 and truth==1 and hidden is None:
            hidden={"p":p,"q":q,"two_step_tv":str(truth),"trace":result["trace"]}
        checks+=len(result["trace"])
    return {"alphabet":2,"horizon":2,"conditional_probabilities":["0","1/2","1"],
            "pairs":len(laws)**2,"intervals_checked":checks,"equal_first_distribution_witness":hidden}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    report={"target_laws":target_grid(),"continuations":sequence_grid()}
    args.out.write_text(json.dumps(report,indent=2)+"\n",encoding="utf8")
    print(report["target_laws"],report["continuations"]["pairs"])
