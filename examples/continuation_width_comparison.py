import hashlib
import json
import random
import sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from atlas_runtime.continuation_event import evaluate


def cycle_event(states):
    if states==2:
        edges={"0":{"rules":[{"tokens":[0],"to":"1"},{"tokens":[1,2],"to":"0"}]},
               "1":{"rules":[{"tokens":[0,1,2],"to":"1"}]}}
        return dict(initial="0",accepting=["1"],transitions=edges)
    edges={"0":{"rules":[{"tokens":[0],"to":"1"},{"tokens":[1],"to":"A"},
                         {"tokens":[2],"to":"R" if states==4 else "0"}]},
           "1":{"rules":[{"tokens":[0],"to":"0"},{"tokens":[1,2],"to":"1"}]},
           "A":{"rules":[{"tokens":[0,1,2],"to":"A"}]}}
    if states==4:
        edges["R"]={"rules":[{"tokens":[0,1,2],"to":"R"}]}
    return dict(initial="0",accepting=["A"],transitions=edges)


def reader(alphabet):
    def read(path):
        rows=[]
        for arm in range(2):
            seed=int.from_bytes(hashlib.sha256(repr((arm,path)).encode()).digest()[:8],"big")
            rng=random.Random(seed)
            rows.append([rng.randint(1,9) for _ in range(alphabet)])
        return rows
    return read


def width(result):
    interval=result["edited_minus_parent"]
    return Fraction(interval["upper"]["fraction"])-Fraction(interval["lower"]["fraction"])


def main():
    alphabet=3
    budgets=[2,4,8,16,32,64]
    cases=[]
    for states in (2,3,4):
        event=cycle_event(states)
        read=reader(alphabet)
        for stops in ([],[2]):
            for horizon in (16,32):
                for budget in budgets:
                    req=dict(event=event,horizon=horizon,node_budget=budget,
                             alphabet_size=alphabet,stop_ids=stops)
                    old=width(evaluate(read,req,_legacy_priority=True))
                    new=width(evaluate(read,req))
                    cases.append(dict(states=states,stop_ids=stops,horizon=horizon,budget=budget,
                                      old_width=f"{old.numerator}/{old.denominator}",
                                      new_width=f"{new.numerator}/{new.denominator}"))
    narrower=sum(Fraction(c["new_width"])<Fraction(c["old_width"]) for c in cases)
    wider=sum(Fraction(c["new_width"])>Fraction(c["old_width"]) for c in cases)
    summary=dict(cases=len(cases),narrower=narrower,tied=len(cases)-narrower-wider,wider=wider)
    out=Path(__file__).resolve().parents[1]/"work"/"continuation-width-20261127"/"width-comparison.json"
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(dict(summary=summary,cases=cases),ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    print(json.dumps(summary))
    print(out)


if __name__=="__main__":
    main()