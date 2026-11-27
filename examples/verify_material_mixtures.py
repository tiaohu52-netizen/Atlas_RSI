"""Exhaustively compare Atlas mixture bounds against finite populations on a declared rational grid."""
import argparse
from itertools import product
import math
from pathlib import Path

from atlas_runtime.material_robust_audit import mixture_path
from examples.transfer_confirmation import freeze


def compositions(count, parts):
    if parts == 1:
        yield (count,)
        return
    for k in range(count + 1):
        for tail in compositions(count-k,parts-1):
            yield (k,*tail)


def verify(groups, population, effects):
    import numpy as np
    allocations = np.asarray(list(compositions(population,groups)),dtype=int)
    names = [str(j) for j in range(groups)]
    max_error=0.; decisions=0; envelopes=0
    for contrast in product(effects,repeat=groups):
        means=dict(zip(names,contrast))
        # Every oracle objective and distance is an integer numerator for this finite population.
        objective=allocations@np.asarray(contrast,dtype=int)
        for reference in allocations:
            weights=dict(zip(names,(reference/population).tolist()))
            out=mixture_path(means,weights)
            line=out["breakpoints"]; envelopes+=1
            predicted=np.interp(np.arange(population+1)/population,
                                 [s["radius"] for s in line],[s["worst"] for s in line])
            tv2=np.abs(allocations-reference).sum(axis=1)
            for budget in range(population+1):
                best=int(max(objective[tv2<=2*budget]))
                err=abs(predicted[budget]-best/population)
                max_error=max(max_error,err)
                if not math.isclose(predicted[budget],best/population,rel_tol=1e-14,abs_tol=2e-14):
                    raise ArithmeticError((contrast,reference.tolist(),budget,predicted[budget],best))
                decisions+=1
    return dict(groups=groups,physical_document_count=population,group_effect_numerators=effects,
                allocations=len(allocations),envelopes=envelopes,radius_optima_checked=decisions,
                maximum_float_error_against_integer_oracle=float(max_error),
                oracle="enumerate all nonnegative integer group counts summing to n and maximize the exact integer objective under the exact integer TV radius")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--groups",type=int,default=4)
    p.add_argument("--population",type=int,default=6)
    p.add_argument("--effects",type=int,nargs="+",default=[-1,0,1])
    args=p.parse_args()
    result=verify(args.groups,args.population,args.effects)
    freeze(args.output,result)
    print(result)
