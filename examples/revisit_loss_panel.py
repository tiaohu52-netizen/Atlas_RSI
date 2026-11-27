"""Find a previously measured loss panel and ask when its material mix reverses a preference."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from .shared_forward_research import invoke, read, save
from atlas_runtime.loss_panel import PANEL_SCHEMA, CONTRAST_SCHEMA


def run(directory, work, collection, source_task, source_step, parent, alternative, reference, tag):
    directory.mkdir(parents=True, exist_ok=False)
    question = {"work":str(work), "collection":collection,"task":source_task,"step":source_step,
                "kind":"task","members":True,"schema":PANEL_SCHEMA}
    methods = {"compare":{"operation":"worker:material_loss_contrast","request":{"parent":parent,"alternative":alternative}},
               "threshold":{"operation":"worker:target_shift_radius","request":{"reference_weights":reference,"threshold":0}}}
    target="atlas.target_shift_radius/1"
    study={"id":tag,"goal":"Find the nearest material mixture at which the alternative ceases to improve mean loss",
           "budget":8,"store":str(directory/"destination-store"),"derive":{"archives":[question],
           "methods":methods,"targets":[CONTRAST_SCHEMA,target],"limits":{"source_calls":0,"retained_bytes":0}}}
    save(directory/"research.json",study)
    invoke(directory,native=True)
    result=read(directory/"result.json")
    proof=result["values"][target]
    contrast=result["values"][CONTRAST_SCHEMA]
    labels=proof["outcome_labels"]
    costs=np.array([contrast["changes"][k] for k in labels])
    p=np.array([reference[k] for k in labels],dtype=float)
    p/=p.sum()
    n=len(labels)
    # Independent LP on q and |q-p|. A linear feasibility witness also covers absent crossings.
    equality=np.r_[np.ones(n),np.zeros(n)][None,:]
    bounds=np.vstack([np.c_[-np.eye(n),-np.eye(n)],np.c_[np.eye(n),-np.eye(n)],np.r_[-costs,np.zeros(n)]])
    optimum=linprog(np.r_[np.zeros(n),np.full(n,.5)],A_ub=bounds,b_ub=np.r_[-p,p,0],
                    A_eq=equality,b_eq=[1],bounds=(0,None),method="highs")
    cross=proof["first_at_or_above"]
    if cross is None:
        if optimum.status!=2:
            raise AssertionError("independent LP did not establish infeasibility")
        threshold=witness=None
    else:
        if not optimum.success:
            raise AssertionError(optimum.message)
        threshold=cross["tv"]["value"]
        if not math.isclose(threshold,optimum.fun,rel_tol=0,abs_tol=1e-10):
            raise AssertionError("archive result and LP disagree")
        from fractions import Fraction
        q=p.copy()
        for move in cross["moves"]:
            mass=float(Fraction(move["mass"]))
            q[move["from"]]-=mass
            q[move["to"]]+=mass
        if min(q)<-1e-10 or q@costs < -1e-10 or abs(abs(q-p).sum()/2-threshold)>1e-10:
            raise AssertionError("invalid crossing witness")
        witness=dict(zip(labels,q.tolist()))
    attempts=read(directory/"attempts.json")
    workers=attempts["steps"].values()
    if any(row["n_forward"]!=0 for row in workers) or "sources" in study["derive"]:
        raise AssertionError("archive calculation unexpectedly requested a model")
    origin,=[r["archive_ref"] for r in result["plan"]["graph"] if "archive_ref" in r]
    summary={"source":origin,"parent":parent,"alternative":alternative,"documents":contrast["document_changes"],
             "material_changes_nats":contrast["changes"],"reference":reference,"nominal_nats":float(p@costs),
             "minimum_tv":threshold,"witness":witness,"independent_lp":optimum.fun if optimum.success else None,
             "ready_steps":len(read(Path(attempts["task"]))["steps"]),"model_forwards":0,
             "scope":"reweighting observed materials; fixed per-document losses and equal weights within each material"}
    save(directory/"verification.json",summary)
    print(json.dumps({k:summary[k] for k in ("minimum_tv","witness","ready_steps","model_forwards")}))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--work",required=True,type=Path)
    for name in ("collection","task","step","parent","alternative","tag"):
        parser.add_argument("--"+name,required=True)
    parser.add_argument("--reference",required=True,type=json.loads)
    args=parser.parse_args()
    run(args.directory.resolve(),args.work.resolve(),args.collection,args.task,args.step,
        args.parent,args.alternative,args.reference,args.tag)
