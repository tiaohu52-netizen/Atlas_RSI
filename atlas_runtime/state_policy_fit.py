"""Learn dose and withdrawal rules from physical response curves, then challenge candidate trees on other documents."""
import hashlib
import math

import numpy as np

from .cooperative_lineage import digest
from .specimens.envelope import declaration,slope
from .specimens.recursive import recursive_study
from .state_control import actions
from .state_observations import DIRECTION_FEATURE,undetermined_direction
from .state_policy_evaluation import read_bank,score
from .state_study_contracts import bank_reference


def train_tree(bank,features,depth,min_rows,min_docs,penalty,objective):
    """Split on observed parent measurements; fit one physical action at each node."""
    columns=[bank.names.index(s) for s in features]
    # The named undetermined direction state is not a reading: it cannot be ordered against a
    # measured angle, so it leaves the split sample of the direction column instead of becoming
    # a threshold of its own.
    undetermined=undetermined_direction(bank.x,bank.names)["mask"]
    weighted=bank.weights[:,None]*bank.changes
    def fit(ix,remaining):
        y=weighted[ix]
        arm_cost=y.sum(axis=0)+penalty*np.sqrt(np.square(y).sum(axis=0))
        here=float(bank.alphas[int(np.argmin(arm_cost))])
        leaf={"action":here}
        if remaining==0 or len(ix)<2*min_rows:return leaf
        best=None
        for c in columns:
            # The direction column drops the rows that carry the named state from its split
            # sample; every other column keeps the sample it had.
            sample=ix[~undetermined[ix]] if bank.names[c]==DIRECTION_FEATURE else ix
            if len(sample)<2*min_rows:continue
            order=np.argsort(bank.x[sample,c],kind="stable")
            ii=sample[order];xs=bank.x[ii,c]
            distinct=np.flatnonzero(xs[:-1]!=xs[1:])+1
            cut=distinct[(distinct>=min_rows)&(distinct<=len(sample)-min_rows)]
            if not len(cut):continue
            ordered=weighted[ii];s=np.cumsum(ordered,axis=0)
            l=s[cut-1];r=s[-1]-l
            sq=np.cumsum(ordered**2,axis=0);l2=sq[cut-1];r2=np.maximum(sq[-1]-l2,0)
            if objective=="risk":
                criterion=np.min(l+penalty*np.sqrt(l2),axis=1)+np.min(r+penalty*np.sqrt(r2),axis=1)
            else:
                mass=np.cumsum(bank.weights[ii]);lm=mass[cut-1];rm=mass[-1]-lm
                criterion=-np.sum(l*l/lm[:,None]+r*r/rm[:,None],axis=1)
            # Some inputs repeat across positions; enforce document support on both leaves.
            for candidate in np.argsort(criterion,kind="stable"):
                sidx=int(cut[candidate]);value=float(criterion[candidate])
                if best is not None and value>=best[0]:break
                if len(np.unique(bank.document[ii[:sidx]]))<min_docs or len(np.unique(bank.document[ii[sidx:]]))<min_docs:continue
                threshold=(float(xs[sidx-1])+float(xs[sidx]))*.5
                best=(value,c,threshold,ii[:sidx],ii[sidx:]);break
        if best is None:return leaf
        _,c,threshold,left,right=best
        return dict(action=here,feature=bank.names[c],threshold=threshold,low=fit(left,remaining-1),high=fit(right,remaining-1))
    return fit(np.arange(len(bank.x)),depth)


def prune(node,depth):
    if "feature" not in node or depth==0:return {"action":node["action"]}
    low,high=prune(node["low"],depth-1),prune(node["high"],depth-1)
    if low==high:return low
    return dict(feature=node["feature"],threshold=node["threshold"],low=low,high=high)


def complexity(node):
    if "action" in node:return 0
    return 1+complexity(node["low"])+complexity(node["high"])


def learn(req):
    fit_ref=bank_reference(req["fit"]);selection_ref=bank_reference(req["selection"])
    fit=read_bank(fit_ref);test=read_bank(selection_ref)
    if set(fit.ids)&set(test.ids) or fit.names!=test.names or fit.alphas!=test.alphas:
        raise ValueError("state policy selection requires disjoint documents and the same measured features/amplitudes")
    risk=float(req["se_multiple"]);folds=req["folds"];limit=req["challenge_documents"]
    idx=sorted(range(len(fit.ids)),key=lambda i:hashlib.sha256((str(req["seed"])+"/"+fit.ids[i]).encode()).digest())
    if not 2<=limit<=len(fit.ids)-2 or not 2<=folds<=min(limit,len(fit.ids)-limit,len(test.ids)):
        raise ValueError("split independent induction, challenge and selection documents")
    induction,challenge=fit.subset(idx[limit:]),fit.subset(idx[:limit])
    if not math.isfinite(risk) or risk<0:raise ValueError("nonnegative finite risk multiplier required")
    candidates={}
    def add(tree,family,**cfg):
        p=dict(tree=tree,amplitudes=fit.alphas)
        key=digest(p)
        if key not in candidates:
            lv=actions(p,induction.names,induction.x)
            candidates[key]=dict(policy=p,families=[],induction=score(induction,lv,risk,folds),
                                 nodes=complexity(tree),configuration=cfg)
        if family not in candidates[key]["families"]:candidates[key]["families"].append(family)
    for a in fit.alphas:add({"action":a},"constant")
    depths=req["depths"]
    if not depths or any(type(d) is not int or not 1<=d<=12 for d in depths):
        raise ValueError("choose positive finite tree depths up to the recursion budget")
    for family,groups in req["families"].items():
        cols=[n for n in fit.names if n.split(".")[0] in groups]
        if not cols:raise ValueError("empty observable family")
        for obj in req["objectives"]:
            if obj not in ("risk","regression"):raise ValueError("unknown response objective")
            for minimum in req["minimum_rows"]:
                if type(minimum) is not int or minimum<2:raise ValueError("positive leaf support needed")
                tree=train_tree(induction,cols,max(depths),minimum,req["minimum_documents"],risk,obj)
                for depth in depths:add(prune(tree,depth),family,depth=depth,minimum=minimum,objective=obj)
    # Specimen coordinates summarize disagreements on actual induction inputs. The digest prevents
    # two structurally different policies being conflated when these sparse probes happen to agree.
    keys=sorted(candidates);amplitudes=np.asarray(fit.alphas)
    rng=np.random.default_rng(req["seed"])
    anchor_idx=rng.choice(len(induction.x),size=min(req["anchor_states"],len(induction.x)),replace=False)
    points={}
    for i,k in enumerate(keys):
        r=candidates[k];lv=actions(r["policy"],fit.names,induction.x[anchor_idx])
        points[tuple(lv)+(r["induction"]["mean"],r["induction"]["upper"],float(i)/len(keys))]=k
    fields=[f"action_at_anchor_{j}" for j in range(len(anchor_idx))]+["induction_mean","induction_upper","candidate_identity"]
    y={p:(candidates[k]["induction"]["mean"],candidates[k]["induction"]["upper"]) for p,k in points.items()}
    L=max((slope(p,y[p],q,y[q]) for i,p in enumerate(y) for q in list(y)[:i]),default=0.)
    readout={"fields":["paired_mean","paired_upper"]}
    prior=declaration(y,L,fields,[(min(col),max(col)) for col in zip(*points)],readout)
    tested={}
    def observe(p):
        k=points[tuple(p)];v=candidates[k]
        if k not in tested:tested[k]=score(challenge,actions(v["policy"],fit.names,challenge.x),risk,folds)
        return tested[k]["mean"],tested[k]["upper"]
    lookup={k:p for p,k in points.items()}
    families=["constant",*req["families"]]
    for f in families:
        group=[k for k in keys if f in candidates[k]["families"]]
        for k in sorted(group,key=lambda k:(candidates[k]["induction"]["upper"],candidates[k]["nodes"]))[:req["per_family"]]:
            observe(lookup[k])
    for k in keys:
        if candidates[k]["nodes"]==0:observe(lookup[k])
    rec=recursive_study(observe,list(points),axes=fields,readout=readout,prior=prior,**req["recursion"])
    if rec["status"]!="ready":raise RuntimeError("recursive state-policy study failed: "+rec["status"])
    nominated=set()
    for fam in families:
        group=[k for k in tested if fam in candidates[k]["families"]]
        nominated.update(sorted(group,key=lambda k:(tested[k]["upper"],candidates[k]["nodes"]))[:req["per_family"]])
    nominated.update(sorted(tested,key=lambda k:tested[k]["upper"])[:req["shortlist"]])
    nominated.update(k for k in keys if candidates[k]["nodes"]==0)
    sel={k:score(test,actions(candidates[k]["policy"],test.names,test.x),risk,folds) for k in nominated}
    def choose(group):
        valid=[k for k in group if sel[k]["upper"]<0 and max(sel[k]["fold_means"])<0 and
               tested[k]["upper"]<0 and max(tested[k]["fold_means"])<0]
        if not valid:return next(k for k in keys if candidates[k]["policy"]["tree"]=={"action":0.})
        return min(valid,key=lambda k:(sel[k]["upper"],candidates[k]["nodes"],k))
    selected=choose(nominated)
    ablated={fam:choose([k for k in nominated if fam in candidates[k]["families"]]) for fam in families}
    shortlist=[dict(id=k,families=candidates[k]["families"],nodes=candidates[k]["nodes"],induction=candidates[k]["induction"],
                    challenge=tested[k],selection=sel[k]) for k in sorted(nominated,key=lambda k:sel[k]["upper"])]
    return dict(policy=candidates[selected]["policy"],ablations={f:candidates[k]["policy"] for f,k in ablated.items()},
                selected=selected,selected_metrics=sel[selected],ablation_ids=ablated,shortlist=shortlist,
                candidates=len(keys),challenge_observed=len(tested),fit_bank_sha256=fit_ref["sha256"],
                selection_bank_sha256=selection_ref["sha256"],
                recursion={k:rec[k] for k in ("status","parent_calls","virtual_calls","requested_depth","root_repeat_error","rounds")})
