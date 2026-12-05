"""Describe empirical policy-effect reversals on shared state leaves and test transport predictions."""
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .cooperative_lineage import digest
from .state_control import prescriptions


def validated_data(ref):
    path=Path(ref["path"])
    with path.open("rb") as stream:
        actual=hashlib.file_digest(stream,"sha256").hexdigest()
    if ref["sha256"].removeprefix("sha256:")!=actual:
        raise ValueError("bank or panel byte digest mismatch")
    return path


def leaves(policy,names,x,scope="leaf analysis"):
    """Give different branches different identities even when they prescribe the same dose."""
    if policy.get("support"):
        raise ValueError("leaf analysis requires the support gate to be included in the submitted tree")
    result=prescriptions(policy,names,x)
    if result["undefined"].any():
        # A row without a dose has no leaf identity: the gap is an edge, not a low branch.
        raise ValueError("undetermined direction reading: %d of %d rows have no defined dose and no leaf in "
                         "the %s, because the direction geometry did not resolve (%s)"
                         % (int(np.count_nonzero(result["undefined"])),len(x),scope,
                            result["undetermined"]["reason"]))
    level=result["amplitude"]
    labels=np.empty(len(x),dtype=object)
    def walk(node,ix,path):
        if "action" in node:
            labels[ix]=path; return
        low=x[ix,names.index(node["feature"])].astype(np.float64)<=node["threshold"]
        walk(node["low"],ix[low],path+"L")
        walk(node["high"],ix[~low],path+"R")
    walk(policy["tree"],np.arange(len(x)),"s")
    return labels,level


def profile(req, *, outcomes):
    """In forecast mode the NPZ losses array and the external target file are never opened."""
    ref=req["bank"]
    m=np.load(validated_data(ref),allow_pickle=False)
    with m:
        for field in ("parent_sha256","edit_sha256","panel_sha256"):
            if str(m[field].item())!=ref[field]: raise ValueError("different bank "+field)
        x=m["features"]; names=m["feature_names"].tolist(); ids=m["document_ids"].tolist()
        offsets=m["offsets"]; alphas=m["amplitudes"].tolist()
        losses=m["losses"] if outcomes else None
    if (len(set(ids))!=len(ids) or offsets.shape!=(len(ids)+1,) or offsets[0]!=0 or offsets[-1]!=len(x)
            or (np.diff(offsets)<=0).any() or (outcomes and (losses.shape!=(len(x),len(alphas)) or not np.isfinite(losses).all()))):
        raise ValueError("invalid document offsets or physical responses")
    selected=list(req["documents"])
    if not selected or len(set(selected))!=len(selected) or set(selected)-set(ids):
        raise ValueError("supply distinct documents measured by this bank")
    order={d:i for i,d in enumerate(ids)}
    first,second=req["contrast"]
    if first["amplitudes"]!=alphas or second["amplitudes"]!=alphas:
        raise ValueError("requested policy dose grid differs from measurements")
    la,aa=leaves(first,names,x,"material reversal profile")
    lb,ab=leaves(second,names,x,"material reversal profile")
    arm={a:j for j,a in enumerate(alphas)}
    if outcomes:
        iy=np.arange(len(x))
        y=losses[iy,[arm[a] for a in aa]]-losses[iy,[arm[a] for a in ab]]
    linkage=None
    if outcomes and "target_rows" in req:
        detail=req["target_rows"]
        token_path=validated_data(detail["tokens"])
        if detail["tokens"]["sha256"]!=ref["panel_sha256"] or detail["edit_sha256"]!=ref["edit_sha256"]:
            raise ValueError("target panel or edited row binding mismatch")
        linkage={r["document"]:r["tokens"] for line in token_path.read_bytes().splitlines() if (r:=json.loads(line))}
        edited=np.asarray(detail["ids"],dtype=int)
    roles={}; doc_rows={}
    direct=outcomes and req.get("unit_readout_terms",False)
    cols={}
    if direct:
        cols={k:names.index(k) for k in ("parameter.output_only_kl","trajectory.last_observed_direction_advantage")}
    for d in selected:
        i=order[d]; start,stop=offsets[i:i+2]; n=int(stop-start)
        cat=np.zeros(n,dtype=int)
        if linkage is not None:
            if len(linkage[d])!=n+1: raise ValueError("token lengths do not match response positions")
            cat=np.isin(linkage[d][1:],edited).astype(int)
        by_leaf={}
        route=dict(unit_targets=0,nonunit_disagreements=0,unobservable_final_targets=0,
                   log_partition=0.,negative_centered_target_shift=0.,unexplained_physical_residual=0.,
                   outside_binary_scope=0.)
        for local,idx in enumerate(range(start,stop)):
            leaf=la[idx]+"/"+lb[idx]
            roles[leaf]=[float(aa[idx]),float(ab[idx])]
            row=by_leaf.setdefault(leaf,{"count":[0,0],"sum_effect":[0.,0.]} if outcomes else {"count":[0,0]})
            cat_j=int(cat[local])
            row["count"][cat_j]+=1
            if outcomes:
                row["sum_effect"][cat_j]+=float(y[idx])
            if direct and aa[idx]!=ab[idx]:
                binary=(aa[idx] in (0.,1.) and ab[idx] in (0.,1.))
                if binary and idx+1<stop:
                    sign=aa[idx]-ab[idx]
                    normalization=sign*x[idx,cols["parameter.output_only_kl"]]
                    centered_target= -sign*x[idx+1,cols["trajectory.last_observed_direction_advantage"]]
                    route["unit_targets"]+=1
                    route["log_partition"]+=float(normalization/n)
                    route["negative_centered_target_shift"]+=float(centered_target/n)
                    route["unexplained_physical_residual"]+=float((y[idx]-normalization-centered_target)/n)
                else:
                    field="unobservable_final_targets" if binary else "nonunit_disagreements"
                    route[field]+=1;route["outside_binary_scope"]+=float(y[idx]/n)
        doc_rows[d]=dict(targets=n,leaves=by_leaf)
        if direct:
            if not math.isclose(sum(route[k] for k in ("log_partition","negative_centered_target_shift",
                         "unexplained_physical_residual","outside_binary_scope")),float(y[start:stop].mean()),abs_tol=2e-12):
                raise ArithmeticError("unit-dose readout accounting does not close")
            doc_rows[d]["readout"]=route
    return dict(identity={k:ref[k] for k in ("parent_sha256","edit_sha256","panel_sha256","sha256")},
                policy_ids=[digest(first),digest(second)],leaf_actions=roles,documents=doc_rows,
                measured_outcomes=outcomes,external_target_categories=linkage is not None)


def arrays(prof,ids,keys):
    index={k:i for i,k in enumerate(keys)}
    mass=np.zeros((len(ids),len(keys),2)); effect=np.zeros_like(mass)
    for i,d in enumerate(ids):
        row=prof["documents"][d]
        for k,value in row["leaves"].items():
            j=index[k]
            mass[i,j]=np.asarray(value["count"])/row["targets"]
            effect[i,j]=np.asarray(value["sum_effect"])/row["targets"]
    return mass,effect


def _ratio(n,d):
    return np.divide(n,d,out=np.zeros_like(n),where=d>0)


def _components(p0,u0,p1,u1,min_docs,counts):
    # Leading dimensions may be bootstrap draws. Last two axes are state leaves and target classes.
    m0,m1=p0.sum(-1),p1.sum(-1)
    e0,e1=u0.sum(-1),u1.sum(-1)
    c0,c1=_ratio(e0,m0),_ratio(e1,m1)
    shared=(m0>0)&(m1>0)
    sparse=shared&((counts[0]<min_docs)|(counts[1]<min_docs))
    mixed=(m0+m1)*.5*shared
    composition=(m1-m0)*(c0+c1)*.5*shared
    unique=np.where(shared,0.,e1-e0)
    conditional=mixed*(c1-c0)
    q0,q1=_ratio(p0,m0[...,None]),_ratio(p1,m1[...,None])
    y0,y1=_ratio(u0,p0),_ratio(u1,p1)
    both=(q0>0)&(q1>0)
    class_mix=mixed*np.sum(np.where(both,(q1-q0)*(y1+y0)*.5,0),axis=-1)
    within=mixed*np.sum(np.where(both,(q1+q0)*(y1-y0)*.5,0),axis=-1)
    class_unique=mixed*np.sum(np.where(both,0,q1*y1-q0*y0),axis=-1)
    result=dict(total=e1-e0,state_composition=composition,within_state_response=conditional,exclusive_leaf=unique,
                sparse_shared_response=np.where(sparse,conditional,0.),sparse_shared_composition=np.where(sparse,composition,0.),
                post_target_composition=class_mix,within_target_class_response=within,exclusive_target_class=class_unique)
    return result


def decompose(req):
    a,b=req["profiles"]
    if a["policy_ids"]!=b["policy_ids"] or not all(p["measured_outcomes"] for p in (a,b)):
        raise ValueError("decomposition requires the same contrast and actual outcomes")
    if a["external_target_categories"]!=b["external_target_categories"]:
        raise ValueError("target group definitions differ")
    keys=sorted(set(a["leaf_actions"])|set(b["leaf_actions"]))
    ida,idb=sorted(a["documents"]),sorted(b["documents"])
    P,U=arrays(a,ida,keys);Q,V=arrays(b,idb,keys)
    bs=req["bootstrap"]; paired=req["paired_documents"]; min_docs=req["minimum_documents"]
    if type(min_docs) is not int or min_docs<1 or not 0<bs["level"]<1 or type(bs["draws"]) is not int or bs["draws"]<2:
        raise ValueError("positive minimum document support and valid bootstrap required")
    if (paired and ida!=idb) or (not paired and set(ida)&set(idb)):
        raise ValueError("document pairing must match the actual document identifiers")
    PA=P.sum(-1);QB=Q.sum(-1)
    sa,sb=(PA>0).sum(0),(QB>0).sum(0)
    p,u,q,v=(x.mean(0) for x in (P,U,Q,V))
    observed=_components(p,u,q,v,min_docs,(sa,sb))
    rng=np.random.default_rng(bs["seed"]); draws=defaultdict(list)
    max_error=0.
    def check(rows):
        err=np.max(np.abs(rows["total"]-rows["state_composition"]-rows["within_state_response"]-rows["exclusive_leaf"]))
        nested=np.max(np.abs(rows["within_state_response"]-rows["post_target_composition"]-
                             rows["within_target_class_response"]-rows["exclusive_target_class"]))
        return max(float(err),float(nested))
    max_error=check(observed)
    for start in range(0,bs["draws"],64):
        n=min(64,bs["draws"]-start)
        ia=rng.integers(len(ida),size=(n,len(ida))); ib=ia if paired else rng.integers(len(idb),size=(n,len(idb)))
        x=_components(P[ia].mean(1),U[ia].mean(1),Q[ib].mean(1),V[ib].mean(1),min_docs,
                      ((PA[ia]>0).sum(1),(QB[ib]>0).sum(1)))
        max_error=max(max_error,check(x))
        for k,val in x.items():draws[k].extend(val.sum(-1).tolist())
    if max_error>1e-10:raise ArithmeticError("symmetric decomposition does not close")
    alpha=(1-bs["level"])/2
    rows={}
    pm,qm=p.sum(1),q.sum(1)
    for i,k in enumerate(keys):
        stages=[]
        for prof,docs,m,w,weights,contrib,doc_count in (
                (a,ida,pm,PA,p,u,sa),(b,idb,qm,QB,q,v,sb)):
            w=w[:,i]; n_eff=w.sum()**2/(w@w) if w.any() else 0.
            count=sum(sum(prof["documents"][d]["leaves"].get(k,{"count":[0,0]})["count"]) for d in docs)
            stages.append(dict(mass=float(m[i]),documents=int(doc_count[i]),effective_documents=float(n_eff),
                               positions=int(count),conditional_effect=float(contrib[i].sum()/m[i]) if m[i]>0 else None,
                               target_class_mass=weights[i].tolist(),target_class_contribution=contrib[i].tolist()))
        rows[k]=dict(actions=a["leaf_actions"].get(k,b["leaf_actions"].get(k)),sides=stages,
                     components={name:float(val[i]) for name,val in observed.items()})
    return dict(mean_before=float(u.sum()),mean_after=float(v.sum()),minimum_documents=min_docs,
                paired=paired,documents=[len(ida),len(idb)],exhaustive_common_mass=float(np.minimum(pm,qm).sum()),
                exclusive_mass=[float(pm[qm==0].sum()),float(qm[pm==0].sum())],
                sparse_or_exclusive_mass=[float(pm[(sa<min_docs)|(sb<min_docs)].sum()),
                                          float(qm[(sa<min_docs)|(sb<min_docs)].sum())],
                maximum_algebraic_error=max_error,leaves=rows,
                parts={k:dict(value=float(vv.sum()),interval=np.quantile(draws[k],[alpha,1-alpha]).tolist())
                       for k,vv in observed.items()})


def forecast(req):
    target=profile(req,outcomes=False)
    references=req["references"]
    support=req["minimum_documents"]
    if type(support) is not int or support<1 or not references: raise ValueError("positive support and named references required")
    forecasts={}
    for name,source in references.items():
        if source["policy_ids"]!=target["policy_ids"] or not source["measured_outcomes"]:
            raise ValueError("invalid reference policy contrast")
        if set(source["documents"])&set(target["documents"]):
            raise ValueError("prospective transfer requires independent target documents")
        keys=sorted(source["leaf_actions"])
        ps,us=arrays(source,sorted(source["documents"]),keys)
        n_docs=(ps.sum(-1)>0).sum(0)
        p,u=ps.sum((0,2)),us.sum((0,2))
        pairs=defaultdict(lambda:[0.,0.])
        conditional={}
        for j,k in enumerate(keys):
            pair=tuple(source["leaf_actions"][k]);pairs[pair][0]+=p[j];pairs[pair][1]+=u[j]
            conditional[k]=(float(u[j]/p[j]),int(n_docs[j]))
        global_mean=float(u.sum()/p.sum())
        docs={}
        for d,doc in target["documents"].items():
            means={k:0. for k in ("conditional","min_document_sensitivity")}
            usage={k:0. for k in ("structurally_equal","seen_leaf","sparse_leaf","dose_pair_fallback","global_fallback")}
            for k,c in doc["leaves"].items():
                mass=sum(c["count"])/doc["targets"]
                pair=tuple(target["leaf_actions"][k])
                if pair[0]==pair[1]:
                    usage["structurally_equal"]+=mass;continue
                fallback=pairs.get(pair)
                response=fallback[1]/fallback[0] if fallback else global_mean
                if k in conditional:
                    mean,n=conditional[k]
                    usage["seen_leaf"]+=mass
                    if n<support:usage["sparse_leaf"]+=mass
                    means["conditional"]+=mass*mean
                    means["min_document_sensitivity"]+=mass*(mean if n>=support else response)
                else:
                    usage["dose_pair_fallback" if fallback else "global_fallback"]+=mass
                    for column in means:means[column]+=mass*response
            docs[d]={**means,"unconditional":global_mean,"usage":usage}
        metrics=("unconditional","conditional","min_document_sensitivity")
        forecasts[name]=dict(reference_identity=source["identity"],documents=docs,
                             marginal={k:float(np.mean([v[k] for v in docs.values()])) for k in metrics})
    return dict(target_identity=target["identity"],policy_ids=target["policy_ids"],forecasts=forecasts,
                loss_arrays_loaded=0,external_target_files_loaded=0)


def score_forecast(req):
    forecasted=json.loads(validated_data(req["forecast"]).read_bytes())
    actual=profile(req,outcomes=True)
    if actual["identity"]!=forecasted["target_identity"] or actual["policy_ids"]!=forecasted["policy_ids"]:
        raise ValueError("target bank or frozen policy pair differs from forecast")
    ids=sorted(actual["documents"])
    values=np.array([sum(sum(leaf["sum_effect"]) for leaf in actual["documents"][d]["leaves"].values())
                     /actual["documents"][d]["targets"] for d in ids])
    results={}; bs=req["bootstrap"]
    if len(ids)<2 or type(bs["draws"]) is not int or bs["draws"]<2 or not 0<bs["level"]<1:
        raise ValueError("scoring requires at least two audit documents and a valid bootstrap")
    alpha=(1-bs["level"])/2
    def summary(v):
        rng=np.random.default_rng(bs["seed"])
        res=[]
        for start in range(0,bs["draws"],128):
            idx=rng.integers(len(v),size=(min(128,bs["draws"]-start),len(v)))
            res.extend(v[idx].mean(1).tolist())
        return dict(mean=float(v.mean()),interval=np.quantile(res,[alpha,1-alpha]).tolist())
    for name,f in forecasted["forecasts"].items():
        if sorted(f["documents"])!=ids:raise ValueError("forecast and observed document inventories differ")
        errors={}; table={}
        for k in ("unconditional","conditional","min_document_sensitivity"):
            pred=np.array([f["documents"][d][k] for d in ids])
            errors[k]=abs(pred-values)
            table[k]=dict(predicted=float(pred.mean()),error=summary(pred-values),
                          mean_absolute_error=summary(errors[k]),sign_matches=int(np.count_nonzero(np.sign(pred)==np.sign(values))))
        table["conditional_minus_unconditional_mae"]=summary(errors["conditional"]-errors["unconditional"])
        results[name]=table
    return dict(observed=summary(values),per_document=dict(zip(ids,values.tolist())),references=results,
                scored_forecast_sha256=req["forecast"]["sha256"],target_identity=actual["identity"])
