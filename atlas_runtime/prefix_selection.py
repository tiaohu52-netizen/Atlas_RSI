"""Induce causal prefix predicates from observed interventions and test their disagreements on other documents."""
from collections import defaultdict
import hashlib
import itertools
import math

import numpy as np

from .cooperative_lineage import digest
from .prefix_predicates import matches
from .specimens.envelope import declaration,slope
from .specimens.recursive import recursive_study


def atom_from(key):
    if key[0]=="length":return {"kind":"length","value":key[1]}
    return {"kind":key[0],"tokens":list(key[1:])}


def policy_from(rule):
    return {"rules":[[atom_from(a) for a in c] for c in rule]}


def canon(terms):
    return tuple(sorted(set(terms)))


class Panel:
    def __init__(self,documents,depth):
        self.ids=sorted(documents);self.index=defaultdict(list)
        self.delta=[];self.doc=[];self.pos=[];self.full_lengths=[]
        for j,k in enumerate(self.ids):
            r=documents[k];seq=tuple(r["tokens"]);values=r["delta"]
            if len(seq)!=len(values)+1 or not values or not all(map(math.isfinite,values)):
                raise ValueError("each complete trace needs a finite effect for every scored next token")
            self.full_lengths.append(len(values))
            for length,d in enumerate(values,1):
                i=len(self.delta); self.delta.append(d);self.doc.append(j);self.pos.append(length)
                self.index[("length",length)].append(i)
                self.index[("exact",*seq[:length])].append(i)
                for n in range(1,min(depth,length)+1):
                    self.index[("prefix",*seq[:n])].append(i)
                    self.index[("suffix",*seq[length-n:length])].append(i)
        self.delta=np.asarray(self.delta);self.doc=np.asarray(self.doc,dtype=int);self.pos=np.asarray(self.pos)
        self.full_lengths=np.asarray(self.full_lengths)
        self.weighted=self.delta/self.full_lengths[self.doc]
        self._cached={}

    def mask(self,clause):
        if clause not in self._cached:
            m=np.ones(len(self.doc),dtype=bool)
            for atom in clause:
                v=np.zeros(len(m),dtype=bool)
                v[self.index.get(atom,[])]=True
                m &= v
            self._cached[clause]=m
        return self._cached[clause]

    def union(self,rule):
        mask=np.zeros(len(self.doc),dtype=bool)
        for clause in rule:mask |= self.mask(clause)
        return mask

    def score(self,mask,multiple,folds):
        n=len(self.ids)
        if n<max(folds,2):raise ValueError("insufficient independent documents for the requested risk estimate")
        per=np.bincount(self.doc[mask],weights=self.weighted[mask],minlength=n)
        mean=float(per.mean());se=float(per.std(ddof=1)/math.sqrt(n));hits=int(mask.sum())
        return dict(mean=mean,se=se,upper=mean+multiple*se,fold_means=[float(per[k::folds].mean()) for k in range(folds)],
                    hits=hits,boundaries=len(mask),documents=n,touched_documents=int(np.count_nonzero(
                        np.bincount(self.doc[mask],minlength=n))),coverage=hits/len(mask),
                    hit_mean=float(self.delta[mask].mean()) if hits else None,
                    miss_if_enabled=float(self.delta[~mask].mean()) if hits<len(mask) else None)


def propose(panel,req):
    minimum=req["minimum_documents"];families=defaultdict(list)
    if type(minimum) is not int or minimum<2:raise ValueError("minimum support is a positive document count >=2")
    conf,folds=req["se_multiple"],req["folds"]
    records={}
    for key,ix in panel.index.items():
        if len(ix)<minimum or len(np.unique(panel.doc[ix]))<minimum:continue
        block=(key,)
        r=panel.score(panel.mask(block),conf,folds)
        records[block]=r;families[key[0]].append(block)
    top={k:sorted(v,key=lambda b:(records[b]["upper"],b))[:req["atoms_per_family"]] for k,v in families.items()}
    singles=list(itertools.chain.from_iterable(top.values()))
    additions=[]
    if req["intersections"]:
        for a,b in itertools.combinations(singles,2):
            if a[0][0]==b[0][0] or a[0][0]=="exact" or b[0][0]=="exact":continue
            clause=canon((a[0],b[0]));m=panel.mask(clause)
            if len(np.unique(panel.doc[m]))<minimum or np.array_equal(m,panel.mask(a)) or np.array_equal(m,panel.mask(b)):continue
            records[clause]=panel.score(m,conf,folds);additions.append(clause)
    ranked=sorted(additions,key=lambda c:(records[c]["upper"],c))[:req["atoms_per_family"]]
    families_to_test={**top,"mixed":singles,"interactions":singles+ranked}
    candidates={}
    for name,clauses in families_to_test.items():
        rule=();mask=panel.union(rule);prev=0.
        for _ in range(req["max_clauses"]):
            options=[]
            for clause in clauses:
                if clause in rule:continue
                m=mask | panel.mask(clause)
                if np.array_equal(mask,m):continue
                r=panel.score(m,conf,folds);options.append((r["upper"],clause,r,m))
            if not options:break
            best,clause,r,mask=min(options,key=lambda x:(x[0],x[1]))
            if best>=prev:break
            rule=canon((*rule,clause));prev=best
            candidates.setdefault(rule,dict(family=name,fit=r))
        if len(rule)>1:
            for omit in rule:
                reduced=tuple(c for c in rule if c!=omit)
                candidates.setdefault(reduced,dict(family=name,fit=panel.score(panel.union(reduced),conf,folds)))
    # Baselines remain addressable regardless of evidence of improvement in induction.
    for name,rule in (("always",((),)),("parent",())):
        candidates[rule]=dict(family=name,fit=panel.score(panel.union(rule),conf,folds))
    return candidates,dict(observed_atoms=sum(len(v) for v in families.values()),
                           screened_atoms={k:len(v) for k,v in top.items()},tested_intersections=len(additions))


def learn(req):
    evidence=req["effects"];raw=evidence["panels"]
    fit=raw["fit"]["documents"];selection=raw["selection"]["documents"]
    if set(fit)&set(selection):raise ValueError("selection documents overlap development")
    if not (type(req["pattern_tokens"]) is int and req["pattern_tokens"]>=1 and
            type(req["max_clauses"]) is int and req["max_clauses"]>=1 and
            type(req["atoms_per_family"]) is int and req["atoms_per_family"]>=1):
        raise ValueError("positive pattern, clause and screening budgets are required")
    docs=sorted(fit,key=lambda d:hashlib.sha256((str(req["split_seed"])+"/"+d).encode()).digest())
    n=req["challenge_documents"]
    if not 1<=n<len(docs):raise ValueError("split fit into nonempty induction and challenge sets")
    panels=[Panel({d:fit[d] for d in keys},req["pattern_tokens"]) for keys in (docs[n:],docs[:n])]
    induction,challenge=panels
    candidates,search=propose(induction,req)
    clauses=sorted({c for rule in candidates for c in rule})
    features=[f"clause_{i}" for i in range(len(clauses))]+["induction_coverage"]
    point_to_rule={tuple(float(c in rule) for c in clauses)+(data["fit"]["coverage"],):rule
                   for rule,data in candidates.items()}
    if len(point_to_rule)!=len(candidates):raise ValueError("the hypothesis coordinates are ambiguous")
    y={p:(candidates[rule]["fit"]["mean"],candidates[rule]["fit"]["upper"]) for p,rule in point_to_rule.items()}
    L=max((slope(p,y[p],q,y[q]) for i,p in enumerate(y) for q in list(y)[:i]),default=0.)
    readout={"fields":["document_mean","document_upper"]}
    prior=declaration(y,L,features,[(min(c),max(c)) for c in zip(*point_to_rule)],readout)
    tested={}
    def observe(point):
        rule=point_to_rule[tuple(point)]
        r=challenge.score(challenge.union(rule),req["se_multiple"],req["folds"]);tested[rule]=r
        return (r["mean"],r["upper"])
    # The two baselines and each induction family's strongest proposal are separately challenged.
    best={}
    for p,rule in point_to_rule.items():
        name=candidates[rule]["family"]
        if name not in best or candidates[rule]["fit"]["upper"]<candidates[point_to_rule[best[name]]]["fit"]["upper"]:
            best[name]=p
    for p in best.values():observe(p)
    rec=recursive_study(observe,list(point_to_rule),prior=prior,readout=readout,axes=features,**req["recursion"])
    if rec["status"]!="ready":raise RuntimeError("prefix challenge failed: "+rec["status"])
    ordered=sorted(tested,key=lambda r:(tested[r]["upper"],sum(map(len,r)),r))
    nominated=[]
    for name in set(c["family"] for c in candidates.values()):
        eligible=[r for r in ordered if candidates[r]["family"]==name]
        if eligible:nominated.append(eligible[0])
    nominated=sorted(nominated,key=lambda r:(tested[r]["upper"],r))
    for rule in ordered:
        if len(nominated)>=req["shortlist"]:break
        if rule not in nominated:nominated.append(rule)
    panel=Panel(selection,req["pattern_tokens"]);scores=[]
    for rule in nominated:
        value=panel.score(panel.union(rule),req["se_multiple"],req["folds"])
        scores.append(dict(family=candidates[rule]["family"],policy=policy_from(rule),
                           fit=candidates[rule]["fit"],challenge=tested[rule],selection=value))
    acceptable=[s for s in scores if s["selection"]["upper"]<0 and max(s["selection"]["fold_means"])<0]
    choice=min(acceptable,key=lambda s:(s["selection"]["upper"],sum(map(len,s["policy"]["rules"])))) if acceptable else next(
        s for s in scores if s["family"]=="parent")
    # Cover hits and misses with real prefixes. No labels are passed into the classifier.
    policy=choice["policy"];examples={}
    for doc,data in selection.items():
        for j,delta in enumerate(data["delta"]):
            prefix=data["tokens"][:j+1];hit=matches(policy,prefix)
            if hit not in examples:
                examples[hit]=dict(prefix=prefix,target=data["tokens"][j+1],expected_parent_nll=data["parent_nll"][j],
                                   expected_delta=delta,decision=hit,document=doc)
        if len(examples)==2:break
    cases=[examples[x] for x in (False,True,False,True) if x in examples]
    return dict(policy=policy,policy_sha256=digest(policy),expected_base_digest=evidence["expected_base_digest"],
                expected_candidate_sha256=evidence["expected_candidate_sha256"],selected=choice,selection_trials=scores,
                fit_receipt=raw["fit"]["source"],selection_receipt=raw["selection"]["source"],search=search,
                fit_documents=len(fit),induction_documents=len(induction.ids),challenge_documents=n,selection_documents=len(selection),
                hypotheses=len(candidates),challenged_hypotheses=len(tested),scope="teacher-forced prefix-local complete weight rewrite",
                recursion={k:rec[k] for k in ("parent_calls","virtual_calls","root_repeat_error","prior_status","requested_depth")},
                challenge_rounds=[dict(phase=s["phase"],prior_error=s.get("prior_error"),observed=s["observed"],
                                       policy=policy_from(point_to_rule[tuple(s["point"])])) for s in rec["rounds"]],
                physical_validation_cases=cases)
