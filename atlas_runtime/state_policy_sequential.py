"""Sequential evidence for source-state policy amplitudes using only already observed tokens."""
import math

import numpy as np

from .prequential import update
from .state_control import actions


class EvidenceDose:
    """Call decide before observing one outcome, then record its parent and counterfactual NLLs."""
    def __init__(self,amplitudes,prior):
        self.grid=sorted(map(float,amplitudes))
        if not self.grid or self.grid[0]!=0. or not all(map(math.isfinite,self.grid)) or len(set(self.grid))!=len(self.grid):
            raise ValueError("the nested dose comparator requires a nonnegative measured physical grid")
        if set(prior)!={"parent","reduced","state"} or any(not math.isfinite(x) or x<=0 for x in prior.values()) or not math.isclose(sum(prior.values()),1.,abs_tol=1e-14,rel_tol=0.):
            raise ValueError("supply positive normalized prior weights over parent, reduced and state")
        self.prior=dict(prior)
        self.state=None
        self.pending=None

    @staticmethod
    def choose(p,levels):
        mean=math.fsum(p[k]*levels[k] for k in p)
        return min(set(levels.values()),key=lambda v:(abs(v-mean),v))

    def decide(self,state_amplitude):
        if self.pending is not None:raise ValueError("previous decision has not received its observed outcome")
        if state_amplitude not in self.grid:raise ValueError("state program requested an unmeasured amplitude")
        levels=dict(parent=0., reduced=max(a for a in self.grid if a<=state_amplitude/2),state=float(state_amplitude))
        post=self.prior.copy() if self.state is None else {k:math.exp(v) for k,v in self.state["log_weights"].items()}
        result=dict(dose=self.choose(post,levels),prior_dose=self.choose(self.prior,levels),experts=levels,posterior_before=post)
        self.pending=levels.copy()
        return result

    def observe(self,nll_by_physical_dose):
        if self.pending is None:raise ValueError("make a decision before recording an outcome")
        losses={k:float(nll_by_physical_dose[v]) for k,v in self.pending.items()}
        report=update(losses,prior=self.prior if self.state is None else None,state=self.state)
        self.state=report["state"]
        self.pending=None
        return report


def replay(bank,policy,frozen):
    """Run the actual discrete action and the distinct predictive probability mixture per document."""
    policy=policy.get("policy",policy)
    proposed=actions(policy,bank.names,bank.x)
    lookup={v:i for i,v in enumerate(bank.alphas)}
    prior=frozen["prior"]
    chosen=np.empty_like(proposed);mixed=np.empty_like(proposed)
    docs={};hist={};examples=[]
    counts={key:0 for key in ("below_prior_dose","above_prior_dose","evidence_suppression","evidence_withdrawal",
                              "evidence_reactivation","last_outcome_lowered_current_dose",
                              "last_outcome_raised_current_dose","posterior_change_at_unchanged_state_dose")}
    max_bound_violation=0.
    for d,name in enumerate(bank.ids):
        tracker=EvidenceDose(bank.alphas,prior);a,b=bank.offsets[d:d+2];last=0.;last_state=0.;previous_posterior=prior
        for i in range(a,b):
            s=float(proposed[i])
            decision=tracker.decide(s)
            v=decision["dose"];initial=decision["prior_dose"];chosen[i]=v
            without_last_outcome=tracker.choose(previous_posterior,decision["experts"])
            if v<without_last_outcome:counts["last_outcome_lowered_current_dose"]+=1
            if v>without_last_outcome:counts["last_outcome_raised_current_dose"]+=1
            if v!=last:
                transition=str(last)+"->"+str(v)
                hist[transition]=hist.get(transition,0)+1
            if v<initial:counts["below_prior_dose"]+=1
            if v>initial:counts["above_prior_dose"]+=1
            if v==0 and initial>0:counts["evidence_suppression"]+=1
            if i>a and v!=last and s==last_state:counts["posterior_change_at_unchanged_state_dose"]+=1
            if i>a and v>0 and last==0 and without_last_outcome==0:counts["evidence_reactivation"]+=1
            if i>a and last>0 and v==0 and without_last_outcome>0:
                counts["evidence_withdrawal"]+=1
                if len(examples)<8:
                    examples.append(dict(document=name,boundary=int(i-a+1),prior_action=initial,state_action=s,
                                    previous_applied=last,applied=v,without_last_outcome=without_last_outcome,
                                    posterior_without_last_outcome=previous_posterior,posterior_before=decision["posterior_before"]))
            # Only now read the realized next token's probabilities for the expert actions.
            observed={alpha:bank.loss[i,lookup[alpha]] for alpha in set(decision["experts"].values())}
            report=tracker.observe(observed)
            mixed[i]=report["next_token_nll"]-bank.parent[i]
            last=v;last_state=s;previous_posterior=decision["posterior_before"]
        state=tracker.state
        max_bound_violation=max(max_bound_violation,state["mixed_nll"]-report["mixture_nll_upper"])
        docs[name]=dict(parent_nll=state["cumulative"]["parent"],physical_nll=float(sum(bank.loss[j,lookup[chosen[j]]] for j in range(a,b))),
                        mixture_nll=state["mixed_nll"],mixture_upper=report["mixture_nll_upper"],
                        posterior_after={k:math.exp(v) for k,v in state["log_weights"].items()})
    actual=bank.observed(chosen);base=bank.observed(proposed)
    return dict(doses=chosen,physical_delta=actual,mixture_delta=mixed,physical_minus_source=actual-base,
                counts=counts,transitions=hist,withdrawals=examples,documents=docs,max_bound_violation=max_bound_violation)


def audit_sequential(bank,policy,frozen,bootstrap):
    r=replay(bank,policy,frozen)
    out={}
    for k in ("physical_delta","mixture_delta","physical_minus_source"):
        v=r.pop(k);per=bank.per_doc(v);rng=np.random.default_rng(bootstrap["seed"]);draws=bootstrap["draws"]
        reps=[]
        for i in range(0,draws,128):reps.extend(per[rng.integers(len(per),size=(min(128,draws-i),len(per)))].mean(1))
        tail=(1-bootstrap["level"])/2
        out[k]=dict(mean=float(per.mean()),interval=np.quantile(reps,[tail,1-tail]).tolist(),
                    token_weighted=float(v.mean()),chosen_delta_by_doc=dict(zip(bank.ids,per.tolist())))
    levels=r.pop("doses")
    return dict(results=out,amplitude_counts={str(a):int(np.sum(levels==a)) for a in bank.alphas},**r)
