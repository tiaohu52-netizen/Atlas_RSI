"""Sequential log loss for a Bayesian mixture of predictive distributions."""
import math

from atlas_runtime.contract.generated import schema_id

REPORT_SCHEMA = schema_id("prequential_report")


def event_losses(events):
    """Read expert losses in submitted order, including an archived loss panel."""
    if isinstance(events, list):
        return events
    from .loss_panel import PANEL_SCHEMA

    if not isinstance(events, dict) or events.get("schema") != PANEL_SCHEMA:
        raise ValueError(f"supply an event array or an {PANEL_SCHEMA} panel")
    rows = events.get("observations")
    if not isinstance(rows, list):
        raise ValueError("the loss panel needs an ordered observations array")
    result = []
    for index, row in enumerate(rows):
        losses = row.get("losses") if isinstance(row, dict) else None
        if not isinstance(losses, dict) or any(type(loss) not in (int, float) for loss in losses.values()):
            raise ValueError(f"loss panel observation {index} needs named numerical losses")
        result.append(losses)
    return result


def _logsum(values):
    high = max(values)
    return high + math.log(math.fsum(math.exp(v-high) for v in values))


def update(losses, *, prior=None, state=None):
    """Only the probabilities of the same realized outcome are needed at each event."""
    if not losses or any(not isinstance(k,str) or not math.isfinite(v) or v<0 for k,v in losses.items()):
        raise ValueError("supply named, finite nonnegative predictive log losses")
    if state is None:
        prior = {k:1/len(losses) for k in losses} if prior is None else dict(prior)
        if set(prior)!=set(losses) or any(not math.isfinite(v) or v<=0 for v in prior.values()) or not math.isclose(
                math.fsum(prior.values()),1.,rel_tol=0.,abs_tol=1e-14):
            raise ValueError("prior probabilities must be positive and sum to one")
        mass = math.fsum(prior.values())
        prior = {k:v/mass for k,v in prior.items()}
        state = dict(prior=prior,log_weights={k:math.log(v) for k,v in prior.items()},
                     cumulative={k:0. for k in prior},mixed_nll=0.,events=0)
    elif prior is not None or any(set(state[k])!=set(losses) for k in ("prior","log_weights","cumulative")):
        raise ValueError("continuation requires the same expert set and frozen prior")
    if (type(state["events"]) is not int or state["events"]<0 or not math.isfinite(state["mixed_nll"])
            or not all(math.isfinite(v) and v>=0 for v in state["cumulative"].values())
            or not all(math.isfinite(v) and v<=1e-12 for v in state["log_weights"].values())
            or not math.isclose(_logsum(state["log_weights"].values()),0.,abs_tol=1e-12)
            or not all(math.isfinite(v) and v>0 for v in state["prior"].values())
            or not math.isclose(math.fsum(state["prior"].values()),1.,rel_tol=0,abs_tol=1e-14)):
        raise ValueError("invalid continuation of the predictive mixture")
    offset = min(losses.values())
    unnormalized = {k:state["log_weights"][k]-(v-offset) for k,v in losses.items()}
    logprob = _logsum(unnormalized.values())
    nll = offset-logprob
    cumulative = {k:state["cumulative"][k]+v for k,v in losses.items()}
    new = dict(prior=state["prior"],log_weights={k:v-logprob for k,v in unnormalized.items()},
               cumulative=cumulative,mixed_nll=state["mixed_nll"]+nll,events=state["events"]+1)
    if not all(math.isfinite(v) for v in (*cumulative.values(),new["mixed_nll"],*new["log_weights"].values())):
        raise ArithmeticError("accumulated log losses exceed binary64 range")
    ceiling = min(v-math.log(new["prior"][k]) for k,v in cumulative.items())
    return dict(state=new, next_token_nll=nll, best_expert_nll=min(cumulative.values()),
                mixture_nll_upper=ceiling, excess_over_best=new["mixed_nll"]-min(cumulative.values()))
