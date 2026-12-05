"""Apply a frozen intervention-response tree using only pre-target observations."""
import math

import numpy as np

from .state_observations import DIRECTION_FEATURE,undetermined_direction


def _leaf(value,amplitudes):
    if not isinstance(value,(int,float)) or not math.isfinite(value) or value not in amplitudes:
        raise ValueError("tree action is outside the measured amplitude grid")
    return float(value)


def prescriptions(policy,feature_names,observations):
    """Give every row a dose, and mark the rows where no dose is defined.

    A decision may only read a measured number. When the direction geometry did not resolve,
    the direction column carries the named undetermined state instead of an angle, and there is
    nothing there to compare against a threshold. Such a row has no prescription: it is never
    given a substitute dose, and it is reported instead of being rounded into one.
    """
    names=list(feature_names)
    x=np.asarray(observations)
    if x.ndim!=2 or x.shape[1]!=len(names) or len(names)!=len(set(names)) or not np.isfinite(x).all():
        raise ValueError("expected distinct named finite pre-target scalar observations")
    amplitudes=policy["amplitudes"]
    if 0. not in amplitudes or not all(math.isfinite(a) for a in amplitudes):
        raise ValueError("closed-loop actions need a parent and finite measured amplitudes")
    undetermined=undetermined_direction(x,names)
    output=np.zeros(len(x),dtype=np.float64)
    eligible=np.ones(len(x),dtype=bool)
    undefined=np.zeros(len(x),dtype=bool)
    for feature,(lo,hi) in policy.get("support",{}).items():
        col=x[:,names.index(feature)]
        if feature==DIRECTION_FEATURE:
            blocked=undetermined["mask"]
            undefined|=blocked
            judged=~blocked
            eligible[judged]&=(col[judged]>=lo)&(col[judged]<=hi)
            eligible&=~blocked
        else:
            eligible&=(col>=lo)&(col<=hi)
    def walk(node,indices):
        if "action" in node:
            output[indices]=_leaf(node["action"],amplitudes)
            return
        col=names.index(node["feature"]); t=float(node["threshold"])
        if not math.isfinite(t):raise ValueError("state thresholds must be finite")
        if node["feature"]==DIRECTION_FEATURE:
            blocked=undetermined["mask"][indices]
            if blocked.any():
                undefined[indices[blocked]]=True
                indices=indices[~blocked]
                if not len(indices):return
        mask=x[indices,col].astype(np.float64)<=t
        walk(node["low"],indices[mask])
        walk(node["high"],indices[~mask])
    walk(policy["tree"],np.flatnonzero(eligible))
    # A row without a prescription carries no dose at all: a finite number there would be a
    # dose that no observation justified.
    output[undefined]=np.nan
    return dict(amplitude=output,undefined=undefined,undetermined=undetermined)


def actions(policy,feature_names,observations):
    """Doses for every row; a row with no defined prescription is refused, not rounded."""
    result=prescriptions(policy,feature_names,observations)
    undefined=result["undefined"]
    if undefined.any():
        raise ValueError("undetermined direction reading: %d of %d observations carry the named undetermined "
                         "direction state, so no dose is defined for them (%s)"
                         % (int(np.count_nonzero(undefined)),len(result["amplitude"]),
                            result["undetermined"]["reason"]))
    return result["amplitude"]


def decide(policy,observation):
    """Decide a weight amplitude before the next reference token or sample is supplied."""
    return float(actions(policy,list(observation),[list(observation.values())])[0])
