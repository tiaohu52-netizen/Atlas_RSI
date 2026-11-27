"""Apply a frozen intervention-response tree using only pre-target observations."""
import math

import numpy as np


def _leaf(value,amplitudes):
    if not isinstance(value,(int,float)) or not math.isfinite(value) or value not in amplitudes:
        raise ValueError("tree action is outside the measured amplitude grid")
    return float(value)


def actions(policy,feature_names,observations):
    names=list(feature_names)
    x=np.asarray(observations)
    if x.ndim!=2 or x.shape[1]!=len(names) or len(names)!=len(set(names)) or not np.isfinite(x).all():
        raise ValueError("expected distinct named finite pre-target scalar observations")
    amplitudes=policy["amplitudes"]
    if 0. not in amplitudes or not all(math.isfinite(a) for a in amplitudes):
        raise ValueError("closed-loop actions need a parent and finite measured amplitudes")
    output=np.zeros(len(x),dtype=np.float64)
    eligible=np.ones(len(x),dtype=bool)
    for feature,(lo,hi) in policy.get("support",{}).items():
        col=x[:,names.index(feature)]
        eligible&=(col>=lo)&(col<=hi)
    def walk(node,indices):
        if "action" in node:
            output[indices]=_leaf(node["action"],amplitudes)
            return
        col=names.index(node["feature"]); t=float(node["threshold"])
        if not math.isfinite(t):raise ValueError("state thresholds must be finite")
        mask=x[indices,col].astype(np.float64)<=t
        walk(node["low"],indices[mask])
        walk(node["high"],indices[~mask])
    walk(policy["tree"],np.flatnonzero(eligible))
    return output


def decide(policy,observation):
    """Decide a weight amplitude before the next reference token or sample is supplied."""
    return float(actions(policy,list(observation),[list(observation.values())])[0])
