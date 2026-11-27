"""Freeze development-only gradient controls at the stored displacement norm of a nominated edit."""
import math

import numpy as np
import torch

from .cooperative_lineage import digest
from .transfer_directions import common_descent, coordinate_axes
from .transfer_fit import fixed_parent
from .weight_coordinates import WeightCoordinates


def ablate(loaded,req):
    frozen,fit=req["frozen"],req["fit_readings"]
    if (digest(fit)!=frozen["fit_readings_sha256"] or fit["parent_sha256"]!=frozen["expected_base_digest"]):
        raise ValueError("gradient control readings differ from the frozen selector's inputs")
    params=dict(loaded.model.named_parameters(remove_duplicate=False))
    space=[(n,i) for n,i in fit["space"] if any(a["parameter"]==n and a["start"]<=i<a["stop"]
                                                for a in req["region"])]
    if not space:raise ValueError("no fit coordinates in the requested control region")
    lookup={tuple(s):j for j,s in enumerate(fit["space"])}
    fields=[lookup[s] for s in space]
    def read():
        return np.array([float(params[n].detach().reshape(-1)[i]) for n,i in space],dtype=np.float64)
    results={}
    with fixed_parent(loaded,req["fingerprint_chunk_bytes"],frozen["expected_base_digest"]) as parent:
        original=read()
        with WeightCoordinates(loaded.model,frozen["axes"],req["tile_elements"]) as path:
            path.apply(frozen["candidate_point"])
            if digest(path.receipts())!=frozen["expected_candidate_sha256"]:
                raise ValueError("the nominated candidate does not replay")
            incumbent=read()-original
        goal=float(np.linalg.norm(incumbent))
        if goal==0:raise ValueError("nominated candidate has zero effect in the control region")
        for name,groups in req["gradient_groups"].items():
            gradients=[np.asarray(fit["gradients"][g])[fields] for g in groups]
            downhill,weights,gap=common_descent(gradients,req["solver_iterations"])
            length=float(np.linalg.norm(downhill))
            if length==0:raise ValueError(f"zero control direction: {name}")
            axes=coordinate_axes(space,downhill*(goal/length))
            def trial(path,multiple):
                path.apply([multiple]*len(axes))
                dx=read()-original
                return float(np.linalg.norm(dx)),dx
            with WeightCoordinates(loaded.model,axes,req["tile_elements"]) as path:
                lower,upper=0.,1.
                size,_=trial(path,upper)
                while size<goal:
                    lower,upper=upper,2*upper
                    size,_=trial(path,upper)
                for _ in range(55):
                    midpoint=(lower+upper)*.5
                    if midpoint in (lower,upper):break
                    size,_=trial(path,midpoint)
                    if size>=goal:upper=midpoint
                    else:lower=midpoint
                candidates=[(abs(trial(path,v)[0]-goal),v) for v in (lower,upper,1.)]
                _,v=min(candidates)
                norm,dx=trial(path,v)
                edits=path.receipts()
            results[name]=dict(axes=axes,candidate_point=[v]*len(axes),expected_base_digest=parent,
                expected_weight_chain=parent,expected_candidate_sha256=digest(edits),edits=edits,gradient_groups=groups,
                mixture_weights=weights.tolist(),duality_gap=gap,displacement_norm=norm,reference_norm=goal,
                relative_norm_error=(norm-goal)/goal,cosine_to_frozen=float(dx@incumbent/(goal*norm)),
                reference_candidate_sha256=frozen["expected_candidate_sha256"],fit_readings_sha256=digest(fit))
    return results
