"""Independent paired evaluation and exact sensitivity to changing the mixture of measured materials."""
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from .cooperative_lineage import digest
from .material_robust_policy import read_groups
from .state_control import actions


def mixture_path(changes, weights):
    """Upper envelope of q·changes over TV(q, weights) ≤ radius, including all breakpoints."""
    keys = sorted(changes)
    if not keys or set(keys) != set(weights):
        raise ValueError("mixture weights must name all groups")
    if not all(math.isfinite(changes[k]) and math.isfinite(weights[k]) and weights[k] >= 0 for k in keys):
        raise ValueError("finite risks and finite nonnegative mixture weights required")
    if not math.isclose(sum(weights.values()), 1., rel_tol=0., abs_tol=1e-12):
        raise ValueError("material weights must sum to one")
    mass = {k: float(weights[k]) for k in keys}
    recipient = max(keys, key=changes.__getitem__)
    radius = 0.
    value = math.fsum(changes[k] * mass[k] for k in keys)
    line = [dict(radius=radius, worst=float(value), mixture=dict(mass))]
    crossing = 0. if value >= 0 else None
    for donor in sorted(keys, key=changes.__getitem__):
        gap = changes[recipient] - changes[donor]
        qty = mass[donor]
        if gap <= 0 or qty == 0:
            continue
        mass[recipient] += qty
        mass[donor] = 0.
        next_value = math.fsum(changes[k] * mass[k] for k in keys)
        if crossing is None and next_value >= 0:
            crossing = float(radius + min(qty, -value/gap))
        radius += qty
        value = next_value
        line.append(dict(radius=radius, worst=float(value), mixture=dict(mass)))
    if radius < 1.:
        line.append(dict(radius=1., worst=float(value), mixture=dict(mass)))
    return dict(breakpoints=line, first_nonnegative_radius=crossing,
                worst_over_simplex=float(max(changes.values())))


def paired_summary(new, old, weights, bootstrap):
    """Resample documents in each group once per draw, jointly for the two policies."""
    keys = sorted(weights)
    draws, level = bootstrap["draws"], bootstrap["level"]
    if type(draws) is not int or draws < 2 or not 0 < level < 1:
        raise ValueError("invalid document bootstrap")
    rng = np.random.default_rng(bootstrap["seed"])
    # Axes are material, bootstrap draw and policy. Keep paired original/learned losses together.
    sampled = np.empty((len(keys), draws, 2), dtype=np.float64)
    point = np.empty((len(keys), 2), dtype=np.float64)
    for j,k in enumerate(keys):
        values = np.column_stack((old[k], new[k]))
        if len(values) < 2 or not np.isfinite(values).all():
            raise ValueError("at least two complete paired documents per material required")
        point[j] = values.mean(0)
        for start in range(0, draws, 128):
            stop = min(start+128,draws)
            idx = rng.integers(len(values),size=(stop-start,len(values)))
            sampled[j,start:stop] = values[idx].mean(1)
    mass = np.asarray([weights[k] for k in keys])
    q = (1-level)/2
    def summary(value, rep):
        return dict(mean=float(value), interval=np.quantile(rep,[q,1-q]).tolist())
    extremum = sampled.max(axis=0)
    worst_diff = summary(point[:,1].max()-point[:,0].max(), extremum[:,1]-extremum[:,0])
    # Joint marginal intervals for old, new, and paired contrasts; simultaneous only to
    # the accuracy of the individual percentile intervals, not a finite-sample bound.
    alpha = q/(3*len(keys))
    lower, upper = np.quantile(sampled,[alpha,1-alpha],axis=1)
    diff_lo, diff_hi = np.quantile(sampled[:,:,1]-sampled[:,:,0],[alpha,1-alpha],axis=1)
    worst_diff["simultaneous_envelope"] = [float(max(lower[:,1].max()-upper[:,0].max(),diff_lo.min())),
                                          float(min(upper[:,1].max()-lower[:,0].max(),diff_hi.max()))]
    group_rows = {}
    for i,k in enumerate(keys):
        group_rows[k] = dict(original=summary(point[i,0],sampled[i,:,0]),
                             proposed=summary(point[i,1],sampled[i,:,1]),
                             proposed_minus_original=summary(point[i,1]-point[i,0],sampled[i,:,1]-sampled[i,:,0]))
    changed = dict(zip(keys,(point[:,1]-point[:,0]).tolist()))
    macro = np.einsum("g,gbi->bi",mass,sampled)
    return dict(materials=group_rows, worst_proposed_minus_worst_original=worst_diff,
                worst_proposed=summary(point[:,1].max(),extremum[:,1]),
                worst_original=summary(point[:,0].max(),extremum[:,0]),
                material_equal_proposed=summary(mass@point[:,1],macro[:,1]),
                material_equal_original=summary(mass@point[:,0],macro[:,0]),
                material_equal_difference=summary(mass@(point[:,1]-point[:,0]),macro[:,1]-macro[:,0]),
                mixture_proposed_vs_parent=mixture_path(dict(zip(keys,point[:,1])),weights),
                mixture_proposed_vs_original=mixture_path(changed,weights))


def dose_matched_expectation(bank, old, proposed):
    """Shuffle doses within document and previous-policy dose, averaging over every permutation."""
    expectation = np.zeros(len(bank.x), dtype=float)
    for lo, hi in zip(bank.offsets[:-1],bank.offsets[1:]):
        for original in np.unique(old[lo:hi]):
            ix = lo + np.flatnonzero(old[lo:hi] == original)
            probabilities = np.array([(proposed[ix] == a).mean() for a in bank.alphas])
            expectation[ix] = bank.changes[ix] @ probabilities
    return bank.per_doc(expectation)


def forced_splits(tree, path=()):
    """Replace one split with a single outcome, preserving all other decisions."""
    if "action" in tree:
        return
    for side in ("low","high"):
        label = "/".join((*path,side))
        yield label, tree["feature"], tree["threshold"], tree[side]
    for child in ("low","high"):
        for label, feature, threshold, replacement in forced_splits(tree[child],(*path,child)):
            yield label, feature, threshold, {**tree,child:replacement}


def assess(req):
    groups, identities = read_groups(req)
    path = Path(req["fit_report"]["path"])
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != req["fit_report"]["sha256"]:
        raise ValueError("development report hash mismatch")
    fit = json.loads(raw)
    if digest(fit["policy"]) != fit["selected"]:
        raise ValueError("frozen policy differs from development selection")
    development_docs = {doc for panel in fit["split_documents"].values() for fold in panel for doc in fold}
    if any(development_docs.intersection(bank.ids) for bank in groups.values()):
        raise ValueError("audit documents were used in induction, challenge or selection")
    for model in set(identities).intersection(fit["development_banks"]):
        for key in ("parent_sha256", "edit_sha256"):
            if identities[model][key] != fit["development_banks"][model][key]:
                raise ValueError("checkpoint or physical direction changed after selection")
    weights = req["material_weights"]
    if set(weights)!=set(req["materials"]):
        raise ValueError("supply weights for every material")
    results = {}
    for model in identities:
        documents = {}; vectors = {k:{} for k in ("original","proposed","mean_only","shuffled")}
        branch_response = {}
        for material in sorted(weights):
            b = groups[model,material]
            physical = {}
            for key, pol in (("original",fit["original"]),("proposed",fit["policy"]),("mean_only",fit["mean_only"])):
                if pol["amplitudes"] != b.alphas:
                    raise ValueError("frozen dosage grid differs from the response bank")
                levels = actions(pol,b.names,b.x)
                means = b.per_doc(b.observed(levels))
                vectors[key][material] = means
                physical[key] = (means,levels)
            shuffled=dose_matched_expectation(b,physical["original"][1],physical["proposed"][1])
            vectors["shuffled"][material]=shuffled
            if req.get("force_splits",False):
                effects={}
                for path,feature,threshold,tree in forced_splits(fit["policy"]["tree"]):
                    forced=actions(dict(fit["policy"],tree=tree),b.names,b.x)
                    forced_loss=b.per_doc(b.observed(forced))
                    effects[path]=dict(feature=feature,threshold=threshold,
                        changed_boundaries=int(np.count_nonzero(forced!=physical["proposed"][1])),
                        mean_forced_minus_selected=float(np.mean(forced_loss-physical["proposed"][0])))
                branch_response[material]=effects
            docs = []
            for i, doc in enumerate(b.ids):
                lo, hi = b.offsets[i:i+2]
                levels = physical["proposed"][1][lo:hi]
                prior = physical["original"][1][lo:hi]
                values = b.changes[lo:hi]
                row = np.arange(hi-lo)
                # Dose grids need not be sorted by physical size.
                grid = {a:j for j,a in enumerate(b.alphas)}
                difference = values[row,[grid[a] for a in levels]] - values[row,[grid[a] for a in prior]]
                decomposition = {}
                for before,after in dict.fromkeys(zip(prior,levels)):
                    if before==after:
                        continue
                    mask = (prior==before) & (levels==after)
                    decomposition[f"{before}->{after}"] = dict(count=int(mask.sum()),
                              delta_per_document_target=float(difference[mask].sum()/(hi-lo)))
                if not math.isclose(sum(x["delta_per_document_target"] for x in decomposition.values()),
                                    float(physical["proposed"][0][i]-physical["original"][0][i]),
                                    abs_tol=1e-12,rel_tol=1e-9):
                    raise ArithmeticError("dose replacements do not reconstruct paired document change")
                doses = {str(a):int(np.count_nonzero(levels == a)) for a in b.alphas}
                docs.append(dict(document=doc,targets=int(hi-lo),proposed_doses=doses,replacements=decomposition,
                                 dose_matched_expectation=float(shuffled[i]),
                                 **{k:float(data[0][i]) for k,data in physical.items()}))
            documents[material] = docs
        results[model] = dict(
            primary=paired_summary(vectors["proposed"],vectors["original"],weights,req["bootstrap"]),
            mean_only_comparison=paired_summary(vectors["proposed"],vectors["mean_only"],weights,req["bootstrap"]),
            dose_matched_post_hoc=paired_summary(vectors["proposed"],vectors["shuffled"],weights,req["bootstrap"]),
            forced_split_post_hoc=branch_response,
            documents=documents,
            used_in_rule_induction=model in fit["development_banks"])
    return dict(selected=fit["selected"], models=results, audit_identity=identities,
                development_report_sha256=req["fit_report"]["sha256"], bootstrap=req["bootstrap"],
                weights=weights, scope="group-mixture envelope is exact conditional on these empirical group means")
