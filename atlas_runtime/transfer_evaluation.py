"""Paired, stratified inference for a fixed intervention on disjoint document panels."""
import math

import numpy as np


def evaluate(arms, primary, *, group_weights, draws, seed, level, reference_arm=None):
    """Each cell is candidate loss minus physical parent loss for the same document and group."""
    if not arms or not primary or len(set(primary)) != len(primary):
        raise ValueError("name at least one arm and distinct primary panels")
    if type(draws) is not int or draws < 2 or not 0 < level < 1:
        raise ValueError("supply a resampling budget and an interval level in (0,1)")
    if not group_weights or any(not math.isfinite(w) or w < 0 for w in group_weights.values()) or not math.isclose(
            math.fsum(group_weights.values()),1.,rel_tol=0.,abs_tol=1e-14):
        raise ValueError("supply normalized group probabilities")
    if reference_arm is not None and reference_arm not in arms:
        raise ValueError("reference arm is missing")
    first = next(iter(arms.values()))
    if not set(primary) <= set(first):
        raise ValueError("a primary panel is missing")
    documents = {p:sorted(values) for p,values in first.items()}
    ids = [doc for ds in documents.values() for doc in ds]
    if not ids or len(ids) != len(set(ids)) or any(len(ds)<2 for ds in documents.values()):
        raise ValueError("panels must contain at least two distinct documents and may not overlap")
    groups = sorted(group_weights)
    weights = np.asarray([group_weights[g] for g in groups], dtype=np.float64)
    weights /= weights.sum()
    def stats(tables):
        rng = np.random.default_rng(seed)
        replicates = {}
        observed = {}
        for name in sorted(tables):
            matrix = tables[name]
            scores = matrix @ weights
            boot = np.empty(draws,dtype=np.float64)
            for i in range(draws):
                boot[i] = scores[rng.integers(len(scores),size=len(scores))].mean()
            tails = [(1-level)/2,(1+level)/2]
            interval = np.quantile(boot,tails).tolist()
            replicates[name] = boot
            observed[name] = dict(documents=len(scores),mean=float(scores.mean()),interval=interval,
                group_means=dict(zip(groups,matrix.mean(axis=0).tolist())), improved_documents=int((scores<0).sum()),
                unchanged_documents=int((scores==0).sum()))
        count = sum(len(documents[n]) for n in primary)
        pooled = sum(replicates[n] * (len(documents[n])/count) for n in primary)
        mean = math.fsum(observed[n]["mean"] * (len(documents[n])/count) for n in primary)
        interval = np.quantile(pooled,tails).tolist()
        return dict(panels=observed,primary_mean=mean,primary_interval=interval,
                    primary_pass=interval[1]<0 and all(observed[n]["mean"]<0 for n in primary))
    tables = {}
    for name, panels in arms.items():
        if panels.keys() != documents.keys():
            raise ValueError("all arms must use identical panels")
        tables[name] = {}
        for p,rows in panels.items():
            if sorted(rows) != documents[p] or any(set(row)!=set(groups) for row in rows.values()):
                raise ValueError("pairing requires identical documents and group coordinates in every arm")
            m = np.asarray([[rows[d][g] for g in groups] for d in documents[p]],dtype=np.float64)
            if not np.isfinite(m).all():
                raise ValueError("paired changes must be finite")
            tables[name][p]=m
    results={n:stats(t) for n,t in tables.items()}
    comparisons = {n:stats({p:m-tables[reference_arm][p] for p,m in t.items()}) for n,t in tables.items()
                   if reference_arm is not None and n != reference_arm}
    return dict(versus_parent=results,versus_reference=comparisons,reference_arm=reference_arm,
                primary=list(primary),group_weights=group_weights,draws=draws,seed=seed,level=level,
                interval="paired document percentile bootstrap; independently resample within each panel")
