"""Learn edits against unknown mixtures of observed environments using measured dose responses."""
from hashlib import sha256

import numpy as np

from .cooperative_lineage import digest
from .specimens.recursive import recursive_study
from .state_control import actions
from .state_policy_evaluation import read_bank


def read_groups(req):
    """Partition by raw document before pooling measurements from multiple checkpoints."""
    panels = req["materials"]
    flat = [document for panel in panels.values() for document in panel]
    if not panels or not flat or len(set(flat)) != len(flat):
        raise ValueError("materials must partition distinct documents")
    if not req["banks"]:
        raise ValueError("at least one registered response bank required")
    groups = {}
    identities = {}
    for model, ref in sorted(req["banks"].items()):
        bank = read_bank(ref)
        with np.load(ref["path"], allow_pickle=False) as data:
            keys = ("parent_sha256", "edit_sha256", "panel_sha256")
            identity = {k: str(data[k].item()) for k in keys}
        if any(identity[k] != ref[k] for k in keys):
            raise ValueError("response bank belongs to another parent, edit or panel")
        identities[model] = {**identity, "bank_sha256": ref["sha256"]}
        index = {d: i for i, d in enumerate(bank.ids)}
        if set(flat) != set(index):
            raise ValueError("materials must cover exactly each bank's documents")
        for material, panel in sorted(panels.items()):
            groups[model, material] = bank.subset([index[d] for d in panel])
    first = next(iter(groups.values()))
    if any(b.names != first.names or b.alphas != first.alphas for b in groups.values()):
        raise ValueError("banks must have matching state coordinates and physical amplitudes")
    return groups, identities


def risks(groups, policy):
    return np.asarray([b.per_doc(b.observed(actions(policy, b.names, b.x))).mean() for b in groups.values()])


class OverrideSpace:
    """All one-step conditional overrides on the declared empirical quantile grid."""

    def __init__(self, groups, quantiles, features):
        self.groups = groups
        first = next(iter(groups.values()))
        self.alphas = first.alphas
        self.rules = []
        # Distinct *per-environment* cut points allow a rare group to propose thresholds.
        for name in features:
            col = first.names.index(name)
            cuts = np.unique([t for b in groups.values() for t in np.quantile(b.x[:, col], quantiles)])
            self.rules.extend((name, col, float(t), side) for t in cuts for side in ("low", "high"))
        self.matrices = []
        for b in groups.values():
            # Rows represent cuts. Group contribution for every action uses equal document weight.
            bounds, arrays = [], []
            for col in dict.fromkeys(rule[1] for rule in self.rules):
                cut = np.asarray([rule[2] for rule in self.rules if rule[1] == col and rule[3] == "low"])
                order = np.argsort(b.x[:, col], kind="stable")
                stop = np.searchsorted(b.x[order, col].astype(np.float64), cut, side="right")
                bounds.append((order, stop))
                weights = b.weights[order, None] / len(b.ids)
                prefix = np.vstack((np.zeros(len(self.alphas)), np.cumsum(b.changes[order] * weights, axis=0)))
                halves = np.stack((prefix[stop], prefix[-1] - prefix[stop]), axis=1)
                arrays.append(halves.reshape(-1, len(self.alphas)))
            self.matrices.append((bounds, np.concatenate(arrays)))

    def candidates(self, policy):
        """Compute the exact per-group means for replacing a branch while preserving its complement."""
        group_risks = []
        for bank, (bounds, fixed) in zip(self.groups.values(), self.matrices, strict=True):
            before = bank.observed(actions(policy, bank.names, bank.x)) * bank.weights / len(bank.ids)
            old_in_branch = []
            for order, stop in bounds:
                prefix = np.r_[0., np.cumsum(before[order])]
                old_in_branch.extend(np.column_stack((prefix[stop], prefix[-1]-prefix[stop])).ravel())
            group_risks.append(before.sum() + fixed - np.asarray(old_in_branch)[:, None])
        return np.stack(group_risks, axis=-1)

    def extend(self, policy, index):
        rule, arm = index
        name, _, threshold, side = self.rules[rule]
        children = {"low": policy["tree"], "high": policy["tree"]}
        children[side] = {"action": self.alphas[arm]}
        tree = dict(feature=name, threshold=threshold, **children)
        return {"amplitudes": self.alphas, "tree": tree}


def criterion(values, weight):
    """For unit mass on observed group simplexes, maximum mixture risk is the largest group risk."""
    return weight * np.max(values, axis=-1) + (1-weight) * np.mean(values, axis=-1)


def learn(req):
    groups, identities = read_groups(req)
    depth, mixtures = req["depth"], req["worst_weights"]
    quantiles = req["quantiles"]
    if type(depth) is not int or depth < 1 or not mixtures or not all(0 <= a <= 1 for a in mixtures):
        raise ValueError("positive expansion depth and worst-group weights in [0,1] required")
    if not quantiles or not all(0 < value < 1 for value in quantiles):
        raise ValueError("interior state quantiles required")
    selection_weight = req["selection_worst_weight"]
    if not 0 <= selection_weight <= 1:
        raise ValueError("selection worst-group weight must be in [0,1]")
    splits = [{}, {}, {}]
    manifest = {}
    for key, bank in groups.items():
        order = sorted(range(len(bank.ids)), key=lambda i: sha256(f'{req["seed"]}/{bank.ids[i]}'.encode()).digest())
        sizes = req["split_counts"]
        if len(sizes) != 2 or any(type(v) is not int or v < 2 for v in sizes) or sum(sizes) > len(order) - 2:
            raise ValueError("induction, challenge and selection each need two documents per material")
        parts = [order[:sizes[0]], order[sizes[0]:sum(sizes)], order[sum(sizes):]]
        for out, ids in zip(splits, parts, strict=True):
            out[key] = bank.subset(ids)
        manifest[key[1]] = [[bank.ids[i] for i in ids] for ids in parts]
    induction, challenge, selection = splits
    first = next(iter(induction.values()))
    features = req.get("features", first.names)
    if not features or len(features) != len(set(features)):
        raise ValueError("distinct named state coordinates required")
    space = OverrideSpace(induction, quantiles, features)
    original = req["original"]
    if set(original) != {"amplitudes", "tree"} or original["amplitudes"] != first.alphas:
        raise ValueError("supply an initial tree on the physical dose grid without external support gates")
    zero = {"amplitudes": first.alphas, "tree": {"action": 0.}}
    candidates = {digest(zero): zero, digest(original): original}
    traces = []
    for initial in (zero, original):
        for weight in mixtures:
            current = initial
            for step in range(depth):
                predicted = space.candidates(current)
                score = criterion(predicted, weight)
                index = np.unravel_index(np.argmin(score), score.shape)
                if score[index] >= criterion(risks(induction, current), weight) - 1e-14:
                    break
                after = space.extend(current, index)
                measured = risks(induction, after)
                if not np.allclose(measured, predicted[index], atol=2e-12, rtol=1e-10):
                    raise ArithmeticError("enumerated group risks differ from direct per-document replay")
                traces.append(dict(parent=digest(current), child=digest(after), level=step+1, weight=weight,
                                   alternatives=score.size, group_risks=measured.tolist()))
                candidates[digest(after)] = current = after
    # The numerical specimen proposes challenge queries by disagreement on candidate response vectors.
    points = {tuple(risks(induction, policy)) + (i / len(candidates),): key
              for i, (key, policy) in enumerate(sorted(candidates.items()))}
    checked = {}
    def observe(point):
        key = points[tuple(point)]
        if key not in checked:
            checked[key] = risks(challenge, candidates[key])
        return checked[key].tolist()
    rec = recursive_study(observe, list(points), **req["recursion"])
    if rec["status"] != "ready":
        raise ValueError("recursive candidate study failed: " + rec["status"])
    for key in (digest(zero), digest(original)):
        checked.setdefault(key, risks(challenge, candidates[key]))
    n = req["shortlist"]
    if type(n) is not int or n < 1:
        raise ValueError("positive challenge shortlist required")
    finalists = {digest(zero), digest(original)}
    for w in {0., 1., selection_weight}:
        finalists.update(sorted(checked, key=lambda k: (criterion(checked[k], w), k))[:n])
    selected_risks = {key: risks(selection, candidates[key]) for key in finalists}
    def choose(weight):
        return min(finalists, key=lambda k: (criterion(selected_risks[k], weight), k))
    selected = choose(selection_weight)
    return dict(policy=candidates[selected], selected=selected, mean_only=candidates[choose(0.)],
                original=original, split_documents=manifest, group_order=[list(k) for k in groups],
                development_banks=identities, traces=traces, candidates=len(candidates),
                recursive={k: rec[k] for k in ("status", "parent_calls", "virtual_calls", "requested_depth", "rounds")},
                selection={k: v.tolist() for k,v in sorted(selected_risks.items())},
                challenge={k: v.tolist() for k,v in sorted(checked.items())})
