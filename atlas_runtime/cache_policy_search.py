"""Search precision assignments over the cache slots returned by a real prefill."""
from collections import defaultdict
import json


def regions(slots, space):
    """Partition observed slots, optionally separating heads on an explicitly supplied axis."""
    by = space["partition"]
    if not isinstance(by, list) or len(set(by)) != len(by):
        raise ValueError("partition must contain distinct observed fields")
    groups = defaultdict(list)
    group_labels = {}
    for slot in slots:
        if any(slot[key] not in (allowed if isinstance(allowed, list) else [allowed])
               for key, allowed in space.get("where", {}).items()):
            continue
        if "head" in by:
            axis = space["head_axis"]
            if type(axis) is not int or not -len(slot["shape"]) <= axis < len(slot["shape"]):
                raise ValueError("the declared head axis must exist in every selected slot")
            heads = range(slot["shape"][axis])
        else:
            heads = [None]
        for head in heads:
            selector = dict(layer=slot["layer"], kind=slot["kind"])
            if head is not None:
                selector.update(head_axis=axis, heads=[head])
            labels = {key: head if key == "head" else slot[key] for key in by}
            label_key = json.dumps(labels, ensure_ascii=False, sort_keys=True, allow_nan=False)
            groups[label_key].append(selector)
            group_labels[label_key] = labels
    if not groups:
        raise ValueError("no observed cache slots matched the research partition")
    return [dict(labels=group_labels[key], selectors=selectors) for key, selectors in groups.items()]


def rules_for(state, groups, choices):
    if len(state) != len(groups) or any(type(i) is not int or not 0 <= i < len(choices) for i in state):
        raise ValueError("candidate coordinates differ from the declared search space")
    rules = []
    for group, level in zip(groups, state):
        choice = choices[level]
        if choice is not None:
            if set(choice) & {"kind", "layer", "head_axis", "heads"}:
                raise ValueError("put slot selectors in the partition and codec options in the choice")
            rules.extend(dict(selector, **choice) for selector in group["selectors"])
    return rules


def state_id(state):
    return ".".join(map(str, state))


def _change(state, index, level):
    return (*state[:index], level, *state[index+1:])


def _predict(state, observed, zero, sources):
    """Transport measured one-coordinate effects from each available neighbouring state."""
    baseline = observed[zero]
    singles = [observed[_change(zero, k, level)] for k, level in enumerate(state) if level]
    additive = {s: baseline["losses"][s] + sum(a["losses"][s] - baseline["losses"][s] for a in singles)
                for s in sources}
    forecasts = []
    for k, level in enumerate(state):
        if level:
            parent = observed.get(_change(state, k, 0))
            if parent is not None:
                single = observed[_change(zero, k, level)]
                forecasts.append({s: parent["losses"][s] + single["losses"][s] - baseline["losses"][s]
                                  for s in sources})
    # Cost is a search estimate. The selector always receives the measured payloads.
    cost = baseline["cost"] + sum(a["cost"] - baseline["cost"] for a in singles)
    return additive, forecasts or [additive], cost


def explore(groups, choices, trials, evaluate, limit=None, bounds=None):
    from .mixture_selection import _bounds, _maximize

    if not choices or type(trials) is not int or trials < 1:
        raise ValueError("supply a nonempty choice set and a positive measurement budget")
    zero = (0,) * len(groups)
    observed = {zero: evaluate(zero)}
    sources = list(observed[zero]["losses"])
    observations = [{"candidate": state_id(zero), "reason": "reference assignment"}]
    size = len(choices)**len(groups)
    lower, upper = _bounds(bounds or {}, sources)
    if any(lo > hi for lo, hi in zip(lower, upper)) or sum(lower) > 1 or sum(upper) < 1:
        return observed, dict(space_size=size, measured=1, exhaustive=size==1, observations=observations,
                              stopped_reason="no mixture satisfies the supplied bounds")
    full_simplex = not any(lower) and all(hi == 1 for hi in upper)
    initial = (_change(zero, k, j) for j in range(1, len(choices)) for k in range(len(groups)))
    for state in initial:
        if len(observed) == trials:
            break
        observed[state] = evaluate(state)
        observations.append({"candidate": state_id(state), "reason": "measure one changed coordinate"})
    while len(observed) < min(trials, size):
        frontier = {_change(s, k, level) for s in observed for k in range(len(groups))
                    if s[k] == 0 for level in range(1, len(choices))}
        frontier.difference_update(observed)
        eligible = [v for v in observed.values() if limit is None or v["cost"] <= limit]
        rivals = eligible or list(observed.values())
        best = {s: min(v["losses"][s] for v in rivals) for s in sources}
        def forecast_regret(row):
            if full_simplex:
                return max(row[s] - best[s] for s in sources)
            return max(_maximize([row[s]-r["losses"][s] for s in sources], lower, upper)[0] for r in rivals)
        def proposal(state):
            additive, forecasts, cost = _predict(state, observed, zero, sources)
            scores = [forecast_regret(row) for row in forecasts]
            rank = (max(0., cost-limit) if limit is not None else 0., min(scores),
                    -(max(scores)-min(scores)), cost, state)
            return rank, additive
        state = min(frontier, key=lambda s: proposal(s)[0])
        rank, additive = proposal(state)
        result = evaluate(state)
        observed[state] = result
        observations.append(dict(candidate=state_id(state), reason="measured-neighbour forecast",
                                  predicted_additive_losses=additive, forecast_regret_score=rank[1],
                                  interaction={s: result["losses"][s]-additive[s] for s in sources}))
    return observed, dict(space_size=size, measured=len(observed), exhaustive=len(observed)==size,
                          observations=observations)
