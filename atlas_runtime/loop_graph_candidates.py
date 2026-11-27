"""Rank non-overlapping execution regions using the measured module intervals and the physical visit plan."""

from collections import Counter, defaultdict
from heapq import heappop, heappush
from urllib.parse import quote

from .loop_module_profile import module_groups


def _legacy_estimates(model, plans, layout, profile, protocol):
    """Older receipts only have grouped time. Attribute it using their physical visit plan."""
    paths = {m: p for p, m in model.named_modules()}
    frequencies = Counter(plans.plans[protocol["loop_count"]][0])
    physical = {
        paths[layer]: frequencies[i] for i, layer in enumerate(plans.text.layers)
    }
    groups = defaultdict(Counter)
    measured = module_groups(model, plans)
    measured_paths = {paths[mod] for mod in measured}
    for mod, name in measured.items():
        p = paths[mod]
        if any(prefix in measured_paths for prefix in _ancestors(p)):
            continue
        count = next(
            (
                v
                for layer, v in physical.items()
                if p == layer or p.startswith(layer + ".")
            ),
            1,
        )
        family = next(
            (
                group
                for path, (group, _) in layout.items()
                if p == path or p.startswith(path + ".")
            ),
            None,
        )
        groups[name][family] += count
    estimated = Counter({family: 0.0 for family, _ in layout.values()})
    for name, visits in groups.items():
        ms = profile["evidence"]["groups"][name]["milliseconds_per_token"]
        for family, n in visits.items():
            if family is not None:
                estimated[family] += ms * n / sum(visits.values())
    return estimated


def _ancestors(path):
    while "." in path:
        path = path.rsplit(".", 1)[0]
        yield path


def _interval_estimates(layout, intervals):
    estimated = Counter()
    for path, (family, _) in layout.items():
        below = {p for p in intervals if p == path or p.startswith(path + ".")}
        estimated[family] += sum(
            intervals[p]["milliseconds_per_token"]
            for p in below
            if not any(parent in below for parent in _ancestors(p))
        )
    return estimated


def _subsets(order, scores):
    for name in order:
        yield (name,)
    if len(order) < 2:
        return
    yield tuple(order)
    # Visit exclusions in increasing lost measured time; small budgets avoid the power set.
    queue = [(0.0, ())]
    while queue:
        loss, removed = heappop(queue)
        if removed:
            yield tuple(name for i, name in enumerate(order) if i not in removed)
        if len(removed) < len(order) - 2:
            for i in range(removed[-1] + 1 if removed else 0, len(order)):
                heappush(queue, (loss + scores[order[i]], (*removed, i)))


def proposals(model, plans, layout, profile, protocol):
    if "alternatives" in protocol:
        return protocol["alternatives"], {"method": "declared alternatives"}
    intervals = profile["evidence"].get("module_intervals")
    estimated = (
        _interval_estimates(layout, intervals)
        if intervals is not None
        else _legacy_estimates(model, plans, layout, profile, protocol)
    )
    order = sorted(estimated, key=lambda k: (-estimated[k], k))
    total = (1 << len(order)) - 1
    limit = protocol.get(
        "candidate_budget", len(order) + 1 if intervals is not None else total
    )
    if type(limit) is not int or limit <= 0:
        raise ValueError("expected a positive execution candidate budget")
    choices = {}
    for groups in _subsets(order, estimated):
        label = "+".join(quote(group, safe="") for group in groups)
        choices[label if label != "normal" else "%6Eormal"] = list(groups)
        if len(choices) == limit:
            break
    return (
        choices,
        {
            "method": "singleton and joint sets followed by remaining measured families",
            "attributed_ms_per_token": dict(estimated),
            "available_subsets": total,
        },
    )
