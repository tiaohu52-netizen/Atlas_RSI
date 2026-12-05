"""Attribution of pure higher-order interactions after group screening.

A pure k-way interaction term fires only when ALL its participant axes are active together.
Pairwise straddling logic cannot see it: any probe missing one participant reads flat.
Once screening flags a group as active-but-unexplained, exact elimination attributes it:
remove one axis at a time — if the fire dies, that axis is a participant. For a pure
interaction this is exact, not heuristic: the participant set is the unique minimal firing
set, verified by direct observation (fires exactly when all participants on, dies when any
one is removed). Cost is linear in group size, honestly reported per query.
"""

from __future__ import annotations

from .active import error


def attribute_interaction(surface, group, base, tolerance, observe):
    """Attribute a pure interaction inside ``group`` by exact elimination.

    observe(names) performs one real observation; base is the empty-set reference value.
    Returns (participants, report): participants is the tuple of axis names forming the
    minimal firing set, or None when the group's activity is not a pure interaction
    (e.g. independent effects or mixed orders — honestly reported, never guessed)."""
    report = {"method": "exact_elimination", "queries": [], "group": list(group)}

    def fires(names):
        value = observe(tuple(sorted(names)))
        report["queries"].append({"changed": sorted(names), "reason": "interaction_attribution",
                                  "observed": None if value is None else list(value)})
        if value is None:
            return None
        return error(value, base) > tolerance

    if not fires(group):
        return None, {**report, "status": "group_does_not_fire",
                      "semantics": "nothing to attribute — the group reads flat against baseline"}
    participants = []
    for axis in group:
        # independent elimination: probe the FULL group minus this one axis. For a pure
        # interaction the fire dies exactly when a participant is missing; non-participants
        # may stay on without effect. Cumulative removal would be wrong here — once any
        # participant leaves the probe the fire never returns, convicting every later axis.
        trial = fires(tuple(a for a in group if a != axis))
        if trial is False:
            participants.append(axis)
        elif trial is None:
            return None, {**report, "status": "observation_failed"}
    if len(participants) < 2:
        return None, {**report, "status": "not_an_interaction",
                      "semantics": "effect does not need multiple axes — independent or single-axis effect"}
    # exact verification: full participant set must fire, and removing any one must kill it
    if not fires(tuple(participants)):
        return None, {**report, "status": "verification_failed",
                      "semantics": "eliminated set does not reproduce the fire — not a pure interaction"}
    for axis in participants:
        reduced = [a for a in participants if a != axis]
        if fires(tuple(reduced)):
            return None, {**report, "status": "verification_failed",
                          "semantics": f"fire survives removal of {axis} — interaction is not pure or not single"}
    return tuple(participants), {**report, "status": "attributed",
                                 "order": len(participants),
                                 "semantics": "exact: fires exactly when all participants active; "
                                              "removing any one kills it — verified by direct observation"}
