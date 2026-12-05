"""Use declared calibration data to rescale a previously measured multi-block direction."""

import math

from .loop_internal import readings
from .cooperative_regions import transaction
from .loop_weight_edit import choose_programs


def rescale(boundary, bank, current, fit, val, guard, seed_guard, val_base, config, invoke):
    settings = config["campaign"]
    source = settings["recalibrate"]
    target = bank.load_verified(boundary.allowed, source["patch"], source["model_digest"])
    bank.check_radius(target)
    # The original model has exactly zero final drift in every window. The supplied
    # direction is only a candidate, even if a previous round accepted it locally.
    limit = config["max_final_drift"] * settings["design_drift_fraction"]
    chosen = source.get("measured_scale")
    design = {"design_drift": limit, "acceptance_limit": config["max_final_drift"]}
    if chosen is None:
        with transaction(list(target.values())):
            full_fit, full_guard = readings(boundary, fit), readings(boundary, guard)
        observed = max(full_guard["max_final_drift"], full_fit["max_final_drift"])
        predicted = min(1.0, math.sqrt(limit / observed)) if observed else 1.0
        scales = sorted(
            {min(1.0, predicted * f) for f in (0.50, 0.72, 0.88, 1.0, 1.14, 1.30)}, reverse=True
        )
        design.update(original_direction_drift=observed, predicted_fraction=predicted)
    else:
        scales = [chosen["fraction"]]
        design["measured_scale"] = chosen
    record = dict(
        round=1,
        selected=None,
        trials=[],
        decisions=[],
        fit_ids=[r.id for r in fit],
        protected_fit_ids=[r.id for r in guard],
        source_model=source["model_digest"],
        source_patch=source["patch"]["id"],
        **design,
    )
    screen = dict(
        method="rescale frozen multi-region direction",
        patch=source["patch"]["id"],
        regions=sorted(target),
    )
    options = []
    seen = set()
    for scale in scales:
        state = bank.from_root(target, scale)
        changes = bank.difference(current, state)
        stamp = bank.state_id(state)
        if chosen and chosen["state_digest"] != stamp:
            raise ValueError("replayed scale differs from the measured BF16 weight state")
        if not changes or stamp in seen:
            continue
        seen.add(stamp)
        with transaction(list(state.values())):
            calibration = readings(boundary, guard)
            validation = readings(boundary, val)
        name = f"scale-{len(record['trials']) + 1}"
        regions = [e.region.id for e in changes]
        trial = dict(
            id=name,
            kind="measured_rescale",
            scale=scale,
            state=stamp,
            regions=regions,
            known_guard=calibration,
            validation=validation,
        )
        record["trials"].append(trial)
        if (
            calibration["max_final_drift"] > config["max_final_drift"]
            or calibration["first_gap"] > seed_guard["first_gap"]
        ):
            trial["guard_veto"] = True
        else:
            options.append(((name, regions, scale, validation), state, trial))
    if not options:
        return None, None, record, screen
    decision = choose_programs(
        invoke, "validation", val, val_base, [a for a, _, _ in options], config
    )
    record["decisions"].append(decision)
    for a, state, trial in options:
        if a[0] == decision["selected"]:
            record["frozen"] = a[0]
            return state, trial, record, screen
    return None, None, record, screen
