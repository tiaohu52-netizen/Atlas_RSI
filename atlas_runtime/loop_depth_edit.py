"""Refit an observed multi-block direction against its measured limiting windows."""

import math

from .cooperative_regions import transaction
from .loop_internal import readings, summarize
from .loop_secants import system
from .loop_gradient_repair import repair_basis
from .loop_weight_edit import choose_programs


def grouped_basis(boundary, bank, target, refine):
    first, last = boundary.frame["first_layer"], boundary.frame["last_layer"]
    groups = {}
    for k, v in target.items():
        layer = boundary.physical_layers[v.region.module]
        key = k if refine else f"depth-{(layer - first) * 4 // (last - first + 1)}"
        groups.setdefault(key, {})[k] = v
    if refine:
        groups["return_to_original"] = target
    basis = []
    for key, group in sorted(groups.items()):
        edits = bank.difference(group, {}) if refine else list(group.values())
        delta = {
            e.region.id: e.after.float()
            - bank.current(target if refine else {}, e.region.id).float()
            for e in edits
        }
        basis.append(dict(id=key, probes=edits, delta=delta, regions=sorted(group)))
    return basis


def guard_reading(boundary, guard, initial, cap):
    names = {r.id for r in guard}
    values = {k: v for k, v in initial["examples"].items() if k in names}
    pending = [r for r in guard if r.id not in values]
    for i in range(0, len(pending), 24):
        batch = readings(boundary, pending[i : i + 24])
        values.update(batch["examples"])
        if batch["max_final_drift"] > cap:
            break
    return summarize(values), len(values) == len(guard)


def develop_depths(
    boundary, bank, current, fit, val, guard, seed_guard, val_base, config, invoke, index, feedback
):
    settings = config["campaign"]
    source = settings["recalibrate"]
    target = bank.load_verified(boundary.allowed, source["patch"], source["model_digest"])
    bank.check_radius(target)
    lookup = {r.id: r for r in guard}
    protect = list(
        {
            r.id: r for r in ([lookup[k] for k in source["limiting_contexts"]] + list(feedback))
        }.values()
    )
    # First fit effects from the exact original. On a second attempt, measure signed
    # reversions of individual rectangles around the observed multi-region trajectory.
    refine = index > 1
    repair = source.get("repair_gradients", False)
    if repair:
        if not refine:
            anchor = target
            origin = "frozen_candidate"
        else:
            with transaction(list(target.values())):
                full = readings(boundary, protect)["max_final_drift"]
            fraction = min(1.0, math.sqrt(config["max_final_drift"] / full)) if full > 0 else 1.0
            anchor = bank.from_root(target, fraction)
            origin = f"measured_root_fraction_{fraction:.8f}"
    else:
        anchor = target if refine else {}
        origin = "frozen_candidate" if refine else "original"
    screening = {}
    with transaction(list(anchor.values())):
        if repair:
            basis, screening = repair_basis(boundary, bank, anchor, fit, protect, config, invoke)
        else:
            basis = grouped_basis(boundary, bank, target, refine)
        measured = system(boundary, fit, protect, basis, config)
        cap = config["max_final_drift"]
        proposals = []
        solves = []
        for budget in dict.fromkeys(
            (measured["drift_limit"], math.sqrt(measured["drift_limit"] * cap), cap)
        ):
            request = dict(measured, drift_limit=budget)
            result = invoke("recursion.joint_step", request)
            solves.append(result)
            for name in ("joint", "best_single"):
                if result[name] is None:
                    continue
                vector = result[name]["coefficients"]
                scales = (1.0, 0.85, 0.65, 0.5) if name == "joint" else (1.0,)
                for factor in scales:
                    proposals.append((name, [factor * v for v in vector]))
        if repair:
            ids = [b["id"] for b in basis]
            if "final_drift_correction" in ids:
                j = ids.index("final_drift_correction")
                proposals.extend(
                    ("measured_final_gradient", [a if i == j else 0.0 for i in range(len(ids))])
                    for a in (1.0, 0.5)
                )
            if "return_to_original" in ids:
                j = ids.index("return_to_original")
                # Test the actual BF16 segment to the feasible original for each complete solve.
                anchors = [s["joint"]["coefficients"] for s in solves if s["joint"]]
                for vector in anchors:
                    for f in (0.4, 0.6, 0.8):
                        c = [v * f for v in vector]
                        c[j] += 1.0 - f
                        proposals.append(("joint_root_segment", c))
        if solves[0]["joint"]:
            vec = solves[0]["joint"]["coefficients"]
            indices = sorted(range(len(basis)), key=lambda j: -abs(vec[j]))[:2]
            for j in indices:
                proposals.append(
                    ("matched_single", [v if i == j else 0.0 for i, v in enumerate(vec)])
                )
        record = dict(
            round=index,
            selected=None,
            trials=[],
            decisions=[],
            fit_ids=[r.id for r in fit],
            protected_fit_ids=[r.id for r in protect],
            basis=[{"id": b["id"], "regions": b["regions"]} for b in basis],
            joint_request=measured,
            joint_solutions=solves,
            source_model=source["model_digest"],
            anchor=origin,
            screening=screening,
        )
        seen = set()
        options = []
        for name, coefficients in proposals:
            state = bank.apply_coefficients(anchor, basis, coefficients)
            if state is None:
                continue
            stamp = bank.state_id(state)
            changes = bank.difference(current, state)
            if stamp in seen or not changes:
                continue
            seen.add(stamp)
            key = f"{index}-depth-{len(record['trials']) + 1}"
            scale = math.hypot(*coefficients)
            areas = [v.region.id for v in changes]
            data = dict(
                id=key,
                kind=name,
                scale=scale,
                state=stamp,
                regions=areas,
                coefficients=coefficients,
            )
            record["trials"].append(data)
            with transaction(bank.difference(anchor, state)):
                pressure = readings(boundary, protect)
                data["limiting_windows"] = pressure
                if pressure["max_final_drift"] > cap:
                    continue
                validation = readings(boundary, val)
            data["validation"] = validation
            if any(set(a[1]) == set(areas) and a[2] == scale for a, _, _ in options):
                continue
            options.append(((key, areas, scale, validation), state, data))
        while options:
            decision = choose_programs(
                invoke, "validation", val, val_base, [a for a, _, _ in options], config
            )
            record["decisions"].append(decision)
            if decision["selected"] is None:
                break
            arm = next(o for o in options if o[0][0] == decision["selected"])
            a, state, data = arm
            with transaction(bank.difference(anchor, state)):
                known, complete = guard_reading(boundary, guard, data["limiting_windows"], cap)
            data.update(known_guard=known, known_guard_complete=complete)
            if (
                complete
                and known["max_final_drift"] <= cap
                and known["first_gap"] <= seed_guard["first_gap"]
            ):
                record["frozen"] = a[0]
                return (
                    state,
                    data,
                    record,
                    {"method": "measured depth coefficients", "regions": sorted(target)},
                )
            data["guard_veto"] = True
            options = [o for o in options if o[0][0] != a[0]]
    return None, None, record, {"method": "measured depth coefficients", "regions": sorted(target)}
