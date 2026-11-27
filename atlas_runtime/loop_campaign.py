"""Iterate multi-region edits against one immutable teacher on a single resident decoder."""

from __future__ import annotations

from contextlib import ExitStack
from copy import copy
import math

import torch

from .contract.generated import schema_id
from .cooperative_catalog import components
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import Replacement, transaction
from .loop_campaign_state import Weights
from .loop_internal import Boundary, readings, references
from .loop_recalibrate import rescale
from .loop_depth_edit import develop_depths
from .loop_secants import make_basis, system
from .loop_weight_edit import choose_programs
from .model_identity import state_sha256
from .parameter_edit import _digest


def evaluate(boundary, state, refs, positions=False):
    with transaction(list(state.values())):
        return readings(boundary, refs, positions=positions)


def fit_subset(refs, groups, round_index):
    selected = []
    for group in sorted({groups[r.id] for r in refs}):
        pool = [r for r in refs if groups[r.id] == group]
        offset = round_index % len(pool)
        ordered = pool[offset:] + pool[:offset]
        selected.extend(ordered[: max(1, len(pool) - 1)])
    return selected


def candidates(solution, basis):
    options = []
    for key in ("joint", "best_single"):
        if solution[key] is not None:
            options.append((key, solution[key]["coefficients"]))
    if solution["joint"]:
        c = solution["joint"]["coefficients"]
        active = sorted(
            (
                i
                for i, v in enumerate(c)
                if abs(v) > 1e-10 and basis[i]["id"] != "return_to_original"
            ),
            key=lambda i: -abs(c[i]),
        )
        if len(active) > 1:
            for i in active[:2]:
                options.append(
                    (
                        "matched_single_" + str(i),
                        [v if j == i else 0.0 for j, v in enumerate(c)],
                    )
                )
    return options


def develop(
    boundary,
    bank,
    current,
    fit,
    val,
    guard,
    guard_base,
    val_base,
    seed_guard,
    config,
    invoke,
    index,
    feedback=(),
):
    """Use fitting and known regression data only. A gate receives one frozen physical write."""
    worst = sorted(guard, key=lambda r: -guard_base["examples"][r.id]["final_drift"])[:4]
    adaptive = config["campaign"].get("adaptive_calibration", False)
    anchor = current
    root_fraction = 1.0
    if adaptive:
        worst_val = sorted(val, key=lambda r: -val_base["examples"][r.id]["final_drift"])[:3]
        worst = list({r.id: r for r in [*worst, *worst_val, *feedback]}.values())
        highest = max(guard_base["max_final_drift"], val_base["max_final_drift"])
        desired = config["max_final_drift"] * config["campaign"]["design_drift_fraction"]
        if highest > desired:
            root_fraction = math.sqrt(desired / highest)
            anchor = bank.from_root(current, root_fraction)
    with transaction(list(anchor.values())):
        basis, screen = make_basis(
            boundary, bank, anchor, fit, config, invoke, worst if adaptive else ()
        )
        measured = system(boundary, fit, worst, basis, config)
        solution = invoke("recursion.joint_step", measured)
        record = {
            "round": index,
            "selected": None,
            "trials": [],
            "decisions": [],
            "basis": [{"id": b["id"], **b["source"]} for b in basis],
            "fit_ids": [r.id for r in fit],
            "protected_fit_ids": [r.id for r in worst],
            "joint_request": measured,
            "joint_solution": solution,
            "screened_affines": len(screen["ranking"]),
            "anchor_root_fraction": root_fraction,
            "prior_limiter_ids": [r.id for r in feedback],
        }
        options = candidates(solution, basis)
        seen = set()
        for attempt in range(3):
            tested = []
            proposals = [(name, [v * (0.5**attempt) for v in vector]) for name, vector in options]
            if (
                adaptive
                and attempt
                and record["trials"]
                and basis[-1]["id"] == "return_to_original"
            ):
                # Fit the backoff to the actual measured overrun, using the immutable teacher as
                # the feasible endpoint even when the incumbent is already close to the limit.
                ref = sorted(record["trials"], key=lambda t: t["validation"]["first_gap"])
                over = next(
                    (
                        t
                        for t in ref
                        if max(
                            t["validation"]["max_final_drift"],
                            t.get("known_guard", {}).get("max_final_drift", 0.0),
                        )
                        > config["max_final_drift"]
                    ),
                    None,
                )
                if over is not None:
                    drift = max(
                        over["validation"]["max_final_drift"],
                        over.get("known_guard", {}).get("max_final_drift", 0.0),
                    )
                    frac = min(0.98, math.sqrt(config["max_final_drift"] * 0.85 / drift))
                    vec = [c * frac for c in over["coefficients"]]
                    vec[-1] += 1.0 - frac
                    proposals.insert(0, ("root_backoff", vec))
            for name, coefficients in proposals:
                state = bank.apply_coefficients(anchor, basis, coefficients)
                if state is None:
                    continue
                changes = bank.difference(anchor, state)
                effective = bank.difference(current, state)
                stamp = bank.state_id(state)
                if not effective or stamp in seen:
                    continue
                seen.add(stamp)
                with transaction(changes):
                    values = readings(boundary, val)
                ident = f"{index}-{attempt}-{name}"
                scale = math.hypot(*coefficients)
                addresses = [r.region.id for r in effective]
                # The native scorer keys an arm by the set of regions and its scalar scale.
                if any(set(a[1]) == set(addresses) and a[2] == scale for a, _, _ in tested):
                    continue
                data = {
                    "id": ident,
                    "state": stamp,
                    "kind": name,
                    "scale": scale,
                    "coefficients": coefficients,
                    "regions": addresses,
                    "validation": values,
                }
                tested.append(((ident, addresses, scale, values), state, data))
                record["trials"].append(data)
            while tested:
                verdict = choose_programs(
                    invoke,
                    "validation",
                    val,
                    val_base,
                    [a for a, _, _ in tested],
                    config,
                )
                record["decisions"].append(verdict)
                winner = verdict["selected"]
                if winner is None:
                    break
                entry = next(t for t in tested if t[0][0] == winner)
                _, state, data = entry
                with transaction(bank.difference(anchor, state)):
                    known = readings(boundary, guard)
                data["known_guard"] = known
                if (
                    known["max_final_drift"] <= config["max_final_drift"]
                    and known["first_gap"] <= seed_guard["first_gap"]
                ):
                    record["frozen"] = winner
                    return state, data, record, screen
                data["guard_veto"] = True
                tested = [t for t in tested if t[0][0] != winner]
    return None, None, record, screen


def opposite(bank, seed, current):
    result = dict(seed)
    for change in bank.difference(seed, current):
        k = change.region.id
        target = (2 * bank.current(seed, k).double() - change.after.double()).to(change.after.dtype)
        h = _digest(target)
        if h == bank.hashes[k]:
            result.pop(k, None)
        else:
            result[k] = Replacement(change.region, bank.hashes[k], target, h)
    return result


def depth_ablations(boundary, bank, seed, current, refs):
    first, last = boundary.frame["first_layer"], boundary.frame["last_layer"]
    bands = {}
    for change in bank.difference(seed, current):
        layer = boundary.physical_layers[change.region.module]
        bands.setdefault((layer - first) * 4 // (last - first + 1), []).append(change.region.id)
    results = []
    for band, keys in sorted(bands.items()):
        reduced = dict(current)
        for k in keys:
            if k in seed:
                reduced[k] = seed[k]
            else:
                reduced.pop(k, None)
        vals = evaluate(boundary, reduced, refs)
        results.append(
            {
                "depth_quarter": band,
                "layers": sorted({boundary.physical_layers[bank.regions[k].module] for k in keys}),
                "removed_regions": keys,
                "first_gap": vals["first_gap"],
                "max_final_drift": vals["max_final_drift"],
            }
        )
    return results


def finalize(boundary, bank, seed, current, rows, config, invoke, details):
    refs = references(boundary, rows)
    original = readings(boundary, refs, positions=True)
    initial = evaluate(boundary, seed, refs, True)
    final = evaluate(boundary, current, refs, True)
    changes = bank.difference(seed, current)
    names = [p.region.id for p in changes]
    verdict = choose_programs(
        invoke, "audit", refs, initial, [("frozen", names, 1.0, final)], config
    )
    audit = {
        "original": original,
        "parent": initial,
        "candidate": final,
        "decision": verdict,
        "opposite_direction": evaluate(boundary, opposite(bank, seed, current), refs),
        "depth_ablations": depth_ablations(boundary, bank, seed, current, refs),
        "changed_elements": sum(
            int(torch.count_nonzero(bank.current(seed, k) != bank.current(current, k)))
            for k in names
        ),
    }
    if verdict["selected"] != "frozen":
        return {"status": "audit_rejected", "audit": audit}
    live = bank.live
    root = live.base_model_digest
    proposal = digest(
        {
            "root": root,
            "start": details["start_digest"],
            "state": bank.state_id(current),
            "audit": verdict,
        }
    )
    patch, undo = bank.package(root, root, {}, current, proposal)
    byte_limit = sum(p.after.numel() * p.after.element_size() for p in current.values())
    audit["apply_receipt"] = live.restore(patch, byte_limit)
    try:
        replay = readings(boundary, refs, positions=True)
        child_hash = state_sha256(live.model, config["fingerprint_chunk_bytes"])
    finally:
        audit["rollback_receipt"] = live.restore(undo, byte_limit)
    if replay != final or readings(boundary, refs, positions=True) != original:
        raise RuntimeError("root-relative campaign replay or rollback changed the readings")
    # Also make a standalone delta a user can apply to the previously materialized child.
    start = details["start_digest"]
    inc, inv = bank.package(start, start, seed, current, proposal)
    receiver = copy(live)
    receiver.base_model_digest = receiver.weight_chain = start
    receiver.revision = 0
    limit = sum(p.after.numel() * p.after.element_size() for p in changes)
    with transaction(list(seed.values())):
        receiver.restore(inc, limit)
        try:
            if state_sha256(live.model, config["fingerprint_chunk_bytes"]) != child_hash:
                raise RuntimeError("incremental replay differs from the cumulative child")
        finally:
            receiver.restore(inv, limit)
        if state_sha256(live.model, config["fingerprint_chunk_bytes"]) != start:
            raise RuntimeError("incremental rollback missed the starting model")
    details.update(
        child_digest=child_hash,
        incremental_patch=inc,
        incremental_inverse=inv,
        regions=[
            {
                "layer": boundary.physical_layers[p.region.module],
                **p.receipt(),
                "changed_elements": int(
                    torch.count_nonzero(bank.current(seed, p.region.id) != p.after)
                ),
            }
            for p in changes
        ],
    )
    audit.update(replay_equal=True, rollback_equal=True, incremental_replay_equal=True)
    return {"status": "eligible", "audit": audit, "patch": patch, "inverse_patch": undo}


def optimize(live, rows, config, emit=None):
    boundary = Boundary(live.model, live.device)
    bank = Weights(live, config)
    groups = {c["id"]: c["group"] for c in rows}
    split = lambda s: [c for c in rows if c["split"] == s]
    decoder_ids = set()
    decoder_calls = 0
    head_calls = 0

    def count_decoder(m, _):
        nonlocal decoder_calls
        decoder_ids.add(id(m))
        decoder_calls += 1

    def forbid_head(*_):
        nonlocal head_calls
        head_calls += 1
        raise RuntimeError("language output head reached during internal optimization")

    settings = config["campaign"]
    with ExitStack() as stack:
        stack.callback(boundary.text.register_forward_pre_hook(count_decoder).remove)
        stack.callback(
            live.model.get_output_embeddings().register_forward_pre_hook(forbid_head).remove
        )
        stack.enter_context(isolate_torch_rng(live.model))
        invoke = stack.enter_context(
            components({schema_id("joint_step_request"): schema_id("joint_step")})
        )
        seed = bank.seed(boundary.allowed)
        current = dict(seed)
        fit, val, guard = (references(boundary, split(s)) for s in ("fit", "validation", "guard"))
        initial_val = evaluate(boundary, seed, val)
        seed_guard = evaluate(boundary, seed, guard)
        guard_reading, val_reading = seed_guard, initial_val
        chain = settings["initial_patch"]["child_chain"]
        records = []
        details = {
            "start_digest": settings["initial_model_digest"],
            "start_patch_id": settings["initial_patch"]["id"],
            "starting_guard": seed_guard,
            "round_budget": config["rounds"],
            "limits": {
                k: v for k, v in settings.items() if k not in ("initial_patch", "recalibrate")
            },
            "study_digest": digest(config),
        }
        first_screen = None
        feedback = []
        for i in range(1, config["rounds"] + 1):
            subset = fit_subset(fit, groups, i - 1)
            if (settings.get("recalibrate") or {}).get("limiting_contexts"):
                candidate, trial, record, screen = develop_depths(
                    boundary,
                    bank,
                    current,
                    subset,
                    val,
                    guard,
                    seed_guard,
                    val_reading,
                    config,
                    invoke,
                    i,
                    feedback,
                )
            elif i == 1 and settings.get("recalibrate"):
                candidate, trial, record, screen = rescale(
                    boundary,
                    bank,
                    current,
                    subset,
                    val,
                    guard,
                    seed_guard,
                    val_reading,
                    config,
                    invoke,
                )
            else:
                candidate, trial, record, screen = develop(
                    boundary,
                    bank,
                    current,
                    subset,
                    val,
                    guard,
                    guard_reading,
                    val_reading,
                    seed_guard,
                    config,
                    invoke,
                    i,
                    feedback,
                )
            if settings.get("adaptive_calibration", False):
                reference = {r.id: r for r in [*guard, *val]}
                pressure = {}
                for arm in record["trials"]:
                    for key in ("validation", "known_guard"):
                        for name, metric in arm.get(key, {}).get("examples", {}).items():
                            if metric["final_drift"] > config["max_final_drift"]:
                                pressure[name] = max(pressure.get(name, 0.0), metric["final_drift"])
                feedback = [
                    reference[n] for n in sorted(pressure, key=pressure.get, reverse=True)[:4]
                ]
            if first_screen is None:
                first_screen = screen
            if candidate is not None:
                gate = references(boundary, split(f"gate-{i}"))
                before = evaluate(boundary, current, gate)
                observed = evaluate(boundary, candidate, gate)
                delta = bank.difference(current, candidate)
                gate_decision = choose_programs(
                    invoke,
                    "audit",
                    gate,
                    before,
                    [(trial["id"], [p.region.id for p in delta], 1.0, observed)],
                    config,
                )
                record["gate"] = {
                    "parent": before,
                    "child": observed,
                    "decision": gate_decision,
                }
                if gate_decision["selected"] == trial["id"]:
                    program, inverse = bank.package(
                        live.base_model_digest,
                        chain,
                        current,
                        candidate,
                        digest(
                            {
                                "trial": trial["state"],
                                "parent": chain,
                                "gate": gate_decision,
                            }
                        ),
                    )
                    current = candidate
                    chain = program["child_chain"]
                    record.update(
                        selected=trial["id"],
                        checkpoint={"patch": program, "inverse": inverse},
                        active_regions=len(current),
                    )
                    if settings.get("adaptive_calibration", False):
                        cumulative, cumulative_undo = bank.package(
                            live.base_model_digest,
                            live.base_model_digest,
                            {},
                            current,
                            program["proposal"],
                        )
                        with transaction(list(current.values())):
                            fingerprint = state_sha256(
                                live.model, config["fingerprint_chunk_bytes"]
                            )
                        record["checkpoint"].update(
                            cumulative=cumulative,
                            cumulative_inverse=cumulative_undo,
                            model_digest=fingerprint,
                        )
                    val_reading = trial["validation"]
                    guard_reading = trial["known_guard"]
            records.append(record)
            if emit:
                emit(i, record)
        result = {
            "model": live.spec,
            "frame": boundary.frame,
            "base_digest": live.base_model_digest,
            "reference": "fixed original final loop exit, all positions; parent is the verified starting child",
            "contexts": rows,
            "screen": first_screen,
            "initial_validation": initial_val,
            "rounds": records,
            "campaign": details,
            "status": "no_candidate",
            "patch": None,
            "inverse_patch": None,
            "audit": None,
        }
        if bank.difference(seed, current):
            result.update(
                finalize(
                    boundary,
                    bank,
                    seed,
                    current,
                    split("audit"),
                    config,
                    invoke,
                    details,
                )
            )
        restored = state_sha256(live.model, config["fingerprint_chunk_bytes"])
        if (
            restored != live.base_model_digest
            or len(decoder_ids) != 1
            or decoder_calls != boundary.forwards
        ):
            raise RuntimeError("unexpected model mutation or decoder identity")
        result.update(
            final_model_digest=restored,
            forwards=boundary.forwards,
            backwards=boundary.backwards,
            one_model_instance=len(decoder_ids) == 1,
            emitted_tokens=live.position,
            output_head_calls=head_calls,
            final_revision=live.revision,
        )
    return result
