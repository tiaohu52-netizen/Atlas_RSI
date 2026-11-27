"""Measure the local multi-region response; model forwards are the only source of sensitivities."""

from __future__ import annotations

import torch
from .cooperative_regions import resolve_rectangles, transaction
from .contract.generated import schema_id
from .loop_internal import gradients, locate
from .loop_weight_edit import propose


def shortlist(boundary, bank, state, fit, config):
    ranked, screen = locate(boundary, fit, config["max_elements"])
    first, last = boundary.frame["first_layer"], boundary.frame["last_layer"]
    occupied = {p.region.parameter: p.region for p in state.values()}
    used_layers = {boundary.physical_layers[r.module] for r in occupied.values()}
    count = config["shortlist"]
    bins = min(count, last - first + 1)
    queues = [[] for _ in range(bins)]
    for item in ranked:
        spec = item["region"]
        owner = bank.by_module[spec["parameter"].rpartition(".")[0]]
        layer = boundary.physical_layers[owner]
        slot = (layer - first) * bins // (last - first + 1)
        queues[slot].append(
            (layer in used_layers, spec["parameter"] in occupied, -item["bound"], layer, spec)
        )
    for q in queues:
        q.sort(key=lambda t: t[:3])
    selected = []
    remaining = config["campaign"]["max_regions"] - len(state)
    while len(selected) < count and any(queues):
        for q in queues:
            if not q or len(selected) >= count:
                continue
            _, _, _, layer, spec = q.pop(0)
            path = spec["parameter"]
            if path in occupied:
                r = occupied[path]
            else:
                if remaining <= 0:
                    continue
                remaining -= 1
                # Previously rejected rectangles on this tensor need not fix its future coordinates.
                spec = dict(
                    spec,
                    id=f"{path}@{spec['rows'][0]}-{spec['rows'][1]},{spec['cols'][0]}-{spec['cols'][1]}",
                )
                r = resolve_rectangles(bank.live.model, [spec], config["max_elements"])[spec["id"]]
                bank.remember(r)
            selected.append(r)
    return {r.id: r for r in selected}, screen


def make_basis(boundary, bank, current, fit, config, invoke, drift_refs=()):
    regions, screen = shortlist(boundary, bank, current, fit, config)
    gs = gradients(boundary, fit, regions) if regions else {}
    basis = []
    for key, region in regions.items():
        offered = propose(invoke, region, gs[key], bank.original[key], config, 0.4)
        if offered is None:
            continue
        patch, scale, info = offered
        basis.append(
            {
                "id": key,
                "probes": [patch],
                "delta": {key: patch.after.float() - region.view.detach().float()},
                "source": {
                    "region": region.descriptor(),
                    "layer": boundary.physical_layers[region.module],
                    "step": scale,
                    "probe": patch.receipt(),
                    **info,
                },
            }
        )
    if regions and drift_refs:
        final_grad = gradients(boundary, drift_refs, regions, final_exit=True)
        corrections = []
        for key, region in regions.items():
            result = propose(
                invoke,
                region,
                final_grad[key],
                bank.original[key],
                config,
                0.4 / len(regions) ** 0.5,
            )
            if result is not None:
                corrections.append(result[0])
        if corrections:
            basis.append(
                {
                    "id": "final_state_descent",
                    "probes": corrections,
                    "delta": {
                        p.region.id: p.after.float() - p.region.view.detach().float()
                        for p in corrections
                    },
                    "source": {
                        "regions": [p.region.id for p in corrections],
                        "meaning": "measured final-state drift gradient",
                        "context_ids": [r.id for r in drift_refs],
                    },
                }
            )
    if current:
        revert = bank.difference(current, {})
        basis.append(
            {
                "id": "return_to_original",
                "probes": revert,
                "delta": {
                    p.region.id: p.after.float() - p.region.view.detach().float() for p in revert
                },
                "source": {
                    "regions": [p.region.id for p in revert],
                    "meaning": "observed reversion of current edits",
                },
            }
        )
    return basis, screen


@torch.no_grad()
def system(boundary, fit, protect, basis, config):
    goal = None
    guards = []
    for target_group, refs in ((True, fit), (False, protect)):
        for ref in refs:
            states = boundary.states(ref.ids, boundary.frame["visits"])
            early, final = states[0].float(), states[-1].float()
            left = [early - ref.teacher] if target_group else []
            right = [final - ref.teacher]
            for term in basis:
                with transaction(term["probes"]):
                    observed = boundary.states(ref.ids, boundary.frame["visits"])
                if target_group:
                    left.append(observed[0].float() - early)
                right.append(observed[-1].float() - final)

            def gram(vectors):
                mat = torch.stack(vectors).reshape(len(vectors), -1).double()
                g = (mat @ mat.T) / ref.gap.double()
                return (g + g.T) * 0.5

            if target_group:
                g = gram(left)
                goal = g if goal is None else goal + g
            guards.append(gram(right).cpu().tolist())
    return {
        "schema": schema_id("joint_step_request"),
        "basis": [b["id"] for b in basis],
        "objective": (goal / len(fit)).cpu().tolist(),
        "guards": guards,
        "drift_limit": config["max_final_drift"] * config["campaign"]["design_drift_fraction"],
        "relative_ridge": 1e-3,
        "sweeps": config["campaign"]["dual_sweeps"],
    }
