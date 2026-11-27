"""Estimate a feasible local correction from measured final-state weight derivatives."""

from collections import defaultdict
import torch

from .cooperative_regions import resolve_rectangles
from .loop_internal import gradients, readings
from .loop_weight_edit import propose
from .research_regions import screen_objectives


def repair_regions(boundary, bank, current, protect, config):
    occupied = {v.region.parameter for v in current.values()}
    first, last = boundary.frame["first_layer"], boundary.frame["last_layer"]

    def loss(ids, ref):
        return ref.distance(boundary.states(ids, boundary.frame["visits"])[-1]) / len(protect)

    ranked, screen = screen_objectives(
        boundary.model,
        {r.ids: r for r in protect},
        loss,
        config["max_elements"],
        boundary.counted,
        boundary.allowed,
    )
    bands = defaultdict(list)
    for item in ranked:
        path = item["region"]["parameter"]
        if path in occupied:
            continue
        tiles = [item, *item["alternatives"]]

        def suitable(tile):
            b = tile["region"]
            h = b["rows"][1] - b["rows"][0]
            w = b["cols"][1] - b["cols"][0]
            return max(h, w) <= 8 * min(h, w)

        choice = next((t for t in tiles if suitable(t)), None)
        if choice is None:
            continue
        layer = boundary.physical_layers[bank.by_module[path.rpartition(".")[0]]]
        bands[(layer - first) * 4 // (last - first + 1)].append(
            (choice["bound"], path, choice["region"])
        )
    count = min(config["shortlist"], config["campaign"]["max_regions"] - len(current))
    # Cover each quarter before taking a second tile from any quarter.
    queues = [sorted(items, key=lambda e: (-e[0], e[1])) for _, items in sorted(bands.items())]
    selected = []
    while len(selected) < count and any(queues):
        for q in queues:
            if q and len(selected) < count:
                _, path, b = q.pop(0)
                selected.append(
                    dict(
                        b, id=f"{path}@{b['rows'][0]}-{b['rows'][1]},{b['cols'][0]}-{b['cols'][1]}"
                    )
                )
    if not selected:
        return {}, screen
    regions = resolve_rectangles(boundary.model, selected, config["max_elements"] * len(selected))
    for r in regions.values():
        bank.remember(r)
    return regions, screen


def repair_basis(boundary, bank, anchor, fit, protect, config, invoke):
    baseline = readings(boundary, protect)
    priority = sorted(protect, key=lambda r: -baseline["examples"][r.id]["final_drift"])
    regions, screen = repair_regions(
        boundary, bank, anchor, priority[: min(6, len(priority))], config
    )
    basis = []
    meta = dict(
        screened_affines=screen["eligible_affines"],
        source_ids=[r.id for r in priority],
        new_regions=[],
    )
    if regions:
        keys = list(regions)
        norms = {k: bank.original[k].double().norm().clamp_min(1e-20) for k in keys}
        sizes = [regions[k].view.numel() for k in keys]

        def pack(g):
            return torch.cat([(g[k].double() * norms[k]).flatten() for k in keys])

        goal = pack(gradients(boundary, fit, regions))
        raw = torch.stack(
            [pack(gradients(boundary, [r], regions, final_exit=True)) for r in priority]
        )
        row_norm = raw.norm(dim=1)
        good = row_norm > 0
        controls = raw[good] / row_norm[good, None]
        projected = goal
        if len(controls):
            gram = controls @ controls.T
            vals, vecs = torch.linalg.eigh((gram + gram.T) * 0.5)
            keep = vals > vals[-1] * 1e-9
            retained = vecs[:, keep]

            def solve(v):
                return retained @ ((retained.T @ v) / vals[keep])

            projected = goal - controls.T @ solve(controls @ goal)
            drift = goal.new_tensor([baseline["examples"][r.id]["final_drift"] for r in priority])
            desired = config["max_final_drift"] * config["campaign"]["design_drift_fraction"]
            excess = (drift[good] - desired).clamp_min(0) / row_norm[good]
            correction = controls.T @ solve(excess)
            meta.update(
                protection_rank=int(keep.sum()),
                projected_gradient_fraction=float(projected.norm() / goal.norm().clamp_min(1e-20)),
                max_retained_guard_projection=float(
                    (retained.T @ (controls @ projected)).abs().max() / goal.norm().clamp_min(1e-20)
                ),
            )
        depths = {k: boundary.physical_layers[regions[k].module] for k in keys}
        first, last = boundary.frame["first_layer"], boundary.frame["last_layer"]

        def offer(name, vector, scope):
            parts = dict(zip(keys, vector.split(sizes), strict=True))
            longest = max((parts[k].norm().item() for k in scope), default=0.0)
            if longest <= 0:
                return
            touches = []
            for k in scope:
                g = parts[k].reshape(regions[k].view.shape)
                frac = 0.65 * g.norm().item() / longest
                result = propose(invoke, regions[k], g, bank.original[k], config, frac)
                if result is not None:
                    touches.append(result[0])
            if touches:
                basis.append(
                    dict(
                        id=name,
                        regions=[t.region.id for t in touches],
                        probes=touches,
                        delta={
                            t.region.id: t.after.float() - t.region.view.detach().float()
                            for t in touches
                        },
                    )
                )

        for band in range(4):
            offer(
                f"projected_goal_{band}",
                projected,
                [k for k in keys if (depths[k] - first) * 4 // (last - first + 1) == band],
            )
        if len(controls):
            offer("final_drift_correction", correction, keys)
            for i in range(min(3, len(controls))):
                offer(f"final_gradient_{i}", controls[i], keys)
        meta["new_regions"] = [{"layer": depths[k], **regions[k].descriptor()} for k in keys]
    rev = bank.difference(anchor, {})
    if rev:
        basis.append(
            dict(
                id="return_to_original",
                regions=[r.region.id for r in rev],
                probes=rev,
                delta={r.region.id: r.after.float() - r.region.view.detach().float() for r in rev},
            )
        )
    if not basis:
        raise ValueError("no writable physical correction at the measured state")
    return basis, meta
