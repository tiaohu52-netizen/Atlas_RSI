"""Identify a useful second-pass boundary intervention from measured external losses."""

import hashlib
import math
from collections import defaultdict
from contextlib import ExitStack
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .loop_channels import partitions
from .loop_handoff_checkpoint import portable_core
from .loop_handoff_readout import HandoffReadout
from .loop_reference import target_loss
from .loop_reference_stats import summarize
from .model_identity import state_sha256


def panel_losses(rows):
    strata = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rows:
        for name, score in r["scores"].items():
            strata[name][r["panel"]][r["group"]].append(score["mean_nll_nats"])
    return {
        name: {
            p: math.fsum(math.fsum(v) / len(v) for v in groups.values()) / len(groups)
            for p, groups in ps.items()
        }
        for name, ps in strata.items()
    }


def round_values(values):
    return torch.tensor(list(values), dtype=torch.bfloat16).float().tolist()


def stencil(step, center=None):
    basis = np.eye(3)
    center = np.zeros(3) if center is None else np.asarray(center)
    programs = {"parent": round_values(center), "carry_streams": [1.0, 0.0, 0.0]}
    if center.any():
        programs["provider"] = [0.0, 0.0, 0.0]
    for i in range(3):
        for sign, label in ((1, "plus"), (-1, "minus")):
            programs[f"{label}{i}"] = round_values(center + sign * step * basis[i])
    for i, j in combinations(range(3), 2):
        for sign, label in ((1, "plus"), (-1, "minus")):
            programs[f"{label}{i}{j}"] = round_values(center + sign * step * (basis[i] + basis[j]))
    return programs


def quadratic(means, panel):
    base = means["parent"][panel]
    g = np.empty(3)
    h = np.empty((3, 3))
    for i in range(3):
        a, b = means[f"plus{i}"][panel], means[f"minus{i}"][panel]
        g[i] = (a - b) / 2
        h[i, i] = a + b - 2 * base
    for i, j in combinations(range(3), 2):
        a, b = means[f"plus{i}{j}"][panel], means[f"minus{i}{j}"][panel]
        h[i, j] = h[j, i] = (a + b - 2 * base - h[i, i] - h[j, j]) * 0.5
    return g, h


def excess(values, baseline):
    return max(values[k] - baseline[k] for k in baseline)


def propose(means, grid, step, protocol):
    panels = sorted(means["parent"])
    models = {p: quadratic(means, p) for p in panels}
    pool = {}
    measured = {}
    center = np.asarray(grid["parent"])

    def add(values, existing=None):
        v = tuple(
            round_values(
                np.clip(
                    values,
                    -np.array(protocol["coefficient_limits"]),
                    protocol["coefficient_limits"],
                )
            )
        )
        x = (np.array(v) - center) / step
        model = {p: float(g @ x + 0.5 * x @ h @ x) for p, (g, h) in models.items()}
        pool[v] = model
        if existing:
            measured.setdefault(v, existing)

    for name, values in grid.items():
        add(values, name)
    mixes = [np.ones(len(panels)) / len(panels), *np.eye(len(panels))]
    for weights in mixes:
        g = sum(w * models[p][0] for w, p in zip(weights, panels, strict=True))
        h = sum(w * models[p][1] for w, p in zip(weights, panels, strict=True))
        eig, vec = np.linalg.eigh(h)
        floor = max(np.linalg.norm(g), max(abs(eig)), 1e-9) * protocol["curvature_floor"]
        direction = -(vec @ ((vec.T @ g) / np.maximum(eig, floor)))
        for axis in (direction, -g):
            length = np.linalg.norm(axis)
            if length:
                for radius in protocol["trust_radii"]:
                    add(center + step * axis * (radius / length))

    def rank(key):
        n = measured.get(key)
        return excess(means[n], means["parent"]) if n else max(pool[key].values())

    best_grid = min(grid, key=lambda n: excess(means[n], means["parent"]))
    controls = ["parent", "carry_streams"]
    if "provider" in grid:
        controls.append("provider")
    take = [tuple(grid[n]) for n in [*controls, best_grid]]
    for v in sorted(pool, key=lambda k: (rank(k), k)):
        if v not in take and len(set(take)) < protocol["selection_candidates"]:
            take.append(v)
    selected = {}
    for v in dict.fromkeys(take):
        name = measured.get(v, f"solve_{len(selected)}")
        selected[name] = list(v)
    return selected, {
        p: {"gradient": g.tolist(), "hessian": h.tolist()} for p, (g, h) in models.items()
    }


@torch.no_grad()
def search(worker, raw, cases, protocol, emit=None):
    fit, selection = partitions(cases, protocol)
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        if state_sha256(loaded.model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("handoff search requires the declared materialized parent")
        with ExitStack() as scope:
            engine = HandoffReadout(loaded.model, worker.device, raw, scope)
            if raw.get("program_id") != engine.initial_program_id:
                raise ValueError("requested search differs from the loaded parent program")
            for c in [*fit, *selection]:
                engine.capture(c)
            features = {c["id"]: engine.stored[c["id"]].features() for c in fit}
            spread, innovation = np.median(list(features.values()), axis=0)
            step = np.minimum(
                protocol["stencil_limits"],
                protocol["relative_perturbation"] / np.maximum([spread, spread, innovation], 1e-12),
            )
            step = np.asarray(round_values(step))
            grid = stencil(step, engine.center)
            engine.check(fit)
            fit_rows = engine.panel(fit, grid, emit)
            fit_means = panel_losses(fit_rows)
            trials, models = propose(fit_means, grid, step, protocol)
            rows = engine.panel(selection, trials, emit)
            means = panel_losses(rows)
            choice = min(
                trials, key=lambda n: (excess(means[n], means["parent"]), sum(means[n].values()))
            )
            op = engine.operator(trials[choice])
            parent_op = engine.operator(engine.center) if any(engine.center) else None
            mismatches = []
            for c, r in zip(selection, rows, strict=True):
                for name, operator in dict(
                    parent=parent_op, **({choice: op} if choice != "parent" else {})
                ).items():
                    logits = engine.ordinary(c, operator)
                    actual = target_loss(logits, c["target_ids"], raw["position_chunk"])[
                        "sum_nll_nats"
                    ]
                    if actual != r["scores"][name]["sum_nll_nats"]:
                        mismatches.append((c["id"], name))
            if mismatches:
                engine.official_only = True
                rows = engine.panel(selection, trials, emit)
                means = panel_losses(rows)
                choice = min(
                    trials,
                    key=lambda n: (excess(means[n], means["parent"]), sum(means[n].values())),
                )
            reads = engine.resource_counts()
            recipe = dict(
                format="atlas.stream_handoff/1",
                parent_digest=raw["weight_digest"],
                first_layer=engine.first,
                last_layer=engine.last,
                coefficients=trials[choice],
                provider_sha256=hashlib.sha256(
                    Path(engine.provider.__file__).read_bytes()
                ).hexdigest(),
                core_sha256=hashlib.sha256(
                    Path(__file__).with_name("loop_handoff_core.py").read_bytes()
                ).hexdigest(),
            )
            decision = excess(means[choice], means["parent"]) < 0
            if engine.initial_program_id is not None:
                recipe["parent_program_id"] = engine.initial_program_id
            portable_digest = hashlib.sha256(portable_core().encode("utf8")).hexdigest()
            if engine.initial_program_id is not None or protocol.get("bind_portable_source"):
                recipe["portable_source_sha256"] = portable_digest
            contrasts = (
                summarize(
                    rows,
                    dict(raw["protocol"], reference_version="parent", candidate_version=choice),
                )
                if choice != "parent"
                else {}
            )
        if state_sha256(loaded.model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise RuntimeError("handoff search mutated parent")
        return dict(
            schema=schema_id("loop_efficiency"),
            action="handoff_search",
            model=spec,
            baseline=dict(digest=raw["weight_digest"]),
            protocol=protocol,
            evidence=dict(
                calibration_units=[c["id"] for c in fit],
                fit_rows=fit_rows,
                fit_means=fit_means,
                relative_feature_rms=features,
                stencil_step=step.tolist(),
                quadratics=models,
                fit_programs=grid,
                selection_units=rows,
                alternatives=trials,
                selection_means=means,
                selection_contrasts=contrasts,
                matched_logits=engine.matches,
                ordinary_mismatches=mismatches,
                ordinary_only=engine.official_only,
            ),
            selection=dict(accepted=decision, name=choice, recipe=dict(recipe, id=digest(recipe))),
            resources=dict(
                windows=len(fit) + len(selection),
                by_phase=reads,
                # resource_counts() 按 phase 切片：某 phase 没记这个事件就不贡献，
                # 而不是给它补一个 0 计数值。
                decoder_forwards=sum(v["decoder_forwards"] for v in reads.values()
                                     if "decoder_forwards" in v),
                root_forwards=0,
                emitted_tokens=0,
                output_head_calls=sum(v["output_head_calls"] for v in reads.values()
                                      if "output_head_calls" in v),
            ),
            provenance=dict(
                portable_source_sha256=portable_digest,
                manifest_sha256=raw["reference_corpus"]["sha256"],
                fit_positions=sum(len(c["target_ids"]) for c in fit),
                selection_positions=sum(len(c["target_ids"]) for c in selection),
            ),
        )
    finally:
        worker.unload(spec)
