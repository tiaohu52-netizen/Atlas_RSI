"""Factor the effects of retained streams and a cached recurrent kernel at identical weights and tokens."""

import hashlib
from collections import Counter
from contextlib import ExitStack, nullcontext

import torch

from .contract.generated import schema_id
from .loop_delta_kernel import accelerated_delta, provider_delta
from .loop_handoff_core import StreamHandoff, handoff
from .loop_handoff_install import CarryStreams
from .loop_layout import FixedLoopPlans
from .loop_program import provider_scope
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


def rotate(arms, i):
    n = len(arms)
    pattern = [0]
    for j in range(1, (n + 1) // 2):
        pattern.extend((j, n - j))
    if n % 2 == 0:
        pattern.append(n // 2)
    order = [arms[(v + i // 2) % n] for v in pattern]
    return list(reversed(order)) if i % 2 else order


@torch.no_grad()
def timing(worker, raw, cases, protocol, search, recurrence, emit=None):
    recipe = search["selection"]["recipe"]
    on_default = protocol.get("default_execution_only", False)
    if recipe["parent_digest"] != raw["weight_digest"]:
        raise ValueError("handoff timing requires measurements of this parent")
    fast = None
    if not on_default:
        if (
            recurrence is None
            or recurrence["baseline"]["digest"] != raw["weight_digest"]
            or recurrence["baseline"].get("program_id") != raw.get("program_id")
        ):
            raise ValueError(
                "factorial timing needs the recurrence measured on this parent program"
            )
        if recurrence["selection"]["accepted"]:
            fast = recurrence["selection"]["recipe"]
    take, primer = timing_panel(cases, protocol)
    modes = {"parent": (2, False, False), "handoff": (2, True, False)}
    if fast:
        modes.update(parent_fast=(2, False, True), handoff_fast=(2, True, True))
    if protocol.get("include_single_pass"):
        modes.update(parent_one=(1, False, False), child_one=(1, True, bool(fast)))
    loaded = worker.load(raw["model"])
    try:
        model = loaded.model
        plans = FixedLoopPlans(model)
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("unexpected Handoff timing weights")
        op = (
            CarryStreams()
            if recipe["coefficients"] == [1.0, 0.0, 0.0]
            else StreamHandoff(plans.text.embed_tokens.weight, recipe["coefficients"])
        )
        counts = Counter()
        transfers = Counter()
        kernel_calls = Counter()
        rows = []
        control = {}
        active = "primer"

        def count(module, args):
            counts[active] += 1

        with ExitStack() as scope:
            prior = scope.enter_context(provider_scope(plans))
            prior_id = prior.id if prior else None
            if recipe.get("parent_program_id") != prior_id or raw.get("program_id") != prior_id:
                raise ValueError("parent handoff differs from timing registration")
            inherited = (
                hasattr(model, "_atlas_cached_delta")
                if on_default
                else scope.enter_context(provider_delta(model))
            )
            scope.callback(plans.text.register_forward_pre_hook(count).remove)
            for i, c in enumerate([primer, *take]):
                w, s = (1, 2) if i == 0 else (protocol["decode_warmup"], protocol["decode_steps"])
                order = rotate(list(modes), max(0, i - 1))
                row = {k: c[k] for k in ("id", "unit", "panel", "group")}
                hashes = {}
                for active in order:
                    visits, h, k = modes[active]
                    selected = op if h else prior.module if prior else None
                    with (
                        plans.plan(visits),
                        (
                            handoff(plans.text, plans.first, plans.last, selected)
                            if selected is not None
                            else nullcontext()
                        ) as edge,
                        (
                            accelerated_delta(model, plans, fast, check=(i == 0))
                            if k
                            else nullcontext()
                        ) as ev,
                    ):
                        metric, vector = cached_replay(model, worker.device, c, w, s)
                    if edge:
                        transfers[active] += edge["transfers"]
                    if ev:
                        kernel_calls.update(ev["calls"])
                        if i == 0:
                            control[active] = ev
                            if not (ev["equal_state"] and ev["equal_output"]):
                                raise RuntimeError(
                                    "recurrent kernel altered the selected program's FP32 state"
                                )
                    row[active] = metric
                    hashes[active] = hashlib.sha256(vector.view(torch.uint8).numpy()).hexdigest()
                if fast and any(hashes[n] != hashes[n + "_fast"] for n in ("parent", "handoff")):
                    raise RuntimeError("cached kernel changed the paired full logits")
                if "child_one" in hashes and hashes["child_one"] != hashes["parent_one"]:
                    raise RuntimeError(
                        "one-pass cached output changed after programming the second pass"
                    )
                if i:
                    rows.append(dict(row, full_logit_sha256=hashes, order=order))
                    if emit:
                        emit(i, dict(id=c["id"], source_units=i, positions=s))
        comparisons = [("parent", "handoff")]
        if fast:
            comparisons.extend(
                [
                    ("parent", "parent_fast"),
                    ("handoff", "handoff_fast"),
                    ("parent_fast", "handoff_fast"),
                    ("parent", "handoff_fast"),
                ]
            )
        if "child_one" in modes:
            comparisons.extend(
                [("parent_one", "child_one"), ("child_one", "handoff_fast" if fast else "handoff")]
            )
        speeds = {
            f"{b} vs {a}": speed_summary(
                [dict(r, reference=r[a], optimized=r[b]) for r in rows], protocol
            )
            for a, b in comparisons
        }
        return dict(
            schema=schema_id("loop_efficiency"),
            action="handoff_speed",
            model=raw["model"],
            baseline=dict(
                digest=raw["weight_digest"],
                program_id=prior_id,
                inherited_recurrence=inherited,
                default_execution=loaded.meta.get("loop_execution", {"status": "provider"}),
            ),
            protocol=protocol,
            evidence=dict(pairs=rows, contrasts=speeds, child_kernel_control=control),
            selection=dict(recipe_id=recipe["id"], recurrence=fast),
            resources=dict(
                windows=len(rows),
                decoder_forwards=sum(counts.values()),
                by_arm=dict(counts),
                transfers=dict(transfers),
                recurrent_kernel_calls=dict(kernel_calls),
                emitted_tokens=0,
                root_forwards=0,
            ),
            provenance=dict(
                manifest_sha256=raw["reference_corpus"]["sha256"],
                device=torch.cuda.get_device_name(worker.device),
            ),
        )
    finally:
        worker.unload(raw["model"])
