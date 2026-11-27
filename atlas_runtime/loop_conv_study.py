"""Select a cached conv update using its actual outputs, cache windows, logits and wall time."""

import hashlib
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch
import triton

from .contract.generated import schema_id
from .loop_conv_kernel import accelerated_conv, conv_recipe, provider_conv
from .loop_graph_profile import suspend_graph
from .loop_layout import FixedLoopPlans
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


@torch.no_grad()
def study(worker, raw, cases, protocol, profile, emit=None):
    if (
        profile["action"] != "decode_profile"
        or profile["baseline"]["digest"] != raw["weight_digest"]
        or profile["baseline"].get("program_id") != raw.get("program_id")
    ):
        raise ValueError("conv study requires a profile of these resident weights")
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        model = loaded.model
        plans = FixedLoopPlans(model)
        if getattr(plans.text, "_atlas_handoff_program_id", None) != raw.get("program_id"):
            raise ValueError("profile and loaded conv study program differ")
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("wrong conv study model")
        selected, _ = timing_panel(cases, protocol)
        used = {c["id"] for c in selected}
        cal = {}
        for c in cases:
            if (
                c["id"] not in used
                and len(c["target_ids"]) >= 4
                and len(c["prefix_ids"]) <= protocol["maximum_prefix_tokens"]
            ):
                cal.setdefault((c["panel"], c["group"]), c)
        if len(cal) != (len({(c["panel"], c["group"]) for c in cases})):
            raise ValueError("missing a conv-calibration source")
        recipes = {m: dict(conv_recipe(plans), mode=m) for m in protocol["modes"]}
        controls = []
        counts = Counter()
        totals = Counter()
        rows = []
        active = "provider"

        def counted(module, args):
            counts[active] += 1

        with ExitStack() as scope:
            inherited = scope.enter_context(provider_conv(model, plans))
            # A mounted CUDA graph replays the captured reference conv kernels and
            # never invokes the eager forward, so suspend it while the binding
            # swaps the conv update on the resident modules.
            suspended = scope.enter_context(suspend_graph(loaded))
            scope.enter_context(plans.plan(protocol["loop_count"]))
            scope.callback(plans.text.register_forward_pre_hook(counted).remove)
            feasible = set(recipes)
            for c in cal.values():
                active = "provider"
                _, original = cached_replay(model, worker.device, c, 1, 2)
                for mode in list(recipes):
                    if mode not in feasible:
                        continue
                    active = mode
                    with accelerated_conv(model, plans, recipes[mode], check=True) as evidence:
                        _, new = cached_replay(model, worker.device, c, 1, 2)
                    good = (
                        evidence["equal_output"]
                        and evidence["equal_state"]
                        and torch.equal(original, new)
                        and evidence["calls"]["accelerated"] > 0
                        and not evidence["calls"]["fallback"]
                    )
                    controls.append(
                        dict(
                            id=c["id"],
                            panel=c["panel"],
                            group=c["group"],
                            mode=mode,
                            exact_logits=torch.equal(original, new),
                            max_logit_error=float((original - new).abs().amax()),
                            **evidence,
                        )
                    )
                    totals.update(evidence["calls"])
                    if not good:
                        feasible.remove(mode)
                if emit:
                    emit(
                        len(controls),
                        dict(id=c["id"], feasible=sorted(feasible), source_units=len(cal)),
                    )
            names = ["provider", *sorted(feasible)]
            for i, c in enumerate(selected if feasible else ()):
                shift = (i // 2) % len(names)
                order = names[shift:] + names[:shift]
                if i % 2:
                    order.reverse()
                row = {k: c[k] for k in ("id", "unit", "panel", "group")}
                row["order"] = order
                hashes = {}
                for active in order:
                    ctx = (
                        nullcontext()
                        if active == "provider"
                        else accelerated_conv(model, plans, recipes[active])
                    )
                    with ctx as ev:
                        met, out = cached_replay(
                            model,
                            worker.device,
                            c,
                            protocol["decode_warmup"],
                            protocol["decode_steps"],
                        )
                    if ev:
                        totals.update(ev["calls"])
                    hashes[active] = hashlib.sha256(out.view(torch.uint8).numpy()).hexdigest()
                    row[active] = met
                row["full_logit_sha256"] = hashes
                rows.append(row)
                if emit:
                    emit(i + 1, dict(id=c["id"], source_units=i + 1, mode_count=len(names)))
        alternatives = {}
        for mode in sorted(feasible):
            pairs = [dict(r, reference=r["provider"], optimized=r[mode]) for r in rows]
            speed = speed_summary(pairs, protocol)
            exact = all(
                r["full_logit_sha256"][mode] == r["full_logit_sha256"]["provider"] for r in rows
            )
            alternatives[mode] = dict(
                speed=speed,
                exact_logits=exact,
                accepted=exact and speed["paired_ci"] is not None and speed["paired_ci"][0] > 1,
            )
        valid = [k for k, v in alternatives.items() if v["accepted"]]
        winner = (
            max(valid, key=lambda k: alternatives[k]["speed"]["geometric_decode_speedup"])
            if valid
            else None
        )
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise RuntimeError("conv trial changed weights")
        hw = torch.cuda.get_device_properties(worker.device)
        return dict(
            schema=schema_id("loop_efficiency"),
            action="cached_conv",
            model=spec,
            baseline=dict(
                digest=raw["weight_digest"],
                inherited_conv=bool(inherited),
                program_id=getattr(plans.text, "_atlas_handoff_program_id", None),
            ),
            protocol=protocol,
            evidence=dict(
                graph_suspended=bool(suspended),
                calibration=controls,
                pairs=rows,
                alternatives=alternatives,
                profile_ms_per_token=profile["evidence"]["groups"]["linear_attention"][
                    "milliseconds_per_token"
                ],
            ),
            selection=dict(
                accepted=bool(winner), name=winner, recipe=recipes[winner] if winner else None
            ),
            resources=dict(
                windows=len(cal) + len(rows),
                decoder_forwards=sum(counts.values()),
                by_arm=dict(counts),
                operator_calls=dict(totals),
                root_forwards=0,
                emitted_tokens=0,
            ),
            provenance=dict(
                device=hw.name,
                capability=[hw.major, hw.minor],
                torch_version=str(torch.__version__),
                triton_version=triton.__version__,
                provider_sha256=hashlib.sha256(
                    Path(plans.provider.__file__).read_bytes()
                ).hexdigest(),
                conv_implementation_sha256=hashlib.sha256(
                    Path(__file__).with_name("cuda_conv_update.py").read_bytes()
                ).hexdigest(),
                manifest_sha256=raw["reference_corpus"]["sha256"],
            ),
        )
    finally:
        worker.unload(spec)
