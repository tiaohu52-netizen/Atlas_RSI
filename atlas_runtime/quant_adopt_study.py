"""Adopt certified int8 weight expressions: measured quality, traffic and resident bytes."""

import hashlib
import math
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path

import torch

from .contract.generated import schema_id
from .group_quant import deployment_group
from .loop_graph_profile import suspend_graph
from .loop_layout import loop_plans
from .loop_quant_kernel import absorb, bound_forward, resolve, restore
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


@contextmanager
def quantized_modules(modules, group=1):
    """Absorb the declared linear modules and bind the fused forwards; restore on exit."""
    if not modules:
        raise ValueError("quantization trial matched no modules")
    device = modules[0].weight.device
    before = torch.cuda.memory_allocated(device) if device.type == "cuda" else None
    freed = 0
    output_rows = 0
    with ExitStack() as scope:
        for module in modules:
            width = group[module] if isinstance(group, dict) else group
            bytes_freed, rows = absorb(module, group=width)
            scope.callback(restore, module)
            if "forward" in vars(module):
                scope.callback(setattr, module, "forward", module.forward)
            else:
                scope.callback(module.__dict__.pop, "forward", None)
            module.forward = bound_forward(module)
            freed += bytes_freed
            output_rows += rows
        yield dict(
            freed_bytes=before - torch.cuda.memory_allocated(device) if before is not None else None,
            declared_bytes=freed,
            modules=len(modules),
            output_rows=output_rows,
        )


@torch.no_grad()
def study(worker, raw, cases, protocol, emit=None):
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        model = loaded.model
        plans = loop_plans(model)
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("wrong quant adoption model")
        selected, _ = timing_panel(cases, protocol)
        device = worker.device
        warmup = protocol["decode_warmup"]

        def replay(case):
            return cached_replay(
                model, device, case, protocol["decode_warmup"], protocol["decode_steps"]
            )

        reference = []
        kept = {}
        with ExitStack() as suspend_scope:
            suspend_scope.enter_context(suspend_graph(loaded))
            suspend_scope.enter_context(plans.plan(protocol["loop_count"]))
            for case in selected:
                met, matrix = replay(case)
                kept[case["id"]] = matrix
                reference.append(
                    dict(
                        id=case["id"],
                        panel=case["panel"],
                        group=case["group"],
                        scored_positions=matrix.shape[0],
                        nll_nats=met["mean_reference_nll_nats"],
                        logits_sha256=hashlib.sha256(
                            matrix.contiguous().view(torch.uint8).numpy()
                        ).hexdigest(),
                        arm=dict(met),
                    )
                )
                if emit:
                    emit(len(reference), dict(id=case["id"], source_units=len(selected)))
        groups_resolved = resolve(model, plans, protocol["groups"])
        paths = {module: name for name, module in model.named_modules()}
        draws = protocol["bootstrap_draws"]
        rng = random.Random(protocol["bootstrap_seed"])

        def paired_ci(deltas):
            n = len(deltas)
            means = []
            for _ in range(draws):
                sample = [deltas[rng.randrange(n)] for _ in range(n)]
                means.append(math.fsum(sample) / n)
            means.sort()
            low = max(0, int(math.floor(0.5 * ((1 - protocol["confidence"]) * draws))))
            return [means[low], means[-1 - low], math.fsum(deltas) / n]

        bound = protocol["bound"]
        groups_out = []
        with ExitStack() as scope:
            scope.enter_context(suspend_graph(loaded))
            scope.enter_context(plans.plan(protocol["loop_count"]))
            for declaration in protocol["groups"]:
                name = declaration["name"]
                modules = groups_resolved[name]
                group_size = deployment_group(declaration)
                with quantized_modules(modules, group=group_size) as receipt:
                    deltas = []
                    gaps = []
                    pairs = []
                    for case, ref in zip(selected, reference):
                        met, matrix = replay(case)
                        deltas.append(met["mean_reference_nll_nats"] - ref["nll_nats"])
                        gaps.append(
                            float((matrix.float() - kept[case["id"]].float()).abs().amax())
                        )
                        pairs.append(
                            dict(
                                id=case["id"],
                                panel=case["panel"],
                                group=case["group"],
                                reference=ref["arm"],
                                optimized=dict(met),
                            )
                        )
                        if emit:
                            emit(len(deltas), dict(id=case["id"], group=name))
                    speed = speed_summary(pairs, protocol)
                    ci = paired_ci(deltas)
                    accepted = (
                        ci[2] <= bound["max_mean_nll_delta"]
                        and max(deltas) <= bound["max_case_nll_delta"]
                    )
                    groups_out.append(
                        dict(
                            name=name,
                            group=group_size,
                            parameters=sorted((paths[m] + ".weight").lstrip(".") for m in modules),
                            modules=receipt["modules"],
                            output_rows=receipt["output_rows"],
                            freed_bytes=receipt["freed_bytes"],
                            declared_bytes=receipt["declared_bytes"],
                            per_case_nll_delta=dict(
                                zip([r["id"] for r in reference], deltas)
                            ),
                            mean_nll_delta=ci[2],
                            paired_ci=[ci[0], ci[1]],
                            max_case_nll_delta=max(deltas),
                            max_logit_abs_delta=max(gaps),
                            pairs=[
                                dict(
                                    id=p["id"],
                                    reference_seconds=list(p["reference"]["decode_seconds"]),
                                    optimized_seconds=list(p["optimized"]["decode_seconds"]),
                                )
                                for p in pairs
                            ],
                            speed=speed,
                            accepted=accepted,
                        )
                    )
            joint_modules = [m for mods in groups_resolved.values() for m in mods]
            joint_group = {m: deployment_group(g) for g in protocol["groups"] for m in groups_resolved[g["name"]]}
            with quantized_modules(joint_modules, group=joint_group) as joint_receipt:
                deltas = []
                pairs = []
                for case, ref in zip(selected, reference):
                    met, matrix = replay(case)
                    deltas.append(met["mean_reference_nll_nats"] - ref["nll_nats"])
                    pairs.append(
                        dict(
                            id=case["id"],
                            panel=case["panel"],
                            group=case["group"],
                            reference=ref["arm"],
                            optimized=dict(met),
                        )
                    )
                joint_speed = speed_summary(pairs, protocol)
                joint_ci = paired_ci(deltas)
                joint_accepted = (
                    joint_ci[2] <= bound["max_mean_nll_delta"]
                    and max(deltas) <= bound["max_case_nll_delta"]
                )
        del kept
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise RuntimeError("quant adoption trial changed the physical weights")
        hw = torch.cuda.get_device_properties(device)
        return dict(
            schema=schema_id("loop_efficiency"),
            action="quant_adopt",
            model=spec,
            baseline=dict(
                digest=raw["weight_digest"],
                program_id=getattr(plans.text, "_atlas_handoff_program_id", None),
            ),
            protocol=protocol,
            evidence=dict(
                reference=reference,
                groups=groups_out,
                joint=dict(
                    groups={g["name"]: deployment_group(g) for g in protocol["groups"]},
                    modules=joint_receipt["modules"],
                    freed_bytes=joint_receipt["freed_bytes"],
                    declared_bytes=joint_receipt["declared_bytes"],
                    per_case_nll_delta=dict(zip([r["id"] for r in reference], deltas)),
                    mean_nll_delta=joint_ci[2],
                    paired_ci=[joint_ci[0], joint_ci[1]],
                    max_case_nll_delta=max(deltas),
                    pairs=[
                        dict(
                            id=p["id"],
                            reference_seconds=list(p["reference"]["decode_seconds"]),
                            optimized_seconds=list(p["optimized"]["decode_seconds"]),
                        )
                        for p in pairs
                    ],
                    speed=joint_speed,
                    accepted=joint_accepted,
                ),
            ),
            selection=dict(
                accepted=[g["name"] for g in groups_out if g["accepted"]],
            ),
            resources=dict(
                windows=len(selected),
                decoder_forwards=len(selected)
                * (1 + warmup + protocol["decode_steps"])
                * (2 + len(protocol["groups"])),
                root_forwards=0,
                emitted_tokens=0,
            ),
            provenance=dict(
                device=hw.name,
                capability=[hw.major, hw.minor],
                torch_version=str(torch.__version__),
                provider_sha256=hashlib.sha256(
                    Path(plans.provider.__file__).read_bytes()
                ).hexdigest(),
                manifest_sha256=raw["reference_corpus"]["sha256"],
            ),
        )
    finally:
        worker.unload(spec)
