"""Time the whole dense-to-compact change with matched recorded tokens and real caches."""

import itertools
import math
from collections import Counter
from contextlib import ExitStack, nullcontext

import torch

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .loop_campaign_state import frozen_versions
from .loop_channels import blocks, compact_weights, parameter_ledger
from .loop_compaction_study import certified_kernel, verify_recipe
from .loop_internal import Boundary
from .loop_layout import FixedLoopPlans
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


@torch.no_grad()
def benchmark(live, raw, cases, protocol, cert, recipe, emit=None):
    plans = FixedLoopPlans(live.model)
    boundary = Boundary(live.model, live.device)
    layout = blocks(live.model, plans.text)
    count = protocol["loop_count"]
    anchor = protocol["anchor"]
    version = next(v for v in raw["versions"] if v["name"] == anchor)
    verify_recipe(recipe, version["digest"])
    selected, primer = timing_panel(cases, protocol)
    arms = ("dense_provider", "dense_kernel", "compact_kernel")
    contrasts = [(arms[0], arms[1]), (arms[1], arms[2]), (arms[0], arms[2])]
    if protocol.get("measure_single_pass"):
        arms += ("dense_provider_one", "compact_kernel_one")
        contrasts.extend(
            [
                ("dense_provider_one", "compact_kernel"),
                ("compact_kernel_one", "compact_kernel"),
                ("dense_provider_one", "compact_kernel_one"),
            ]
        )
        # Balanced Latin-square rows plus their reversals counterbalance position and carryover.
        orders = []
        for offset in range(len(arms)):
            row = tuple(arms[(j + offset) % len(arms)] for j in (0, 1, 4, 2, 3))
            orders.extend([row, tuple(reversed(row))])
    else:
        orders = list(itertools.permutations(arms))
    totals = Counter()
    routers = Counter()
    ledger = {}
    active = "root"
    pairs = []

    def observed(module, args):
        totals[active] += 1

    with ExitStack() as scope:
        scope.callback(plans.text.register_forward_pre_hook(observed).remove)
        scope.enter_context(isolate_torch_rng(live.model))
        states, ids = frozen_versions(live, boundary.allowed, dict(raw, versions=[version]))
        scope.enter_context(transaction(list(states[anchor].values())))
        for i, case in enumerate([primer, *selected]):
            warmup, steps = (
                (1, 2) if i == 0 else (protocol["decode_warmup"], protocol["decode_steps"])
            )
            order = orders[(i - 1) % len(orders)]
            row = {k: case[k] for k in ("id", "unit", "panel", "group")}
            row.update(
                order=list(order),
                prefix_tokens=len(case["prefix_ids"]),
                external_sequence_digest=digest(case["target_ids"][: warmup + steps + 1]),
            )
            hashes = {}
            for arm in order:
                compact = arm.startswith("compact_")
                visits = 1 if arm.endswith("_one") else count
                with (
                    plans.plan(visits),
                    compact_weights(live.model, layout, recipe) if compact else nullcontext(),
                    (
                        nullcontext()
                        if arm.startswith("dense_provider")
                        else certified_kernel(live, cert)
                    ) as evidence,
                ):
                    if i == 0:
                        ledger[arm] = parameter_ledger(live.model, layout, plans.plans[visits][0])
                        if (
                            compact
                            and state_sha256(live.model, raw["fingerprint_chunk_bytes"])
                            != recipe["child_digest"]
                        ):
                            raise RuntimeError("timing a different compact child")
                    active = arm
                    metric, logits = cached_replay(live.model, live.device, case, warmup, steps)
                    active = "root"
                    row[arm] = metric
                    if evidence:
                        routers.update(evidence["calls"])
                    if not compact:
                        import hashlib

                        hashes[arm] = hashlib.sha256(logits.view(torch.uint8).numpy()).hexdigest()
                    del logits
            if hashes["dense_provider"] != hashes["dense_kernel"]:
                raise ValueError("dense routing implementations differed on this timing cohort")
            row["dense_full_logit_sha256"] = hashes["dense_provider"]
            if i:
                pairs.append(row)
                if emit:
                    emit(
                        i,
                        dict(
                            id=case["id"],
                            steps=steps,
                            compact_seconds=math.fsum(row["compact_kernel"]["decode_seconds"]),
                        ),
                    )
    if (
        totals["root"]
        or live.position
        or state_sha256(live.model, raw["fingerprint_chunk_bytes"]) != live.base_model_digest
    ):
        raise RuntimeError("unexpected root measurement or residual compact program")
    ratios = {}
    for a, b in contrasts:
        aligned = [dict(row, reference=row[a], optimized=row[b]) for row in pairs]
        ratios[f"{b} vs {a}"] = speed_summary(aligned, protocol)
    return dict(
        schema=schema_id("loop_efficiency"),
        action="channel_speed",
        model=live.spec,
        baseline=ids[anchor],
        protocol=protocol,
        evidence=dict(pairs=pairs, contrasts=ratios, ledger=ledger),
        selection=dict(recipe_id=recipe["id"], child_digest=recipe["child_digest"]),
        resources=dict(
            windows=len(pairs),
            decoder_forwards=sum(totals.values()),
            by_arm=dict(totals),
            router_calls=dict(routers),
            root_forwards=totals["root"],
            emitted_tokens=live.position,
        ),
        provenance=dict(
            manifest_sha256=raw["reference_corpus"]["sha256"],
            kernel_evidence_sha256=cert["evidence_sha256"],
            device=torch.cuda.get_device_name(live.device),
        ),
    )
