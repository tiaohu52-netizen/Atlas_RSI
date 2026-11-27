"""Choose fixed-size execution regions by measured cached latency at identical logits and cache states."""

import hashlib
from collections import Counter
from contextlib import ExitStack
from itertools import chain
from pathlib import Path

import torch

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .loop_cache_witness import cache_snapshot
from .loop_graph_candidates import proposals
from .loop_cuda_graph import source_digest
from .loop_handoff_speed import rotate
from .loop_kernel import certified_binding
from .loop_graph_profile import graph_engine, implementation_digest, suspend_graph, validate_recipe
from .loop_layout import loop_plans
from .loop_replay import cached_replay, speed_summary, timing_panel
from .model_identity import state_sha256


def measured_scope(raw, model, plans):
    program = getattr(plans.text, "_atlas_handoff_program_id", None)
    if (
        program != raw.get("program_id")
        or state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]
    ):
        raise ValueError("declared weights or program differ from the physical checkpoint")


def one_arm(model, device, case, warmup, steps, every):
    states = []

    def observe(cache, i, length):
        if every or i + 1 == length:
            states.append(dict(step=i, **cache_snapshot(cache, require_complete=True)))

    metric, logits = cached_replay(model, device, case, warmup, steps, observe)
    return metric, dict(
        full_logits_sha256=hashlib.sha256(
            logits.contiguous().view(torch.uint8).numpy()
        ).hexdigest(),
        shape=list(logits.shape),
        dtype=str(logits.dtype),
        cache_states=states,
    )


def variant_counts(engine):
    return Counter({name: region.calls["replays"] for name, region in engine.regions.items()})


@torch.no_grad()
def study(worker, raw, cases, protocol, profile, selected=None, emit=None):
    if (
        profile["action"] != "decode_profile"
        or profile["baseline"]["digest"] != raw["weight_digest"]
        or profile["baseline"].get("program_id") != raw.get("program_id")
    ):
        raise ValueError("graph selection requires the profile of this execution program")
    panel, primer = timing_panel(cases, protocol)
    if selected:
        if selected["action"] != "decode_graph" or not selected["selection"]["accepted"]:
            raise ValueError("independent timing requires a selected execution program")
        if selected["baseline"]["digest"] != raw["weight_digest"] or selected["baseline"].get(
            "program_id"
        ) != raw.get("program_id"):
            raise ValueError("selected executable belongs to different weights or graph")
        reserved = {r["unit"] for r in selected["evidence"]["pairs"]} | {
            selected["evidence"]["primer"]["unit"]
        }
        if any(r["unit"] in reserved for r in [primer, *panel]):
            raise ValueError("independent timing shares a calibration or selection source unit")
    loaded = worker.load(raw["model"])
    try:
        model = loaded.model
        plans = loop_plans(model)
        measured_scope(raw, model, plans)
        if selected:
            declaration = selected["selection"]["recipe"].get("capture_regions")
            if "capture_regions" in protocol:
                supplied = protocol["capture_regions"]
                if not isinstance(supplied, dict) or declaration is None or any(
                    supplied.get(path) != spec for path, spec in declaration.items()
                ):
                    raise ValueError("audit capture_regions differ from the selected recipe")
        else:
            declaration = protocol.get("capture_regions", getattr(plans, "capture_regions", None))
        engine = graph_engine(loaded, plans, protocol["capture_warmups"], declaration, worker.device)
        impl = implementation_digest(declaration)
        if selected:
            validate_recipe(model, plans, engine, selected["selection"]["recipe"])
            if selected["provenance"].get("implementation_sha256") != impl:
                raise ValueError("selected region code differs from the current implementation")
        names = (
            list(selected["selection"]["recipe"]["regions"]) if selected else list(engine.layout)
        )
        measured = selected["selection"]["recipe"]["groups"] if selected else None
        if selected:
            variants, proposal = {"selected": measured}, {"method": "frozen selection"}
        else:
            variants, proposal = proposals(model, plans, engine.layout, profile, protocol)
        if "normal" in variants:
            raise ValueError("normal identifies the reference execution")
        arms = {"normal": [], **variants}
        primary = dict(arms)
        visits = {name: protocol["loop_count"] for name in arms}
        extra_counts = protocol.get("compare_loop_counts", []) if selected else []
        for count_value in extra_counts:
            if count_value not in plans.plans or count_value == protocol["loop_count"]:
                raise ValueError("additional comparison needs a distinct supported loop count")
            for name, families in primary.items():
                key = f"{name}@{count_value}"
                arms[key] = families
                visits[key] = count_value
        if len(arms) < 2 or any(
            not set(v) <= {g for g, _ in engine.layout.values()} for v in arms.values()
        ):
            raise ValueError("unavailable or empty execution study")
        paths = [n for n in names if engine.layout[n][0] in set(chain.from_iterable(arms.values()))]
        counts = Counter()
        rows = []
        control = {}
        measured_groups = {}
        active = "primer"

        def count(module, args):
            counts[active] += 1

        with ExitStack() as scope:
            inherited_graph = scope.enter_context(suspend_graph(loaded))
            scope.enter_context(plans.plan(protocol["loop_count"]))
            # Declared operator certificates bind before any region is captured,
            # so a captured graph contains the declared operator, not the
            # provider implementation it replaces.
            declared_certificates = list(protocol.get("operator_certificates") or [])
            mounted = {}
            for certificate in declared_certificates:
                if not certificate.get("accepted"):
                    raise ValueError("declared operator certificate was not accepted")
                name = certificate["recipe"]["implementation"]
                if name in mounted:
                    raise ValueError("declared operator certificates repeat an implementation")
                receipt = scope.enter_context(
                    certified_binding(loaded, worker.device, certificate, mounted)
                )
                if not receipt.get("bound_modules"):
                    raise ValueError(f"declared operator {name} did not bind")
                mounted[name] = {
                    "bound_modules": receipt["bound_modules"],
                    "calls": receipt["calls"],
                }
                if isinstance(receipt["calls"], Counter):
                    engine.counters.append(receipt["calls"])
            scope.enter_context(engine.mount(paths))
            scope.callback(plans.text.register_forward_pre_hook(count).remove)
            prior_alloc = torch.cuda.memory_allocated(worker.device)
            for i, case in enumerate([primer, *panel]):
                if i == 0:
                    w, s = 1, protocol["primer_steps"]
                    options = {"normal": [], "all": sorted(set(chain.from_iterable(arms.values())))}
                    order = list(options)
                else:
                    w, s = protocol["decode_warmup"], protocol["decode_steps"]
                    options = arms
                    order = rotate(list(arms), i - 1)
                row = {k: case[k] for k in ("id", "unit", "panel", "group")}
                row.update(order=order, witnesses={}, replayed={})
                for active in order:
                    engine.active = set(options[active])
                    before = variant_counts(engine)
                    with plans.plan(visits.get(active, protocol["loop_count"])):
                        metric, result = one_arm(model, worker.device, case, w, s, i == 0)
                    row[active] = metric
                    row["witnesses"][active] = result
                    new = variant_counts(engine) - before
                    row["replayed"][active] = sum(new.values())
                    for k in new:
                        measured_groups[k] = engine.layout[k][0]
                if i:
                    rows.append(row)
                else:
                    control = row
                if emit:
                    emit(
                        i,
                        dict(
                            measured=i,
                            total=len(panel),
                            case=case["id"],
                            captured=sum(r.graph is not None for r in engine.regions.values()),
                            unavailable=sum(r.failed is not None for r in engine.regions.values()),
                        ),
                    )
            inventory = engine.evidence()
            allocated = torch.cuda.memory_allocated(worker.device)
        speed = {}
        qualified = []
        extra_speeds = {}
        extra_exact = {}
        for c in extra_counts:
            a, b = f"normal@{c}", f"selected@{c}"
            extra_exact[str(c)] = all(r["witnesses"][a] == r["witnesses"][b] for r in rows)
            for ref, cand in ((a, b), (a, "normal"), (a, "selected"), (b, "selected")):
                extra_speeds[f"{cand} vs {ref}"] = speed_summary(
                    [dict(r, reference=r[ref], optimized=r[cand]) for r in rows], protocol
                )
        for arm, groups in primary.items():
            if arm == "normal":
                continue
            pairs = [dict(r, reference=r["normal"], optimized=r[arm]) for r in rows]
            rate = speed_summary(pairs, protocol)
            exact = all(r["witnesses"]["normal"] == r["witnesses"][arm] for r in rows)
            ran = all(r["replayed"][arm] > 0 for r in rows)
            bound = (
                rate["paired_ci"][0]
                if rate["paired_ci"]
                else rate["geometric_decode_speedup"]
                if selected is None
                else None
            )
            if selected:
                exact = (
                    exact
                    and control["witnesses"]["normal"] == control["witnesses"]["all"]
                    and all(extra_exact.values())
                )
            enabled = exact and ran and bound is not None and bound > protocol["minimum_speedup"]
            speed[arm] = dict(exact=exact, replayed=ran, accepted=enabled, speed=rate)
            if enabled:
                qualified.append(arm)
        winner = (
            max(qualified, key=lambda k: speed[k]["speed"]["geometric_decode_speedup"])
            if qualified
            else None
        )
        recipe = None
        if winner:
            keep = sorted(
                n
                for n, g in measured_groups.items()
                if g in arms[winner] and inventory[n]["unavailable"] is None
            )
            recipe = dict(
                implementation="cuda_graph_decode",
                regions=keep,
                groups=sorted(arms[winner]),
                capture_warmups=protocol["capture_warmups"],
                program_id=raw.get("program_id"),
                arithmetic=list(engine.arithmetic),
                module_sources={n: source_digest(model.get_submodule(n)) for n in keep},
            )
            if declaration is not None:
                recipe["capture_regions"] = {path: declaration[path] for path in keep}
            if selected and recipe != selected["selection"]["recipe"]:
                raise ValueError("independent run did not replay every selected physical region")
        measured_scope(raw, model, plans)
        return dict(
            schema=schema_id("loop_efficiency"),
            action="decode_graph",
            model=raw["model"],
            baseline=dict(
                digest=raw["weight_digest"],
                program_id=raw.get("program_id"),
                previous_graph_suspended=inherited_graph,
            ),
            protocol=protocol,
            evidence=dict(
                profile_order=profile["selection"]["ranked_module_groups"],
                proposal=proposal,
                primer=control,
                pairs=rows,
                arm_groups=arms,
                alternatives=speed,
                additional_loop_counts=extra_exact,
                additional_timings=extra_speeds,
                regions=inventory,
                graph_allocated_byte_delta=allocated - prior_alloc,
            ),
            selection=dict(accepted=winner is not None, name=winner, recipe=recipe),
            resources=dict(
                decoder_forwards=sum(counts.values()),
                by_arm=dict(counts),
                windows=len(panel),
                emitted_tokens=0,
                root_forwards=0,
            ),
            provenance=dict(
                implementation_sha256=impl,
                provider_sha256=hashlib.sha256(
                    Path(plans.provider.__file__).read_bytes()
                ).hexdigest(),
                manifest_sha256=raw["reference_corpus"]["sha256"],
                device=torch.cuda.get_device_name(worker.device),
                capability=list(torch.cuda.get_device_capability(worker.device)),
                torch_version=str(torch.__version__),
                parent_execution=loaded.meta.get("loop_execution", {}),
                declared_operators=sorted(mounted),
                operator_receipts=mounted,
                operator_certificates=declared_certificates,
                selected_report=digest(selected) if selected else None,
            ),
        )
    finally:
        worker.unload(raw["model"])
