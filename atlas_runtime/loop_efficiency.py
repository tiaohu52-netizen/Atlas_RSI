"""Atlas experiments on real loop execution and external reference tokens."""

import hashlib
from collections import Counter
from contextlib import ExitStack, nullcontext
from pathlib import Path

import torch

from .adapters import registry
from .contract.generated import schema_id
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .loop_campaign_state import frozen_versions
from .loop_internal import Boundary
from .loop_kernel import accelerated, implementation_identity, kernel_identity
from .loop_layout import FixedLoopPlans
from .loop_reference import check_tokenizer, load_cases
from .loop_replay import cached_replay, speed_summary, timing_panel
from .loop_weight_edit import resident_model
from .model_identity import state_sha256


def kernel_experiment(live, raw, cases, protocol, emit=None):
    plans = FixedLoopPlans(live.model)
    boundary = Boundary(live.model, live.device)
    name = protocol["anchor"]
    version = next(v for v in raw["versions"] if v["name"] == name)
    selected, primer = timing_panel(cases, protocol)
    if torch.device(live.device).type != "cuda":
        raise NotImplementedError(
            "needs_backend: certify this numerical kernel on a CUDA device with Triton"
        )
    mhc = plans.raw["mhc"]
    symbol = protocol["reference_symbol"]
    recipe = {
        "implementation": protocol["implementation"],
        "reference_symbol": symbol,
        "iterations": mhc["iterations"],
        "reference_sha256": implementation_identity(getattr(plans.provider, symbol)),
    }
    totals = Counter()
    active = "root"
    per = Counter()
    pairs = []

    def count(module, inputs):
        per[active] += 1

    with ExitStack() as scope:
        scope.callback(plans.text.register_forward_pre_hook(count).remove)
        scope.enter_context(isolate_torch_rng(live.model))
        states, identities = frozen_versions(live, boundary.allowed, dict(raw, versions=[version]))
        scope.enter_context(transaction(list(states[name].values())))
        scope.enter_context(plans.plan(protocol["loop_count"]))
        active = name

        def compare(case, warmup, steps, index, control=False):
            sides = {}
            logits = {}
            order = ("reference", "optimized") if index % 2 == 0 else ("optimized", "reference")
            guard = None
            for arm in order:
                activation = (
                    accelerated(live.model, plans.provider, recipe, check=control)
                    if arm == "optimized"
                    else nullcontext()
                )
                with activation as evidence:
                    sides[arm], logits[arm] = cached_replay(
                        live.model, live.device, case, warmup, steps
                    )
                if evidence is not None:
                    totals.update(evidence["calls"])
                    guard = evidence
            equal = torch.equal(logits["reference"], logits["optimized"])
            diff = (logits["reference"].float() - logits["optimized"].float()).abs().amax().item()
            return dict(
                id=case["id"],
                unit=case["unit"],
                panel=case["panel"],
                group=case["group"],
                order=list(order),
                prefix_tokens=len(case["prefix_ids"]),
                external_sequence_digest=digest(case["target_ids"][: warmup + steps + 1]),
                exact_logits=equal,
                max_logit_difference=diff,
                **sides,
            ), guard

        control, router = compare(primer, 1, 2, 0, True)
        for i, case in enumerate(selected):
            pair, _ = compare(case, protocol["decode_warmup"], protocol["decode_steps"], i)
            pairs.append(pair)
            if emit:
                emit(
                    i + 1,
                    {
                        "id": case["id"],
                        "exact_logits": pair["exact_logits"],
                        "positions": protocol["decode_steps"],
                    },
                )
        active = "root"
    if (
        live.position != 0
        or per["root"]
        or state_sha256(live.model, raw["fingerprint_chunk_bytes"]) != live.base_model_digest
    ):
        raise RuntimeError("kernel study did not restore its original resident state")
    speed = speed_summary(pairs, protocol)
    reasons = []
    if not router["equal_router_outputs"] or totals["fallback"] or not totals["accelerated"]:
        reasons.append("router_equivalence")
    if not all(p["exact_logits"] for p in [control, *pairs]):
        reasons.append("full_logit_equivalence")
    if speed["paired_ci"] is None or speed["paired_ci"][0] <= 1:
        reasons.append("no_supported_decode_speedup")
    hw = torch.cuda.get_device_properties(torch.device(live.device))
    return dict(
        schema=schema_id("loop_efficiency"),
        action="routing_kernel",
        model=live.spec,
        baseline=identities[name],
        protocol=protocol,
        evidence=dict(warmup=control, router=router, pairs=pairs, speed=speed),
        resources=dict(
            decoder_forwards=per[name],
            root_forwards=per["root"],
            emitted_tokens=live.position,
            windows=len(pairs),
            router_calls=dict(totals),
        ),
        selection=dict(accepted=not reasons, reasons=reasons, recipe=recipe),
        provenance=dict(
            parent_digest=live.base_model_digest,
            manifest_sha256=raw["reference_corpus"]["sha256"],
            device=hw.name,
            capability=[hw.major, hw.minor],
            torch_version=str(torch.__version__),
            provider_sha256=hashlib.sha256(Path(plans.provider.__file__).read_bytes()).hexdigest(),
            **kernel_identity(),
        ),
    )


CHECKPOINT_ACTIONS = {
    "decode_graph",
    "graph_reference",
    "execution_export",
    "checkpoint_reference",
    "decode_profile",
    "cached_recurrence",
    "cached_conv",
    "handoff_search",
    "handoff_export",
    "handoff_speed",
}


def checkpoint_inputs(req):
    from .loop_compaction_study import read_artifact

    raw, protocol = req["study"], req["protocol"]
    if "parent_export" not in req and "parent_audit" not in req:
        return raw, protocol
    exported, audited = (read_artifact(req[key]) for key in ("parent_export", "parent_audit"))
    m = exported["evidence"]["manifest"]
    observed = audited["evidence"]["checkpoints"]["compact"]
    expected = {
        "model": registry.compose("hf", m["destination"]),
        "digest": m["child_digest"],
        "program_id": m["recipe_id"],
    }
    if (
        exported["action"] != "handoff_export"
        or not exported["selection"]["verified_load"]
        or audited["action"] != "checkpoint_reference"
        or not audited["resources"]["target_positions"]
        or any(observed[k] != value for k, value in expected.items())
        or audited["selection"]["recipe_id"] != expected["program_id"]
    ):
        raise ValueError("preceding audit and export do not identify the same measured child")
    raw = dict(
        raw,
        model=expected["model"],
        weight_digest=expected["digest"],
        program_id=expected["program_id"],
    )
    if req["action"] == "checkpoint_reference":
        checkpoints = dict(protocol["checkpoints"])
        if "published" in checkpoints and checkpoints["published"] != expected:
            raise ValueError("declared comparator differs from the inherited physical parent")
        protocol = dict(protocol, checkpoints=dict(checkpoints, published=expected))
    return raw, protocol


def checkpoint_study(worker, req, emit):
    from .loop_compaction_study import read_artifact
    from .loop_reference import read_external_rows

    action = req["action"]
    raw, protocol = checkpoint_inputs(req)
    cases = read_external_rows(raw["reference_corpus"], raw["sources"])
    args = (worker, raw, cases, protocol)
    if action == "checkpoint_reference":
        from .loop_checkpoint_reference import confirm

        return confirm(*args, emit, req.get("export_receipt"))
    check_tokenizer(raw)
    if action == "execution_export":
        from .loop_execution_checkpoint import export

        return export(
            *args, read_artifact(req["audit_report"]), read_artifact(req["reference_report"])
        )
    if action == "graph_reference":
        from .loop_graph_reference import study

        return study(*args, read_artifact(req["audit_report"]), emit)
    if action == "decode_graph":
        from .loop_graph_study import study

        selected = read_artifact(req["selection_report"]) if req.get("selection_report") else None
        return study(*args, read_artifact(req["profile_report"]), selected, emit)
    if action == "decode_profile":
        from .loop_module_profile import profile_checkpoint

        return profile_checkpoint(*args, emit)
    if action == "cached_recurrence":
        from .loop_delta_study import study

        return study(*args, read_artifact(req["profile_report"]), emit)
    if action == "cached_conv":
        from .loop_conv_study import study

        return study(*args, read_artifact(req["profile_report"]), emit)
    if action == "handoff_search":
        from .loop_handoff_search import search

        return search(*args, emit)
    search_report = read_artifact(req["search_report"])
    if action == "handoff_export":
        from .loop_handoff_checkpoint import export

        recurrence = None
        if req.get("recurrence_report") and not protocol.get("inherit_execution_profile"):
            recurrence = read_artifact(req["recurrence_report"])
        return export(*args, search_report, recurrence)
    from .loop_handoff_speed import timing

    recurrence = read_artifact(req["recurrence_report"]) if req.get("recurrence_report") else None
    return timing(*args, search_report, recurrence, emit)


def run(worker, req, emit=None):
    if req["action"] == "weight_rows":
        from .weight_row_equivalence import measure

        return measure(req["study"], req["protocol"], emit)
    if req["action"] in CHECKPOINT_ACTIONS:
        return checkpoint_study(worker, req, emit)
    raw = req["study"]
    check_tokenizer(raw)
    cases = load_cases(raw)
    from .loop_compaction_study import channel_program, kernel_certificate

    cert = kernel_certificate(req.get("kernel_certificate"))
    if req["action"] == "channel_export":
        from .loop_compact_checkpoint import export_compact

        return export_compact(worker, req, raw, cases, cert, channel_program(req["channel_recipe"]))
    if req["action"] == "channel_audit":
        from .loop_compaction_study import disjoint_audit

        recipe = channel_program(req["channel_recipe"])
        split = disjoint_audit(
            cases,
            req["selection_corpus"],
            req.get("selection_report") or req["channel_recipe"],
            recipe,
            (
                [req["protocol"]["extra_excluded_manifest"]]
                if req["protocol"].get("extra_excluded_manifest")
                else []
            )
            + req["protocol"].get("extra_excluded_manifests", []),
        )
    with resident_model(worker, req, raw, cases[0]["prefix_ids"]) as live:
        if req["action"] == "routing_kernel":
            return kernel_experiment(live, raw, cases, req["protocol"], emit)
        from .loop_compaction_study import audit, search

        if req["action"] == "channel_search":
            return search(live, raw, cases, req["protocol"], cert, emit)
        if req["action"] == "width_refinement":
            from .loop_compaction_study import read_artifact
            from .loop_width import refine

            return refine(
                live,
                raw,
                cases,
                req["protocol"],
                cert,
                read_artifact(req["selection_report"]),
                emit,
            )
        if req["action"] == "readout_search":
            from .loop_compaction_study import read_artifact
            from .loop_readout import search as readout_search

            return readout_search(
                live,
                raw,
                cases,
                req["protocol"],
                cert,
                read_artifact(req["selection_report"]),
                emit,
            )
        if req["action"] == "channel_speed":
            from .loop_compact_speed import benchmark

            return benchmark(
                live,
                raw,
                cases,
                req["protocol"],
                cert,
                channel_program(req["channel_recipe"]),
                emit,
            )
        if req["action"] == "channel_audit":
            from .loop_compaction_study import read_artifact

            prior = read_artifact(req["previous_audit"]) if req.get("previous_audit") else None
            result = audit(live, raw, cases, req["protocol"], cert, recipe, emit, prior)
            result["provenance"]["disjoint_from_selection"] = split
            return result
        raise ValueError("unknown loop efficiency action")
