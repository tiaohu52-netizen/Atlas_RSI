"""Fit and trial native Atlas weight patches against a frozen loop trajectory."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
import math

import torch

from .adapters import registry
from .contract.generated import schema_id
from .cooperative_catalog import components, direction
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_patch import export_patch, next_chain
from .cooperative_regions import (
    materialize,
    Replacement,
    resolve_rectangles,
    transaction,
)
from .cooperative_study import fields, integer, items, number, text
from .live_generation import LiveGeneration
from .loop_internal import Boundary, gradients, locate, readings, references
from .model_identity import state_sha256
from .parameter_edit import _digest


def validate(raw):
    fields(
        raw,
        (
            "model",
            "device",
            "contexts",
            "input_tokens",
            "shortlist",
            "rounds",
            "rank",
            "relative_radius",
            "max_elements",
            "max_final_drift",
            "min_gap_reduction",
            "fingerprint_chunk_bytes",
        ),
        "hidden-state edit",
        ("campaign",),
    )
    for k in (
        "shortlist",
        "rounds",
        "rank",
        "max_elements",
        "fingerprint_chunk_bytes",
        "input_tokens",
    ):
        integer(raw[k], 1, k)
    for k in ("relative_radius", "max_final_drift", "min_gap_reduction"):
        if number(raw[k], k) <= 0:
            raise ValueError(f"{k} must be positive")
    seen, documents, splits = set(), set(), set()
    for c in items(raw["contexts"], "unlabeled contexts"):
        fields(
            c,
            ("id", "text", "split", "group", "document_sha256", "character_offset"),
            "context",
            ("input_tokens",),
        )
        for k in ("id", "text", "group", "document_sha256"):
            text(c[k], k)
        integer(c["character_offset"], 0, "character_offset")
        if (
            integer(c.get("input_tokens", raw["input_tokens"]), 1, "context input_tokens")
            > raw["input_tokens"]
        ):
            raise ValueError("context exceeds the study input token limit")
        if c["id"] in seen or c["document_sha256"] in documents:
            raise ValueError("each source document must occur only once")
        seen.add(c["id"])
        documents.add(c["document_sha256"])
        splits.add(c["split"])
    expected = {"fit", "validation", "audit"}
    if raw.get("campaign") is not None:
        campaign = fields(
            raw["campaign"],
            (
                "initial_patch",
                "initial_model_digest",
                "max_regions",
                "design_drift_fraction",
                "dual_sweeps",
            ),
            "coordinated hidden edit",
            ("history", "adaptive_calibration", "recalibrate"),
        )
        integer(campaign["max_regions"], 1, "max_regions")
        integer(campaign["dual_sweeps"], 1, "dual_sweeps")
        if campaign.get("recalibrate") is not None:
            source = fields(
                campaign["recalibrate"],
                ("patch", "model_digest"),
                "frozen direction",
                ("measured_scale", "limiting_contexts", "repair_gradients"),
            )
            text(source["model_digest"], "frozen model digest")
            limiting = source.get("limiting_contexts", [])
            if type(source.get("repair_gradients", False)) is not bool or (
                source.get("repair_gradients") and not limiting
            ):
                raise ValueError("gradient repair requires known limiting windows")
            protected_ids = {c["id"] for c in raw["contexts"] if c["split"] == "guard"}
            if (
                not isinstance(limiting, list)
                or any(not isinstance(n, str) or n not in protected_ids for n in limiting)
                or len(set(limiting)) != len(limiting)
            ):
                raise ValueError(
                    "limiting contexts must identify distinct known protection windows"
                )
            if limiting and source.get("measured_scale"):
                raise ValueError(
                    "select a measured scale or refit depths as separate research requests"
                )
            if source.get("measured_scale") is not None:
                chosen = fields(
                    source["measured_scale"], ("fraction", "state_digest"), "measured scale"
                )
                text(chosen["state_digest"], "measured weight-state digest")
                if not 0 < number(chosen["fraction"], "measured fraction") <= 1:
                    raise ValueError("measured scale must be on the original-relative segment")
            if not isinstance(source["patch"], dict):
                raise ValueError("frozen direction must include an original-relative patch")
        if not 0 < number(campaign["design_drift_fraction"], "design drift fraction") <= 1:
            raise ValueError("design drift fraction must be in (0, 1]")
        expected.update({"guard", *(f"gate-{i + 1}" for i in range(raw["rounds"]))})
        historical = campaign.get("history", [])
        if type(campaign.get("adaptive_calibration", False)) is not bool:
            raise ValueError("adaptive_calibration must be boolean")
        old_ids = {text(c["id"], "historical id") for c in historical}
        old_hashes = {text(c["document_sha256"], "historical document digest") for c in historical}
        if any(
            c["split"] != "guard" and (c["id"] in old_ids or c["document_sha256"] in old_hashes)
            for c in raw["contexts"]
        ):
            raise ValueError("fresh input reuses the declared history")
    if splits != expected:
        raise ValueError("require separate fit, validation and audit source files")


def contexts(raw, tokenizer):
    rows, ids_seen = [], set()
    for c in raw["contexts"]:
        ids = tuple(
            tokenizer.encode(c["text"], add_special_tokens=False)[
                : c.get("input_tokens", raw["input_tokens"])
            ]
        )
        if not ids or ids in ids_seen:
            raise ValueError("empty or duplicated tokenized source window")
        ids_seen.add(ids)
        rows.append({k: v for k, v in c.items() if k != "text"} | {"ids": ids})
    return rows


def choose(invoke, phase, samples, parents, candidates, config):
    """Each window contributes an early-exit objective and a final-state drift measurement."""
    programs = [(name, [p.region.id], scale, reading) for name, p, scale, reading in candidates]
    return choose_programs(invoke, phase, samples, parents, programs, config)


def choose_programs(invoke, phase, samples, parents, programs, config):
    cases, base = [], []
    for s in samples:
        for role, metric in (("goal", "first_gap"), ("retain", "final_drift")):
            cases.append(
                {
                    "id": s.id + "/" + metric,
                    "split": phase,
                    "role": role,
                    "group": metric,
                    "weight": 1.0,
                }
            )
            base.append(parents["examples"][s.id]["first_gap"] if role == "goal" else 0.0)
    arms = []
    for ident, regions, scale, reading in programs:
        losses = [
            reading["examples"][s.id][m] for s in samples for m in ("first_gap", "final_drift")
        ]
        arms.append({"id": ident, "regions": regions, "scale": scale, "losses": losses})
    cap = config["max_final_drift"]
    request = {
        "schema": schema_id("cooperative_decision_request"),
        "phase": phase,
        "unit": "normalized_squared_error",
        "cases": cases,
        "baseline": base,
        "candidates": arms,
        "policy": {
            "min_gain": config["min_gap_reduction"],
            "max_global_regression": cap,
            "max_group_regression": cap,
            "max_case_regression": cap,
            "numeric_tolerance": 0.0,
        },
    }
    return invoke("recursion.edit_decision", request)


def propose(invoke, region, gradient, origin, config, fraction):
    req = {
        "schema": schema_id("cooperative_direction_request"),
        "region": region.id,
        "gradient": gradient.cpu().double().tolist(),
        "preserve_rows": [],
        "rank": config["rank"],
        "relative_cutoff": math.sqrt(math.ulp(1.0)),
    }
    result, producer = direction(invoke, "recursion.edit_direction", req, region.view.shape)
    terms = result["terms"]
    if not terms:
        return None
    # Find the positive intersection of the proposed descent line with the cumulative trust ball.
    offset = region.view.detach().double() - origin.double()
    unit = torch.zeros_like(offset)
    for t in terms:
        unit.addr_(unit.new_tensor(t["u"]), unit.new_tensor(t["v"]), alpha=t["coefficient"])
    length = unit.norm().item()
    if length == 0:
        return None
    unit /= length
    radius = config["relative_radius"] * origin.double().norm().item()
    along = (offset * unit).sum().item()
    slack = max(0.0, radius**2 - offset.square().sum().item())
    distance = (
        min(
            max(0.0, math.sqrt(along * along + slack) - along),
            radius / math.sqrt(config["rounds"]),
        )
        * fraction
    )
    before = _digest(region.view)
    for _ in range(6):
        scale = distance / length
        patch = materialize(region, terms, scale, before)
        actual = (patch.after.double() - origin.double()).norm().item()
        if actual <= radius and patch.before_digest != patch.after_digest:
            return (
                patch,
                scale,
                {
                    "operation": "recursion.edit_direction",
                    "producer": producer,
                    "fit_gradient_norm": result["gradient_frobenius"],
                    "direction_digest": digest(result),
                    "cumulative_norm": actual,
                    "norm_limit": radius,
                },
            )
        if patch.before_digest == patch.after_digest:
            break
        distance *= 0.5
    return None


def study(live, rows, raw, emit=None):
    boundary = Boundary(live.model, live.device)
    segments = {s: [c for c in rows if c["split"] == s] for s in ("fit", "validation", "audit")}
    head_calls = 0

    def prohibit_head(*_):
        nonlocal head_calls
        head_calls += 1
        raise RuntimeError("a hidden-state edit unexpectedly invoked the language head")

    with ExitStack() as guard:
        guard.callback(
            live.model.get_output_embeddings().register_forward_pre_hook(prohibit_head).remove
        )
        guard.enter_context(isolate_torch_rng(live.model))
        invoke = guard.enter_context(components())
        fit = references(boundary, segments["fit"])
        val = references(boundary, segments["validation"])
        ranked, screen = locate(boundary, fit, raw["max_elements"])
        if not ranked:
            raise ValueError("no writable affine with a measured gradient inside the loop")
        offered = [t["region"] for t in ranked[: raw["shortlist"]]]
        regions = resolve_rectangles(
            live.model,
            offered,
            sum((r["rows"][1] - r["rows"][0]) * (r["cols"][1] - r["cols"][0]) for r in offered),
        )
        origins = {k: r.view.detach().clone() for k, r in regions.items()}
        original_val = readings(boundary, val)
        rounds = []
        current = original_val
        locked = None
        combined = None
        with ExitStack() as active:
            for step in range(raw["rounds"]):
                scope = regions if locked is None else {locked: regions[locked]}
                grads = gradients(boundary, fit, scope)
                trial_log = []
                record = {
                    "round": step + 1,
                    "parent_validation_gap": current["first_gap"],
                    "trials": trial_log,
                    "decisions": [],
                    "selected": None,
                }
                rounds.append(record)
                fraction = 1.0
                for attempt in range(2):
                    arms = []
                    for key, region in scope.items():
                        item = propose(invoke, region, grads[key], origins[key], raw, fraction)
                        if item is None:
                            continue
                        patch, scale, evidence = item
                        with transaction([patch]):
                            value = readings(boundary, val)
                        ident = f"r{step + 1}-t{len(trial_log) + 1}"
                        arms.append((ident, patch, scale, value))
                        trial_log.append(
                            {
                                "id": ident,
                                **evidence,
                                "edit": patch.receipt(),
                                "scale": scale,
                                "validation": value,
                                "parent_restored": _digest(region.view) == patch.before_digest,
                            }
                        )
                    if not arms:
                        break
                    decision = choose(invoke, "validation", val, current, arms, raw)
                    record["decisions"].append(decision)
                    pick = next((a for a in arms if a[0] == decision["selected"]), None)
                    if pick is not None:
                        ident, patch, _, current = pick
                        active.enter_context(transaction([patch]))
                        locked = patch.region.id
                        record["selected"] = ident
                        combined = Replacement(
                            patch.region,
                            _digest(origins[locked]),
                            patch.region.view.detach().clone(),
                            _digest(patch.region.view),
                        )
                        break
                    drift = max(a[3]["max_final_drift"] for a in arms)
                    fraction *= (
                        min(0.5, math.sqrt(raw["max_final_drift"] / drift)) if drift > 0 else 0.5
                    )
                if emit:
                    emit(step + 1, record)
                if record["selected"] is None:
                    break
        for key, region in regions.items():
            if not torch.equal(region.view, origins[key]):
                raise RuntimeError("parent bytes were not restored after selection")
        result = {
            "model": live.spec,
            "frame": boundary.frame,
            "base_digest": live.base_model_digest,
            "reference": "original final loop exit at all input positions",
            "contexts": rows,
            "screen": screen,
            "initial_validation": original_val,
            "rounds": rounds,
            "status": "no_candidate",
            "patch": None,
            "inverse_patch": None,
            "audit": None,
        }
        if combined is not None:
            result.update(
                audit_and_replay(
                    live,
                    boundary,
                    invoke,
                    segments["audit"],
                    combined,
                    origins[locked],
                    raw,
                )
            )
        restored = state_sha256(live.model, raw["fingerprint_chunk_bytes"])
        if restored != live.base_model_digest:
            raise RuntimeError("full model fingerprint differs after rollback")
        result.update(
            {
                "final_model_digest": restored,
                "forwards": boundary.forwards,
                "backwards": boundary.backwards,
                "output_head_calls": head_calls,
                "emitted_tokens": live.position,
                "one_model_instance": True,
                "final_revision": live.revision,
            }
        )
    return result


def audit_and_replay(live, boundary, invoke, contexts, patch, origin, raw):
    refs = references(boundary, contexts)
    parent = readings(boundary, refs)
    pointer = patch.region.view.data_ptr()
    with transaction([patch]):
        candidate = readings(boundary, refs)
    opposite = (2 * origin.double() - patch.after.double()).to(origin.dtype)
    control = Replacement(patch.region, patch.before_digest, opposite, _digest(opposite))
    with transaction([control]):
        reversed_reading = readings(boundary, refs)
    judged = choose(invoke, "audit", refs, parent, [("frozen", patch, 1.0, candidate)], raw)
    audit = {
        "parent": parent,
        "candidate": candidate,
        "opposite_direction": reversed_reading,
        "decision": judged,
        "region": patch.region.descriptor(),
        "changed_elements": int(torch.count_nonzero(origin != patch.after)),
        "stored_dtype": str(origin.dtype),
        "before_digest": patch.before_digest,
        "after_digest": patch.after_digest,
    }
    if judged["selected"] != "frozen":
        return {"status": "audit_rejected", "audit": audit}
    proposal = digest({"base": live.base_model_digest, "region": patch.receipt(), "audit": judged})
    program = export_patch(
        live, proposal, [patch], next_chain(live.weight_chain, [patch.receipt()])
    )
    byte_limit = patch.after.numel() * patch.after.element_size()
    undo = Replacement(patch.region, patch.after_digest, origin, patch.before_digest)
    applied = live.restore(program, byte_limit)
    try:
        inverse = export_patch(
            live, proposal, [undo], next_chain(live.weight_chain, [undo.receipt()])
        )
        replay = readings(boundary, refs)
    finally:
        # The trial runner owns this model. Restore even if evidence acquisition fails.
        if "inverse" in locals():
            reverted = live.restore(inverse, byte_limit)
        else:
            with transaction([undo], commit=True):
                pass
    back = readings(boundary, refs)
    if replay != candidate or back != parent or patch.region.view.data_ptr() != pointer:
        raise RuntimeError("cannot reproduce or reverse the measured resident edit")
    audit.update(
        replay_equal=True,
        rollback_equal=True,
        storage_address_unchanged=True,
        apply_receipt=applied,
        rollback_receipt=reverted,
    )
    return {
        "status": "eligible",
        "patch": program,
        "inverse_patch": inverse,
        "audit": audit,
    }


def require_dedicated_worker(worker, raw):
    from worker_inputs import same_execution_device

    if not same_execution_device(raw["device"], worker.device) or getattr(
        worker, "_live_generation", None
    ):
        raise ValueError("require a dedicated worker on the declared device")


@contextmanager
def resident_model(worker, req, raw, prefix):
    require_dedicated_worker(worker, raw)
    spec = text(raw["model"], "model")
    loaded = worker.load(spec)
    try:
        yield LiveGeneration(
            text(req["id"], "id"),
            spec,
            loaded,
            worker.device,
            list(prefix),
            None,
            False,
            fingerprint_chunk_bytes=raw["fingerprint_chunk_bytes"],
        )
    finally:
        worker.unload(spec)


@contextmanager
def resident(worker, req, raw):
    from transformers import AutoTokenizer

    require_dedicated_worker(worker, raw)
    spec = text(raw["model"], "model")
    tok = AutoTokenizer.from_pretrained(
        registry.declared_location("hf", spec), local_files_only=True, trust_remote_code=True
    )
    rows = contexts(raw, tok)
    with resident_model(worker, req, raw, rows[0]["ids"]) as live:
        yield live, rows


def run(worker, req, emit=None):
    raw = req["study"]
    validate(raw)
    with resident(worker, req, raw) as (live, rows):
        if raw.get("campaign") is not None:
            from .loop_campaign import optimize

            return optimize(live, rows, raw, emit)
        return study(live, rows, raw, emit)
