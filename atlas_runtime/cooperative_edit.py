"""A resident model supplies measurements; Atlas components fit programs and decide eligibility."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from .contract.generated import schema_id
from .cooperative_catalog import components, direction
from .cooperative_measure import Measurements
from .cooperative_lineage import Campaign, digest
from .cooperative_regions import materialize, resolve_regions, transaction
from .cooperative_study import Study
from .parameter_edit import _digest


@dataclass
class Pending:
    id: str
    revision: int
    position: int
    study: Study
    patches: list
    campaign: Campaign | None
    baseline: dict


def _decide(invoke, phase, panel, baseline, candidates, policy):
    req = {
        "schema": schema_id("cooperative_decision_request"), "phase": phase,
        "cases": [c.descriptor() for c in panel.cases], "policy": policy,
        "baseline": [baseline[c.id]["loss"] for c in panel.cases], "candidates": candidates,
    }
    return invoke("recursion.edit_decision", req), req


def _arm(ident, names, scale, panel, readings):
    return {"id": ident, "regions": list(names), "scale": scale,
            "losses": [readings[c.id]["loss"] for c in panel.cases]}


def _fit_directions(study, meter, invoke, parent, mix):
    grads = meter.fit_gradients(mix)
    results = {}
    for name, region in meter.regions.items():
        req = {"schema": schema_id("cooperative_direction_request"), "region": name,
               "gradient": grads[name], "preserve_rows": meter.anchors[name],
               "rank": study.search["rank"], "relative_cutoff": study.search["relative_cutoff"]}
        projected, producer = direction(invoke, study.direction_operation, req, region.view.shape)
        results[name] = {"region": region.descriptor(), "dtype": str(region.view.dtype),
                         "before_digest": parent[name], "operation": study.direction_operation,
                         "request": req, "result": projected, "producer_provenance": producer,
                         "protection_sources": meter.anchor_sources[name]}
    return results


def _patch(meter, directions, name, scale):
    entry = directions[name]
    patch = materialize(meter.regions[name], entry["result"]["terms"], scale, entry["before_digest"])
    meter.counters["factor_materializations"] += 1
    return patch


def _trials(study, meter, directions, val, observations):
    # Stable arm IDs use declared combination order and scale index. Execute one scale at a time:
    # the same physical rectangle in A and A+B is rounded and hashed once at this scale.
    trials = [None] * study.candidates
    evidence = {}
    for index, scale in enumerate(study.scales):
        prepared = {}
        for group, names in enumerate(study.groups(meter.regions)):
            arm_index = group * len(study.scales) + index
            ident = f"candidate-{arm_index + 1}"
            patches = []
            for name in names:
                if name in prepared:
                    patch = prepared[name]
                    meter.counters["factor_reuses"] += 1
                else:
                    patch = _patch(meter, directions, name, scale)
                    if study.order > 1:
                        prepared[name] = patch
                patches.append(patch)
            with transaction(patches):
                reading, _ = meter.panel(val)
            observations[ident] = reading
            trials[arm_index] = _arm(ident, names, scale, val, reading)
            evidence[ident] = {"regions": list(names), "scale": scale, "edits": [p.receipt() for p in patches]}
            meter.counters["candidates"] += 1
    return trials, evidence


def plan(live, raw):
    study = Study(raw, live)
    regions = resolve_regions(live.model, study)
    meter = Measurements(live, study, regions)
    campaign = Campaign.resume(live, raw, study)
    parent = {k: _digest(r.view) for k, r in regions.items()}
    fit, val, audit = (study.panels[s] for s in ("fit", "validation", "audit"))
    with components() as invoke:
        fit_base, mix = meter.panel(fit, anchors=True)
        directions = _fit_directions(study, meter, invoke, parent, mix)
        val_base, _ = meter.panel(val)
        observations = {"fit": {"base": fit_base}, "validation": {"base": val_base}}
        candidates, evidence = _trials(study, meter, directions, val, observations["validation"])
        validation, validation_req = _decide(invoke, "validation", val, val_base, candidates, study.policy)
        selected = validation["selected"]
        original_validation = original_req = joint = joint_req = None
        if campaign is not None:
            original_validation, original_req = validation, validation_req
            baseline = campaign.baseline or val_base
            observations["original_validation"] = {"base": deepcopy(baseline)}
            if campaign.baseline is not None:
                original_validation, original_req = _decide(
                    invoke, "validation", val, campaign.baseline, candidates, study.policy)
                feasible = {s["id"] for s in original_validation["candidates"] if s["eligible"]}
                if selected is not None and selected not in feasible:
                    joint, joint_req = _decide(invoke, "validation", val, val_base,
                                               [c for c in candidates if c["id"] in feasible], study.policy)
                    selected = joint["selected"]
        audit_decision = None
        audit_req = None
        patches = []
        if selected is not None:
            entry = evidence[selected]
            patches = [_patch(meter, directions, k, entry["scale"]) for k in entry["regions"]]
            if [p.receipt() for p in patches] != entry["edits"]:
                raise RuntimeError("winner bytes differ from the measured candidate")
            if audit.cases:
                if campaign is not None:
                    campaign.open_audit(audit)
                audit_base, _ = meter.panel(audit)
                with transaction(patches):
                    winner, _ = meter.panel(audit)
                observations["audit"] = {"base": audit_base, selected: winner}
                audited = _arm(selected, entry["regions"], entry["scale"], audit, winner)
                audit_decision, audit_req = _decide(invoke, "audit", audit, audit_base, [audited], study.policy)
                if audit_decision["selected"] != selected:
                    selected = None
    report = {"schema": schema_id("cooperative_edit_report"), "study_id": study.id,
              "status": "eligible" if selected is not None else "rejected", "selected": selected,
              "validation": validation, "audit": audit_decision, "counters": meter.counters,
              "lineage": study.lineage, "origin_revision": campaign.origin if campaign else live.revision,
              "original_validation": original_validation, "intersection_selection": joint,
              "measurements": {"validation": validation_req, "audit": audit_req,
                               "original_validation": original_req, "intersection_selection": joint_req},
              "directions": directions, "candidates": evidence, "observations": observations,
              "study": raw,
              "provenance": {"model": live.spec, "base_model_digest": live.base_model_digest,
                             "weight_digest_kind": live.weight_digest_kind, "weight_chain": live.weight_chain,
                             "session": live.session, "revision": live.revision, "position": live.position,
                             "generation_prefix": digest(live.tokens), "study_digest": digest(raw),
                             "source": raw["source"], "references": study.references,
                             "planned_forwards_upper_bound": study.planned_forwards},
              "uncertainty": "finite declared cases and continuations; no population confidence bound measured"}
    pending = None
    ident = digest(report)
    if selected is not None:
        # Keep the exact rounded winner on host memory; losing arms never stay in model storage.
        for patch in patches:
            patch.after = patch.after.detach().to(device="cpu", copy=True)
        pending = Pending(ident, live.revision, live.position, study, patches, campaign, deepcopy(val_base))
    report["report_digest"] = ident
    report["proposal"] = pending.id if pending else None
    return report, pending


def adopt(live, proposal, save_patch=False):
    from .cooperative_patch import export_patch, next_chain

    pending = live._cooperative_pending
    if not isinstance(proposal, str) or pending is None or pending.id != proposal:
        raise ValueError("no eligible proposal with this digest at the current resident boundary")
    live.check_boundary(pending.revision, pending.position)
    resolved = resolve_regions(live.model, pending.study)
    for patch in pending.patches:
        if resolved[patch.region.id].module is not patch.region.module:
            raise ValueError(f"model binding changed for {patch.region.parameter}")
    edits = [patch.receipt() for patch in pending.patches]
    previous_chain = live.weight_chain
    following = next_chain(previous_chain, edits)
    result = {"effective_position": live.position, "edits": edits, "adopted_proposal": proposal}
    if save_patch:
        result["patch"] = export_patch(live, proposal, pending.patches, following)
    baseline = pending.campaign.baseline if pending.campaign else None
    old_cache = live._past
    with transaction(pending.patches, commit=True):
        try:
            live._past = None
            live.revision = pending.revision + 1
            live.weight_chain = following
            live._cooperative_pending = None
            if pending.campaign is not None and baseline is None:
                pending.campaign.baseline = pending.baseline
        except BaseException:
            live._past, live.revision = old_cache, pending.revision
            live._cooperative_pending, live.weight_chain = pending, previous_chain
            if pending.campaign is not None:
                pending.campaign.baseline = baseline
            raise
    return result
