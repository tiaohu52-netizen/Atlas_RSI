"""Produce another readout line from a measured old event that limited the current one."""
from __future__ import annotations

from . import specimen_decoder as decoder
from .specimen_trajectory import digest, readout


def limiting_event(proposal, logits, inward_fraction):
    request = proposal["request"]
    limiter = proposal["value"]["limiting_anchors"][0]
    old = next(anchor["probe"] for anchor in request["anchors"] if anchor["probe"]["id"] == limiter)
    protected = request["preserve_rows"] + [
        anchor["probe"]["features"] for anchor in request["anchors"]
        if anchor["probe"]["id"] in request["fixed_anchors"]
    ]
    accepted = old["answer"] if isinstance(old["answer"], list) else [old["answer"]]
    return {
        "schema": "research.decoder_limiting_event/1",
        "checkpoint": request["checkpoint"], "frame": request["frame"],
        "proposal": proposal["proposal_digest"], "probe": limiter,
        "protected": protected, "features": [old["features"]],
        "logits": [[value] for value in logits],
        "accepted": [[float(index in accepted)] for index in range(len(logits))],
        "inward_fraction": inward_fraction,
    }


def event_direction(process, receipts, proposal, observation):
    return readout(process, receipts, observation, [
        "research.decoder_retention_event_slope/1",
        "research.decoder_retention_event_direction/1",
    ], proposal=proposal)


def alternative(atlas, frame, proposal, prompts, variant, inward_fraction):
    request = proposal["request"]
    limiter = proposal["value"]["limiting_anchors"][0]
    index = next(i for i, anchor in enumerate(request["anchors"]) if anchor["probe"]["id"] == limiter)
    [row] = decoder.checkpoint_logits(frame.model, frame.head, [prompts[index]])
    logits = row.tolist()
    original = request["anchors"][index]["probe"]["logits"]
    difference = max(abs(a - b) for a, b in zip(logits, original, strict=True))
    evidence = {
        "variant": variant, "blocked_proposal": proposal["proposal_digest"],
        "probe": limiter, "tokens": prompts[index], "parent_logits": logits,
        "parent_logit_difference": difference,
    }
    if difference > request["caliber"]["logit_tolerance"]:
        return None, {**evidence, "status": "parent_readings_disagree"}
    if variant == "pin":
        renewed = {**request, "fixed_anchors": [*request["fixed_anchors"], limiter]}
        source = f"fixed logits from {digest(evidence)}"
    else:
        observation = limiting_event(proposal, logits, inward_fraction)
        (slope, direction), receipt = event_direction(atlas.process, atlas.journal, proposal, observation)
        evidence.update({"slope": slope, "direction_receipt": receipt})
        if slope <= 0.0:
            return None, {**evidence, "status": "no_outward_event_slope"}
        renewed = {**request, "direction": direction}
        source = receipt
    renewed["provenance"] = f"{request['provenance']}; from {proposal['proposal_digest']} using {source}"
    return renewed, evidence
