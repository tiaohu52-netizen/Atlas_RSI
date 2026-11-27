"""Consume Atlas step and feedback proposals during a specimen's live training."""
from __future__ import annotations

import torch

from . import specimen_decoder as decoder
from .specimen_decoder_reorientation import alternative
from .specimen_retention import tensor
from .specimen_trajectory import digest, invoke


def probe(tokens, features, logits):
    answers = decoder.task(tokens)
    return {"id": digest(tokens), "features": features.tolist(), "logits": logits.tolist(),
            "answer": answers[0] if len(answers) == 1 else list(answers)}


def reference_panel(model, body, parent, spec, recipe, experiment):
    """Capture development old probes once, before any studied update."""
    tokens = decoder.panel(spec["seed"] + experiment["seed_offset"],
                           experiment["examples_per_layout"], decoder.OLD, decoder.CHALLENGE)
    with torch.no_grad():
        model.lm_head.weight.copy_(parent)
    features, logits = decoder.observe(model, tokens)
    mass = (logits.softmax(dim=-1) * decoder.acceptance(tokens)).sum(dim=-1)
    admitted = [(prompt, probe(prompt, x, z)) for prompt, x, z, p
                in zip(tokens, features, logits, mass, strict=True)
                if p.item() >= recipe["minimum_old_parent_mass"]]
    if not admitted:
        raise ValueError("the supplied retention panel contains no acquired old probe")
    return {"checkpoint": decoder.checkpoint(body, parent), "probes": admitted,
            "admission_examples": len(tokens), "source": "development challenge partition"}


class Retention:
    """Share the measured old panel and vary its reference across the control arms."""

    def __init__(self, reference, experiment, mode, fixed_per_step=0, coverage=None, reorientation=None):
        self.reference = reference
        self.caliber = experiment["caliber"]
        self.mode = mode
        self.fixed_per_step = fixed_per_step
        self.coverage = coverage
        self.reorientation = reorientation
        self.coverage_reading = None
        self.fixed = []
        self.checkpoint = reference["checkpoint"]
        self.prompts, self.probes = zip(*reference["probes"], strict=True)
        self.logits = [row["logits"] for row in self.probes]
        self.proposals = 0
        self.evaluated_steps = 0
        self.applied_steps = 0
        self.line_evaluations = 0
        self.replay_evaluations = 0
        self.followup_evaluations = 0
        self.retry_readouts = 0
        self.retry_proposals = 0
        self.retry_applied = 0

    def propose(self, atlas, request):
        proposal = invoke(atlas.process, atlas.journal, "recursion.readout_step", {"request": request})
        self.proposals += 1
        self.line_evaluations += proposal["value"]["line_evaluations"]
        return proposal

    def apply(self, atlas, frame, delta, extra):
        checkpoint = frame.subject["parent"]
        if self.checkpoint != checkpoint:
            raise ValueError("the retention observations belong to another checkpoint")
        persistent = self.mode != "local_reference"
        reference_checkpoint = self.reference["checkpoint"] if persistent else checkpoint
        target = probe(frame.train, frame.features[frame.width], frame.logits[frame.width])
        calibration_rows = frame.features[[*range(frame.width), frame.width + 1 + extra]].tolist()
        if self.coverage is not None and self.coverage_reading is None:
            measured, self.coverage_reading = self.coverage.acquire(atlas, frame, delta, calibration_rows)
            self.prompts += tuple(tokens for tokens, _ in measured)
            self.probes += tuple(row for _, row in measured)
            self.logits.extend(row["logits"] for _, row in measured)
            self.fixed.extend(row["id"] for _, row in measured)
        references = [row["logits"] for row in self.probes] if persistent else self.logits
        request = {
            "schema": "atlas.readout_step_request/1",
            "run_id": digest([atlas.study, frame.subject["body"], self.mode]),
            "frame": frame.subject["body"], "checkpoint": checkpoint,
            "reference_checkpoint": reference_checkpoint, "split": "dev", "target": target,
            "anchors": [{"probe": {**row, "logits": z}, "reference_logits": ref,
                         "loss_limit": atlas.recipe["retention_band"]}
                        for row, z, ref in zip(self.probes, self.logits, references, strict=True)],
            "preserve_rows": calibration_rows, "fixed_anchors": list(self.fixed), "direction": delta.tolist(),
            "caliber": self.caliber,
            "provenance": f"PyTorch terminal logits; {self.reference['source']}; {checkpoint}",
        }
        proposal = self.propose(atlas, request)
        value = proposal["value"]
        retry = None
        if (self.reorientation is not None and value["status"] == "no_resolved_gain"
                and value["limiting_anchors"] and value["limiting_anchors"][0] not in self.fixed):
            renewed, retry = alternative(atlas, frame, proposal, self.prompts, **self.reorientation)
            self.retry_readouts += 1
            if renewed is not None:
                proposal = self.propose(atlas, renewed)
                value = proposal["value"]
                retry["status"] = value["status"]
                self.retry_proposals += 1
        event = {"event": "retention_step", **frame.subject, "reference_checkpoint": reference_checkpoint,
                 "proposal": proposal["proposal_digest"], "coordinate": value["step"], "status": value["status"]}
        if retry is not None:
            event["reorientation"] = retry
        if value["step"] is None:
            atlas.record(event)
            return frame.head

        child = frame.head + value["step"] * tensor(value["direction"])
        candidate = decoder.checkpoint(frame.subject["body"], child)
        measured = decoder.checkpoint_logits(frame.model, child, [frame.train, *self.prompts])
        ids = [target["id"], *(row["id"] for row in self.probes)]
        observation = {"schema": "atlas.dynamic_feedback_request/1", "frame": request["frame"],
                       "proposal_digest": proposal["proposal_digest"], "parent_checkpoint": checkpoint,
                       "child_checkpoint": candidate, "applied_step": value["step"],
                       "additional_anchor_budget": self.fixed_per_step,
                       "provenance": f"independent terminal forward at {candidate}",
                       "readings": [{"id": name, "logits": row.tolist()}
                                    for name, row in zip(ids, measured, strict=True)]}
        pair = invoke(atlas.process, atlas.journal, "recursion.dynamic_feedback",
                      {"proposal": proposal, "request": observation})
        self.evaluated_steps += 1
        self.replay_evaluations += value["line_evaluations"]
        outcome = pair["value"]
        advanced = outcome["status"] == "consistent_with_forecast"
        if outcome["next"] is not None:
            self.followup_evaluations += outcome["next"]["value"]["line_evaluations"]
        if advanced:
            self.applied_steps += 1
            self.retry_applied += int(retry is not None)
            self.checkpoint = candidate
            self.logits = measured[1:].tolist()
            self.fixed.extend(outcome["added_anchors"])
        else:
            with torch.no_grad():
                frame.model.lm_head.weight.copy_(frame.head)
        atlas.record({**event, "evaluated_child": candidate, "child": self.checkpoint,
                      "feedback": pair["report_digest"], "observed_status": outcome["status"],
                      "added_anchors": outcome["added_anchors"]})
        return child if advanced else frame.head

    def summary(self):
        # Keep this diagnostic relative to the original observation in both arms.
        references = tensor([row["logits"] for row in self.probes])
        old = tensor(self.logits)
        index = torch.tensor([[row["answer"]] for row in self.probes])
        loss = references.log_softmax(dim=-1).gather(1, index) - old.log_softmax(dim=-1).gather(1, index)
        result = {"reference_mode": self.mode, "origin": self.reference["checkpoint"],
                "checkpoint": self.checkpoint, "admission_examples": self.reference["admission_examples"],
                "probes": len(self.probes), "proposals": self.proposals,
                "line_evaluations": self.line_evaluations, "evaluated_steps": self.evaluated_steps,
                "replay_line_evaluations": self.replay_evaluations,
                "followup_line_evaluations": self.followup_evaluations, "fixed_anchors": self.fixed,
                "applied_steps": self.applied_steps, "maximum_loss_from_origin_nats": loss.max().item()}
        if self.coverage_reading is not None:
            result["coverage"] = self.coverage_reading
        if self.reorientation is not None:
            result["reorientation"] = {**self.reorientation, "parent_readouts": self.retry_readouts,
                                       "proposals": self.retry_proposals, "adopted": self.retry_applied}
        return result
