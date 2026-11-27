"""Select and observe old probes from a shared feature-only window."""
from __future__ import annotations

import random

import torch

from . import specimen_decoder as decoder
from .specimen_decoder_retention import probe
from .specimen_trajectory import digest, invoke


@torch.no_grad()
def feature_pool(model, reference, spec, config):
    """One encoder capture shared by all observation policies in the comparison."""
    existing = {tokens for tokens, _ in reference["probes"]}
    rng = random.Random(spec["seed"] + config["seed_offset"])
    prompts = dict.fromkeys(
        decoder.prompt(rng, config["layout"], decoder.OLD, i % 2, decoder.CHALLENGE)
        for i in range(config["pool_examples"])
    )
    offered = [tokens for tokens in prompts if tokens not in existing]
    budget = config["readout_budget"]
    if not 0 < budget <= len(offered):
        raise ValueError("missing distinct feature candidates for the requested readout budget")
    features = model.encode(decoder.inputs(offered))[:, -1, :]
    return {digest(tokens): (tokens, row) for tokens, row in zip(offered, features, strict=True)}


class Coverage:
    def __init__(self, pool, config, rule, score, relative_cutoff):
        self.pool = pool
        self.layout = config["layout"]
        self.budget = config["readout_budget"]
        self.rule = rule
        self.score = score
        self.relative_cutoff = relative_cutoff

    def estimate(self, atlas, frame, delta, basis, candidates):
        subject = {"phase": "coverage", "body": frame.subject["body"], "parent": frame.subject["parent"],
                   "arm": self.rule, "protected": digest(basis), "window": digest(candidates)}
        (radii, swings), receipt = atlas.query(
            subject, ["coverage_radius", "coverage_exposure"],
            candidate_ids=candidates, coverageAnchors=basis,
            coverageCandidates=[self.pool[case][1].tolist() for case in candidates],
            headDirection=delta.tolist(), relativeCutoff=self.relative_cutoff,
        )
        scores = {
            case: {"residual_norm": radius, "logit_oscillation": swing}
            for case, radius, swing in zip(candidates, radii, swings, strict=True)
        }
        return scores, receipt

    def acquire(self, atlas, frame, delta, calibration_rows):
        basis = list(calibration_rows)
        remaining = list(self.pool)
        admitted = []
        attempts = []
        initial = None
        inspected = 0
        for index in range(self.budget):
            scores, source = self.estimate(atlas, frame, delta, basis, remaining)
            inspected += len(remaining)
            if initial is None:
                initial = scores
            request = {
                "schema": "atlas.specimen_round_request/1",
                "frame": {"study": atlas.study, "lineage": frame.subject["body"], "checkpoint": frame.subject["parent"],
                          "round": index + 1, "stage": "frozen"},
                "policy": {"layout_weights": {self.layout: 1.0}, "instrument_utility": {self.rule: 0.0}},
                "prior_feedback": None, "strategies": [{"id": self.rule, "score": self.score}],
                "challenge_score": None, "challenges": {"budget": 0, "candidates": []},
                "calibration": {"budget": len(self.pool), "candidates": [
                    {"id": case, "layout": self.layout, "scores": scores[case]} for case in remaining
                ]}, "caliber": atlas.caliber, "provenance": source,
            }
            plan = invoke(atlas.process, atlas.journal, "recursion.specimen_round", {"request": request})
            selected = plan["value"]["probes"][self.rule]
            tokens, features = self.pool[selected]
            atlas.record({"event": "coverage_selected", **frame.subject, "attempt": index + 1,
                          "probe": selected, "score_receipt": source, "round_proposal": plan["report_digest"]})
            [logits] = decoder.checkpoint_logits(frame.model, frame.head, [tokens])
            parent_mass = logits.softmax(dim=-1)[list(decoder.task(tokens))].sum().item()
            measured = probe(tokens, features, logits)
            accepted = parent_mass >= atlas.recipe["minimum_old_parent_mass"]
            if accepted:
                basis.append(measured["features"])
                admitted.append((tokens, measured))
            atlas.record({"event": "coverage_observed", **frame.subject, "attempt": index + 1,
                          "probe": selected, "tokens": tokens, "parent_logits": measured["logits"],
                          "parent_mass": parent_mass, "acquired": accepted})
            attempts.append(selected)
            remaining.remove(selected)
        final, final_receipt = self.estimate(atlas, frame, delta, basis, list(self.pool))
        inspected += len(self.pool)
        extent = lambda values: {name: max(row[name] for row in values.values())
                                 for name in ("residual_norm", "logit_oscillation")}
        return admitted, {"rule": self.score, "layout": self.layout, "encoder_examples_shared": len(self.pool),
                          "readout_budget": self.budget, "readout_attempts": attempts,
                          "admitted": [row["id"] for _, row in admitted], "scored_candidates": inspected,
                          "initial_extent": extent(initial), "remaining_extent": extent(final),
                          "final_coverage_receipt": final_receipt}
