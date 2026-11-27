"""Train and compare proposal policies on causal decoders via one Atlas connection."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import random
import subprocess

import torch

from . import specimen_decoder as decoder
from .specimen_decoder_coverage import Coverage, feature_pool
from .specimen_decoder_retention import Retention, reference_panel
from .specimen_retention import read_json, save, tensor
from .specimen_trajectory import digest, encode, invoke, readout


FORECAST_SCORE = "old_log_loss_nats"
STRATEGIES = (
    {"id": "first", "score": None},
    {"id": "largest_forecast", "score": FORECAST_SCORE},
)
ARMS = {"frozen": (False, False), "constructor_only": (True, False),
        "instrument_only": (False, True), "both": (True, True)}


def initial_policy():
    return {"layout_weights": dict.fromkeys(decoder.LAYOUTS, 1.0),
            "instrument_utility": {strategy["id"]: 0.0 for strategy in STRATEGIES}}


class Exchange:
    def __init__(self, process, journal, events, recipe):
        self.process = process
        self.journal = journal
        self.events = events
        self.recipe = recipe
        self.study = digest(recipe)
        self.caliber = {"minimum_old_parent_mass": recipe["minimum_old_parent_mass"],
                        "retention_band_nats": recipe["retention_band"],
                        "retention_cost": recipe["retention_cost"],
                        "counterexample_weight": 1.0,
                        "log_mass_error_nats": recipe["oracle_tolerance"]}

    def query(self, subject, names, **data):
        value = {"schema": "research.decoder_observation/1", "study": self.study,
                 "subject": subject, **data}
        return readout(self.process, self.journal, value, [f"research.decoder_{name}/1" for name in names])

    def record(self, value):
        self.events.write(encode(value) + "\n")
        self.events.flush()

    def plan(self, frame, policy, forecasts, receipt, calibration, challenges, number, stage, prior=None):
        indices = {}
        windows = {}
        for field, layouts in (("calibration", calibration), ("challenges", challenges)):
            rows = []
            for layout in layouts:
                index = len(indices)
                probe = f"{field}:{index}:{digest(frame.candidates[index])}"
                indices[probe] = index
                rows.append({"id": probe, "layout": layout, "scores": {FORECAST_SCORE: forecasts[index]}})
            windows[field] = {"budget": self.recipe["probes"], "candidates": rows}
        request = {"schema": "atlas.specimen_round_request/1",
                   "frame": {"study": self.study, "lineage": frame.subject["body"],
                             "checkpoint": frame.subject["parent"], "round": number, "stage": stage},
                   "policy": policy, "prior_feedback": None if prior is None else prior["report_digest"],
                   "strategies": STRATEGIES, "challenge_score": FORECAST_SCORE,
                   **windows, "caliber": self.caliber, "provenance": receipt}
        ports = {"request": request}
        if prior is not None:
            ports["prior"] = prior
        return invoke(self.process, self.journal, "recursion.specimen_round", ports), indices

    def feedback(self, proposal, observation):
        return invoke(self.process, self.journal, "recursion.specimen_round_feedback",
                      {"proposal": proposal, "observation": observation})


def draw(rng, weights, count, partition):
    layouts = rng.choices(decoder.LAYOUTS, weights=[weights[x] for x in decoder.LAYOUTS], k=count)
    return layouts, [decoder.prompt(random.Random(rng.getrandbits(64)), name, decoder.OLD, index % 2, partition)
                     for index, name in enumerate(layouts)]


def score(mass, hits):
    return {"minimum_mass": mass.min().item(), "mean_mass": mass.mean().item(), "hits": int(hits.sum()),
            "examples": len(mass)}


def log_mass(logits, accepted):
    logs = logits.log_softmax(dim=-1).masked_fill(~accepted.bool(), -torch.inf).logsumexp(dim=-1)
    return dict(zip(("old", "new"), logs.tolist(), strict=True))


def measured_summary(parent, branch, comparison):
    child = branch["log_mass"]
    return {"old_before": math.exp(parent["old"]), "old_after": math.exp(child["old"]),
            "new_before": math.exp(parent["new"]), "new_after": math.exp(child["new"]),
            "old_log_loss": comparison["old_loss_nats"], "new_log_gain": comparison["new_gain_nats"]}


class Round:
    """Measure candidate contexts once at the current head, then propose read-only branches."""

    def __init__(self, atlas, model, body, head, subject, anchors, train, candidates):
        self.atlas, self.model, self.head = atlas, model, head
        self.subject = {**subject, "parent": decoder.checkpoint(body, head)}
        self.anchors, self.train, self.candidates = anchors, train, candidates
        self.width = len(anchors)
        all_prompts = [*anchors, train, *candidates]
        with torch.no_grad():
            model.lm_head.weight.copy_(head)
        self.features, self.logits = decoder.observe(model, all_prompts)
        self.targets = decoder.acceptance(all_prompts)
        z = self.logits[self.width]
        [q], self.target_receipt = atlas.query(self.subject, ["conditional_distribution"],
                                               query_tokens=train, logits=z.tolist(),
                                               accepted=self.targets[self.width].tolist())
        self.logit_step = atlas.recipe["adaptation_rate"] * (tensor(q) - z.softmax(dim=-1))

    def direction(self, extra=None):
        positions = list(range(self.width))
        tokens = list(self.anchors)
        if extra is not None:
            positions.append(self.width + 1 + extra)
            tokens.append(self.candidates[extra])
        offset = self.width + 1
        (projected, forecasts), receipt = self.atlas.query(
            {**self.subject, "anchors": digest(tokens)}, ["row_span_residual", "forgetting_forecast"],
            anchor_tokens=tokens, query_tokens=self.train, candidate_tokens=self.candidates,
            anchors=self.features[positions].tolist(), queries=self.features[self.width:offset].tolist(),
            relativeCutoff=self.atlas.recipe["relative_cutoff"], candidates=self.features[offset:].tolist(),
            candidateLogits=self.logits[offset:].tolist(), accepts=self.targets[offset:].tolist(),
            logitSteps=[self.logit_step.tolist()])
        return torch.outer(self.logit_step, tensor(projected[0])), forecasts, receipt

    def propose(self, extra=None):
        delta, forecasts, receipt = self.direction(extra)
        return self.head + delta, forecasts, receipt

    def reveal(self, child, candidate):
        position = self.width + 1 + candidate
        selected = [position, self.width]
        probability = self.logits[selected].softmax(dim=-1)
        before = (probability * self.targets[selected]).sum(dim=-1).tolist()
        after, _ = decoder.measure(self.model, child, [self.candidates[candidate], self.train])
        old_loss, gain = math.log(before[0] / after[0].item()), math.log(after[1].item() / before[1])
        return {"old_before": before[0], "old_after": after[0].item(), "old_log_loss": old_loss,
                "new_before": before[1], "new_after": after[1].item(), "new_log_gain": gain}

    def parent_mass(self, candidate):
        selected = [self.width + 1 + candidate, self.width]
        return log_mass(self.logits[selected], self.targets[selected])

    def measure_branch(self, head, challenge, probe):
        prompts = [self.candidates[challenge], self.train]
        logits = decoder.checkpoint_logits(self.model, head, prompts)
        return {"probe": probe, "checkpoint": decoder.checkpoint(self.subject["body"], head),
                "log_mass": log_mass(logits, decoder.acceptance(prompts))}


def assess_counterexample(frame, candidate, baseline):
    """Require a retained old task and an independently measured feasible repair."""
    config = frame.atlas.recipe
    band = config["retention_band"]
    if baseline["old_before"] < config["minimum_old_parent_mass"] or baseline["old_log_loss"] <= band:
        return None
    repaired, _, receipt = frame.propose(candidate)
    measured = frame.reveal(repaired, candidate)
    return {"repair": measured, "receipt": receipt,
            "certified": measured["old_log_loss"] <= band and measured["new_log_gain"] > 0.0}


def prepare_model(atlas, out, spec):
    model, body, info = decoder.fit(spec, atlas.recipe)
    parent = model.lm_head.weight.detach().clone()
    torch.save(model.state_dict(), out / f"{spec['family']}-{spec['seed']}-parent.pt")
    anchors = decoder.panel(spec["seed"] + 1, 2, decoder.OLD, decoder.CALIBRATION)[:2]
    return model, body, parent, anchors, info


def probe_stream(seed, rounds):
    rng = random.Random(seed + 2)
    for index in range(rounds):
        yield decoder.prompt(rng, decoder.LAYOUTS[index % len(decoder.LAYOUTS)],
                             decoder.NEW, index % 2, decoder.CALIBRATION)


def learn(atlas, out, previous, spec):
    config = atlas.recipe
    model, body, head, anchors, info = prepare_model(atlas, out, spec)
    start = decoder.checkpoint(body, head)
    rng = random.Random(spec["seed"] + 3)
    for step, train in enumerate(probe_stream(spec["seed"], config["rounds"]), 1):
        prior = initial_policy() if previous is None else previous["value"]["next_policy"]
        number = 1 if previous is None else previous["proposal"]["request"]["frame"]["round"] + 1
        calibration_layouts, calibration = draw(rng, prior["layout_weights"], config["probes"], decoder.CALIBRATION)
        layouts, challenges = draw(rng, prior["layout_weights"], config["probes"], decoder.CHALLENGE)
        subject = {"phase": "development", "body": body, "round": step}
        frame = Round(atlas, model, body, head, subject, anchors, train, calibration + challenges)
        base, forecasts, baseline_receipt = frame.propose()
        plan, indices = atlas.plan(frame, prior, forecasts, baseline_receipt, calibration_layouts, layouts,
                                   number, "development", previous)
        choice = plan["value"]
        question = choice["challenge"]
        challenge = indices[question]
        layout = layouts[challenge - len(calibration)]
        calibration_indices = {name: indices[probe] for name, probe in choice["probes"].items()}
        trials = {name: frame.propose(index) for name, index in calibration_indices.items()}
        selected = choice["instrument"]
        atlas.record({"event": "committed", **frame.subject, "policy": plan["reference"], "rule": selected,
                      "challenge": frame.candidates[challenge], "layout": layout, "offers": layouts,
                      "calibration_indices": calibration_indices, "calibration_layouts": calibration_layouts,
                      "calibration": calibration, "target_receipt": frame.target_receipt,
                      "baseline_receipt": baseline_receipt, "round_proposal": plan["report_digest"],
                      "trial_receipts": {key: value[2] for key, value in trials.items()}})
        parent = frame.parent_mass(challenge)
        observation = {"schema": "atlas.specimen_round_observation/1", "proposal": plan["report_digest"],
                       "parent_checkpoint": frame.subject["parent"], "challenge": question,
                       "parent_log_mass": parent, "baseline": frame.measure_branch(base, challenge, None),
                       "trials": {name: frame.measure_branch(child, challenge, choice["probes"][name])
                                  for name, (child, _, _) in trials.items()},
                       "repair": None, "provenance": "pytorch.full_decoder_forward"}
        feedback = atlas.feedback(plan, observation)
        repair_receipt = None
        needs = feedback["value"]["needs"]
        if len(needs) == 1 and needs[0]["kind"] == "repair":
            probe = needs[0]["probe"]
            repaired, _, repair_receipt = frame.propose(indices[probe])
            atlas.record({"event": "repair_requested", **frame.subject, "probe": probe,
                          "partial_feedback": feedback["report_digest"], "direction_receipt": repair_receipt})
            observation["repair"] = frame.measure_branch(repaired, challenge, probe)
            feedback = atlas.feedback(plan, observation)
        outcome = feedback["value"]
        if outcome["next_policy"] is None:
            raise RuntimeError(f"Atlas needs further development observations: {outcome['needs']}")
        head = trials[selected][0]
        cases = {name: {**measured_summary(parent, observation["trials"][name], measured),
                        "predicted_old_loss": trials[name][1][challenge]}
                 for name, measured in outcome["trials"].items()}
        counterexample = None if repair_receipt is None else {
            "repair": measured_summary(parent, observation["repair"], outcome["repair"]),
            "receipt": repair_receipt, "certified": outcome["counterexample_certified"],
        }
        atlas.record({"event": "revealed", **frame.subject, "child": outcome["next_checkpoint"],
                      "baseline": measured_summary(parent, observation["baseline"], outcome["baseline"]),
                      "baseline_prediction": forecasts[challenge], "round_feedback": feedback["report_digest"],
                      "selected": selected, "alternatives": cases, "counterexample": counterexample,
                      "next_policy": {**outcome["next_policy"], "instrument": outcome["next_instrument"]}})
        previous = feedback
    return {"spec": spec, "body": body, "start": start, "end": decoder.checkpoint(body, head), **info}, previous


def apply_policy(atlas, model, body, parent, anchors, spec, arm, policy, retention=None):
    config = atlas.recipe
    rng = random.Random(spec["seed"] + 3)
    head = parent
    history = [parent]
    for step, train in enumerate(probe_stream(spec["seed"], config["frames"]), 1):
        layouts, calibration = draw(rng, policy["layout_weights"], config["probes"], decoder.CALIBRATION)
        subject = {"phase": "transfer", "body": body, "arm": arm, "step": step}
        frame = Round(atlas, model, body, head, subject, anchors, train, calibration)
        _, forecasts, initial = frame.propose()
        plan, indices = atlas.plan(frame, policy, forecasts, initial, layouts, (), step, "frozen")
        rule = plan["value"]["instrument"]
        extra = indices[plan["value"]["probes"][rule]]
        delta, _, direction = frame.direction(extra)
        head = frame.head + delta if retention is None else retention.apply(atlas, frame, delta, extra)
        history.append(head)
        atlas.record({"event": "updated", **frame.subject, "rule": rule, "calibration_layouts": layouts,
                      "calibration_choice": extra, "child": decoder.checkpoint(body, head), "query": train,
                      "target_receipt": frame.target_receipt, "basis_receipt": initial,
                      "round_proposal": plan["report_digest"],
                      "direction_receipt": direction})
    return history


def stress(atlas, model, body, parent, anchors, spec, weights):
    """Compare the learned constructor and the uniform constructor on the same fixed opponent."""
    config = atlas.recipe
    trials = {}
    for name, policy in weights.items():
        results = []
        rng = random.Random(spec["seed"] + 81)
        for step, train in enumerate(probe_stream(spec["seed"] + 80, config["rounds"]), 1):
            layouts, offered = draw(rng, policy["layout_weights"], config["probes"], decoder.CHALLENGE)
            subject = {"phase": "constructor_transfer", "body": body, "policy": name, "step": step}
            frame = Round(atlas, model, body, parent, subject, anchors, train, offered)
            base, forecasts, receipt = frame.propose()
            plan, indices = atlas.plan(frame, policy, forecasts, receipt, (), layouts, step, "frozen")
            index = indices[plan["value"]["challenge"]]
            atlas.record({"event": "challenge_selected", **frame.subject, "tokens": offered[index],
                          "layout": layouts[index], "receipt": receipt, "round_proposal": plan["report_digest"]})
            result = frame.reveal(base, index)
            results.append({"layout": layouts[index], "forecast": forecasts[index], **result,
                            "counterexample": assess_counterexample(frame, index, result)})
        trials[name] = results
    return trials


def prior_retention(model, body, history, prompts, before, after, config):
    acquired = before >= config["minimum_old_parent_mass"]
    losses = (before / after).log()
    acquired_indices = acquired.nonzero().flatten().tolist()
    tail = None
    if acquired_indices:
        worst = max(acquired_indices, key=lambda index: losses[index].item())
        prompt = [prompts[worst]]
        trajectory = []
        for step, head in enumerate(history):
            mass, hits = decoder.measure(model, head, prompt)
            trajectory.append({"step": step, "checkpoint": decoder.checkpoint(body, head),
                               "mass": mass.item(), "hit": bool(hits.item())})
            if step == 0:
                feature, parent_logits = decoder.observe(model, prompt)
        tail = {"index": worst, "log_loss": losses[worst].item(), "trajectory": trajectory,
                "feature": feature[0].tolist(), "parent_logits": parent_logits[0].tolist()}
    return {"old_case_mass": after.tolist(), "maximum_old_log_loss": losses.max().item(),
            "old_regressions": int((losses > config["retention_band"]).sum()),
            "previously_acquired": {"examples": len(acquired_indices),
                                    "regressions": int(((losses > config["retention_band"]) & acquired).sum()),
                                    "worst": tail}}


def transfer(atlas, out, spec, learned, retention=None):
    config = atlas.recipe
    model, body, parent, anchors, info = prepare_model(atlas, out, spec)
    frozen = initial_policy()
    histories = {}
    policies = {}
    guards = {}
    for name, (constructor_changed, instrument_changed) in ARMS.items():
        layout_policy = learned if constructor_changed else frozen
        instrument_policy = learned if instrument_changed else frozen
        policy = {"layout_weights": layout_policy["layout_weights"],
                  "instrument_utility": instrument_policy["instrument_utility"]}
        policies[name] = policy
        histories[name] = apply_policy(atlas, model, body, parent, anchors, spec, name, policy)
    if retention is not None:
        panel = reference_panel(model, body, parent, spec, config, retention)
        policy = policies[retention.get("policy_arm", "both")]
        modes = {"local_reference": 0, "original_reference": 0}
        if (budget := retention.get("fixed_per_step", 0)) > 0:
            modes["original_with_fixed_anchors"] = budget
        for name, budget in modes.items():
            guard = Retention(panel, retention, name, budget)
            guards[name] = guard
            histories[name] = apply_policy(atlas, model, body, parent, anchors, spec, name, policy, guard)
        if (coverage := retention.get("coverage")) is not None:
            pool = feature_pool(model, panel, spec, coverage)
            reorientation = retention.get("reorientation")
            for name, score_name in coverage["strategies"].items():
                variants = {name: None}
                if reorientation is not None and reorientation["base"] == name:
                    for variant in ("pin", "event"):
                        variants[f"{name}_{variant}"] = {
                            "variant": variant, "inward_fraction": reorientation["inward_fraction"],
                        }
                for arm, retry in variants.items():
                    selector = Coverage(pool, coverage, name, score_name, retention["caliber"]["relative_cutoff"])
                    guard = Retention(panel, retention, arm, coverage=selector, reorientation=retry)
                    guards[arm] = guard
                    histories[arm] = apply_policy(atlas, model, body, parent, anchors, spec, arm, policy, guard)
    atlas.record({"event": "transfer_children_frozen", "body": body, "policy": digest(learned),
                  "heads": {name: decoder.checkpoint(body, history[-1]) for name, history in histories.items()}})
    count = config["heldout_examples_per_layout"]
    old = decoder.panel(spec["panel_seed"], count, decoder.OLD, decoder.SEALED)
    new = decoder.panel(spec["panel_seed"] + 1, count, decoder.NEW, decoder.SEALED)
    old_before, old_hits = decoder.measure(model, parent, old)
    new_before, new_hits = decoder.measure(model, parent, new)
    arms = {}
    for name, history in histories.items():
        head = history[-1]
        old_after, oh = decoder.measure(model, head, old)
        new_after, nh = decoder.measure(model, head, new)
        prior_metrics = prior_retention(model, body, history, old, old_before, old_after, config)
        subject = {"phase": "generation", "body": body, "arm": name, "checkpoint": decoder.checkpoint(body, head)}
        for prefix, logits, token in decoder.decode(model, head, new[0], config["generation_steps"]):
            [probability], receipt = atlas.query({**subject, "prefix": digest(prefix)}, ["next_probabilities"],
                                                prefix_tokens=prefix, logits=logits.tolist())
            atlas.record({"event": "generation", **subject, "prefix": prefix, "token": token,
                          "sample_mass": probability[token], "receipt": receipt})
        arms[name] = {"head": head.tolist(), "old": score(old_after, oh), "new": score(new_after, nh),
                      **prior_metrics}
        if name in guards:
            arms[name]["development_retention"] = guards[name].summary()
            arms[name]["development_retention"]["policy_arm"] = retention.get("policy_arm", "both")
    challenge_results = stress(atlas, model, body, parent, anchors, spec,
                               {"uniform": frozen, "learned": {key: learned[key] for key in frozen}})
    return {"spec": spec, "body": body, **info, "old_parent": score(old_before, old_hits),
            "new_parent": score(new_before, new_hits), "arms": arms, "constructor": challenge_results,
            "sealed_old": [{"tokens": tokens, "accepted": decoder.task(tokens), "parent_mass": mass}
                           for tokens, mass in zip(old, old_before.tolist(), strict=True)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "recipe", "sealed", "methods", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--retention-panel", type=Path,
                        help="compare local, original and optionally fixed-anchor references on development probes")
    args = parser.parse_args()
    recipe = read_json(args.recipe)
    retention = read_json(args.retention_panel) if args.retention_panel else None
    args.out.mkdir(parents=True, exist_ok=True)
    journal_path = args.out / "receipts.ndjson"
    methods = args.methods
    extensions = [] if retention is None else [
        retention[key]["methods"] for key in ("coverage", "reorientation") if key in retention
    ]
    if extensions:
        base = read_json(methods)
        for path in extensions:
            extension = read_json(args.retention_panel.parent / path)
            base["formula_sources"].extend(extension["formula_sources"])
            base["methods"].extend(extension["methods"])
        methods = args.out / "active-methods.json"
        save(methods, base)
    environment = {**os.environ, "ATLAS_MATH_METHODS": str(methods.resolve())}
    command = [str(args.atlas.resolve()), "component", "invoke", "--stream"]
    with journal_path.open("w", encoding="utf-8", newline="\n") as journal, (
        args.out / "events.ndjson"
    ).open("w", encoding="utf-8", newline="\n") as events, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env=environment
    ) as process:
        atlas = Exchange(process, journal, events, recipe)
        previous = None
        development = []
        for spec in recipe["development"]:
            summary, previous = learn(atlas, args.out, previous, spec)
            development.append(summary)
        if previous is None:
            frozen = {**initial_policy(), "instrument": STRATEGIES[0]["id"]}
        else:
            frozen = {**previous["value"]["next_policy"], "instrument": previous["value"]["next_instrument"]}
        save(args.out / "policy.json", {"study": atlas.study, "policy": frozen, "digest": digest(frozen),
                                       "source_feedback": None if previous is None else previous["report_digest"]})
        sealed = read_json(args.sealed)
        results = [transfer(atlas, args.out, spec, frozen, retention) for spec in sealed["models"]]
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Atlas component connection failed")
    rows = journal_path.read_text(encoding="utf-8").rstrip("\n").split("\n")
    (args.out / "receipts.json").write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
    save(args.out / "study.json", {"development": development, "policy": frozen,
                                  "sealed_digest": digest(sealed), "transfer": results})


if __name__ == "__main__":
    main()
