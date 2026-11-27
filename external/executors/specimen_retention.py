"""Compare training rules on explicit old and new tasks through Atlas cooperation."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import subprocess

import torch

from .specimen_trajectory import digest, readout


RULES = ("fixed_sft", "rolling_projection", "projection_with_replay", "protected_projection")
OBSERVATION = "research.retention_observation/1"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def tensor(values):
    return torch.tensor(values, dtype=torch.float64)


def features(contexts, cue):
    return tensor([[1.0, context, cue] for context in contexts])


def probabilities(head, inputs):
    return (inputs @ head.T).softmax(dim=-1)


def targets(recipe):
    n = len(recipe["actions"])
    if recipe["old_accept"] in recipe["new_accept"]:
        raise ValueError("the paired probability bound requires disjoint acceptance sets")
    return (tensor([i == recipe["old_accept"] for i in range(n)]),
            tensor([i in recipe["new_accept"] for i in range(n)]),
            tensor([i == recipe["demonstration"] for i in range(n)]))


def state(head, gain):
    return digest({"head": head.tolist(), "cue_gain": gain})


def old_gradient(head, inputs, target):
    return (target - probabilities(head, inputs)).T @ inputs / len(inputs)


def pretrain(initial, inputs, target, steps, rate):
    head = initial
    for _ in range(steps):
        head = head + rate * old_gradient(head, inputs, target)
    return head


def observe(process, journal, study, subject, names, **values):
    targets = [f"research.retention_{name}/1" for name in names]
    return readout(process, journal, {"schema": OBSERVATION, "study": study, "subject": subject, **values}, targets)


def geometry(process, journal, study, subject, recipe, head, old_dev, new_dev, new_input):
    names = ["protected_feature", "step_fraction", "required_separation", "paired_feature_distance"]
    (residual, fraction, required, distance), receipt = observe(
        process, journal, study, subject, names, oldA=old_dev[0].tolist(), oldB=old_dev[1].tolist(),
        newX=new_input.tolist(), oldFloor=recipe["old_floor"], newFloor=recipe["new_floor"],
        oldFeatures=old_dev.tolist(), newFeatures=new_dev.tolist())
    motion = None
    if all(distance):
        # One development pair is enough for a necessary bound on the entire panel.
        gap = new_dev[0] - old_dev[0]
        [floor], motion_receipt = observe(process, journal, study, subject, ["paired_motion_floor"],
                                          oldFloor=recipe["old_floor"], newFloor=recipe["new_floor"],
                                          featureGap=gap.tolist(), logitGap=(head @ gap).tolist())
        motion = {"required_displacement": floor, "context": recipe["development_contexts"][0],
                  "receipt": motion_receipt}
    return {"protected_feature": residual, "step_fraction": fraction, "required_tv": required,
            "paired_feature_distance": distance, "paired_motion_floor": motion, "receipt": receipt}


def panel(process, journal, study, subject, head, contexts, gain, old, new):
    inputs = torch.cat((features(contexts, 0.0), features(contexts, gain)))
    accepts = torch.stack([old] * len(contexts) + [new] * len(contexts))
    actual = probabilities(head, inputs)
    [mass], receipt = observe(process, journal, study, subject, ["accepted_mass"],
                              masses=actual.tolist(), accepts=accepts.tolist())
    hits = accepts.gather(1, actual.argmax(dim=1, keepdim=True)).squeeze(1).tolist()
    result = {"receipt": receipt}
    for task, start in (("old", 0), ("new", len(contexts))):
        end = start + len(contexts)
        result[task] = {"mass": mass[start:end], "minimum": min(mass[start:end]),
                        "greedy_hits": int(sum(hits[start:end]))}
    return result


def audit_old(process, journal, study, subject, parent, child, contexts, old):
    inputs = features(contexts, 0.0)
    before = probabilities(parent, inputs)
    after = probabilities(child, inputs)
    shift = inputs @ (child - parent).T
    (kl, score), receipt = observe(process, journal, study, subject, ["categorical_kl", "point_score"],
                                    before=before.tolist(), after=after.tolist(), shift=shift.tolist(),
                                    oldTarget=old.expand_as(before).tolist())
    observed = (after.mv(old) / before.mv(old)).log().tolist()
    closure_error = max(abs(a - b + c) for a, b, c in zip(observed, score, kl, strict=True))
    return {"kl_nats": kl, "linear_term": score, "log_mass_change": observed,
            "max_identity_error": closure_error, "receipt": receipt}


def adapt(process, journal, study, recipe, parent, gain, rule, protected, old_train, old, new, demo):
    frames = []
    head = parent
    new_input = features([recipe["new_training_context"]], gain)[0]
    update_feature = protected if rule == "protected_projection" else new_input
    for step in range(1, recipe["adaptation_steps"] + 1):
        p = probabilities(head, new_input)
        subject = {"parent": state(head, gain), "rule": rule, "step": step}
        if rule == "fixed_sft":
            q = demo
            target_receipt = None
        else:
            [target], target_receipt = observe(process, journal, study, subject, ["conditional_target"],
                                               newMasses=p.tolist(), newAccepts=new.tolist())
            q = tensor(target)
        gradient = torch.outer(q - p, update_feature)
        if rule == "projection_with_replay":
            gradient = (gradient + old_gradient(head, old_train, old)) * 0.5
        next_head = head + recipe["adaptation_rate"] * gradient
        child = state(next_head, gain)
        dev = panel(process, journal, study, {**subject, "child": child, "split": "development"}, next_head,
                    recipe["development_contexts"], gain, old, new)
        frames.append({"parent": subject["parent"], "child": child, "step": step, "target": q.tolist(),
                       "target_receipt": target_receipt, "movement": (next_head - head).norm().item(),
                       "development": dev})
        head = next_head
    return head, {"status": "updated", "frames": frames, "movement": math.fsum(x["movement"] for x in frames),
                  "displacement": (head - parent).norm().item(),
                  "old_replay_examples": len(frames) * len(old_train) if rule == "projection_with_replay" else 0,
                  "new_examples": len(frames)}


def explore(process, journal, study, recipe, parent, old_train, old, new, demo):
    contexts = recipe["development_contexts"]
    old_dev = features(contexts, 0.0)
    trials = []
    for gain in recipe["cue_gains"]:
        subject = {"parent": state(parent, gain), "gain": gain, "split": "development"}
        new_input = features([recipe["new_training_context"]], gain)[0]
        witness = geometry(process, journal, study, subject, recipe, parent, old_dev, features(contexts, gain), new_input)
        baseline = panel(process, journal, study, subject, parent, contexts, gain, old, new)
        if baseline["old"]["minimum"] < recipe["old_floor"]:
            raise ValueError("pretrained parent did not acquire the old development task")
        incompatible = witness["required_tv"] > 0 and 0.0 in witness["paired_feature_distance"]
        arms = {}
        for rule in RULES:
            if incompatible and rule == "protected_projection":
                head = parent
                trial = {"status": "paired_requirements_incompatible", "frames": [],
                         "movement": 0.0, "displacement": 0.0, "old_replay_examples": 0, "new_examples": 0}
            else:
                head, trial = adapt(process, journal, study, recipe, parent, gain, rule,
                                    tensor(witness["protected_feature"]), old_train, old, new, demo)
            trial["checkpoint"] = state(head, gain)
            trial["weights"] = head.tolist()
            arms[rule] = trial
        protected = arms["protected_projection"]
        dev = protected["frames"][-1]["development"] if protected["frames"] else baseline
        if incompatible:
            decision = "paired_requirements_incompatible"
        elif dev["old"]["minimum"] >= recipe["old_floor"] and dev["new"]["minimum"] >= recipe["new_floor"]:
            decision = "select_protected_child"
        else:
            decision = "development_floor_not_reached"
        trials.append({"gain": gain, "parent": subject["parent"], "geometry": witness, "development_parent": baseline,
                       "arms": arms, "decision": decision})
        if decision == "select_protected_child":
            break
    return trials


def evaluate_sealed(process, journal, study, trials, held_out, initial, parent, old, new):
    for trial in trials:
        gain = trial["gain"]
        for name, head in (("untrained", initial), ("pretrained", parent)):
            subject = {"checkpoint": state(head, gain), "gain": gain, "role": name, "split": "sealed"}
            trial[f"sealed_{name}"] = panel(process, journal, study, subject, head, held_out, gain, old, new)
        for rule, arm in trial["arms"].items():
            head = tensor(arm["weights"])
            subject = {"parent": trial["parent"], "child": arm["checkpoint"], "rule": rule, "split": "sealed"}
            arm["sealed"] = panel(process, journal, study, subject, head, held_out, gain, old, new)
            arm["sealed_old_shift"] = audit_old(process, journal, study, subject, parent, head, held_out, old)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "recipe", "sealed", "methods", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    args = parser.parse_args()
    recipe = read_json(args.recipe)
    study = digest(recipe)
    initial = tensor(recipe["initial_head"])
    old, new, demo = targets(recipe)
    old_train = features(recipe["old_training_contexts"], 0.0)
    parent = pretrain(initial, old_train, old, recipe["old_steps"], recipe["old_rate"])
    environment = {**os.environ, "ATLAS_MATH_METHODS": str(args.methods.resolve())}
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / "receipts.ndjson"
    cmd = [str(args.atlas.resolve()), "component", "invoke", "--stream"]
    with journal.open("w", encoding="utf-8", newline="\n") as receipts, subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env=environment
    ) as process:
        trials = explore(process, receipts, study, recipe, parent, old_train, old, new, demo)
        selected = trials[-1]
        choice = {"study": study, "forks": [{"gain": t["gain"], "decision": t["decision"]} for t in trials],
                  "selected": selected["arms"]["protected_projection"]["checkpoint"]
                  if selected["decision"] == "select_protected_child" else None}
        save(args.out / "selection.json", choice)
        sealed = read_json(args.sealed)
        evaluate_sealed(process, receipts, study, trials, sealed["contexts"], initial, parent, old, new)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Atlas component connection failed")
    rows = journal.read_text(encoding="utf-8").rstrip("\n").split("\n")
    (args.out / "receipts.json").write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
    save(args.out / "study.json", {"selection": choice, "sealed_digest": digest(sealed),
                                  "sealed_contexts": sealed["contexts"], "initial_head": initial.tolist(),
                                  "pretrained_head": parent.tolist(), "trials": trials})


if __name__ == "__main__":
    main()
