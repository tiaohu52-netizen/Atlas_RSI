"""Run a declared bigram specimen against one live Atlas component connection."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import subprocess


def encode(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def digest(value):
    return "sha256:" + sha256(encode(value).encode("utf-8")).hexdigest()


def inline(value):
    return {"kind": "inline", "value": {"schema": value["schema"], "value": value}}


def invoke(process, receipts, operation, inputs):
    call = {"operation": operation, "inputs": {name: inline(value) for name, value in inputs.items()}}
    process.stdin.write(encode(call) + "\n")
    process.stdin.flush()
    row = process.stdout.readline()
    if not row:
        raise RuntimeError("Atlas closed the component connection before replying")
    receipts.write(row)
    receipts.flush()
    result = json.loads(row)
    if result["status"] != "ready":
        raise RuntimeError(encode(result["issues"]))
    return result["output"]["value"]


def readout(process, receipts, value, targets, **inputs):
    request = {"schema": "atlas.cooperation_request/1", "mode": "evaluate",
               "inputs": {name: inline(row)["value"] for name, row in {"observation": value, **inputs}.items()},
               "targets": targets,
               "max_solves": 12, "max_routes": 2}
    report = invoke(process, receipts, "capability.cooperate", {"request": request})
    readings = []
    for name in targets:
        outputs = [route["output"]["value"] for route in report["routes"]
                   if route["target"] == name and route["status"] in {"ready", "cached"}]
        if len(outputs) != 1:
            raise ValueError(f"expected one measured route for {name}, found {len(outputs)}")
        readings.append(outputs[0]["value"])
    return readings, report["report_digest"]


def arrangements(counts, remaining, prefix=()):
    if remaining == 0:
        yield prefix
        return
    for action, count in counts.items():
        if count:
            counts[action] -= 1
            yield from arrangements(counts, remaining - 1, (*prefix, action))
            counts[action] += 1


class Specimen:
    """Explicit transitions and scores of the supplied bigram checkpoint."""

    def __init__(self, report, max_traces):
        if report["equivalence"] != "multiset_and_terminal":
            raise ValueError("this specimen enumerates multiset_and_terminal")
        recipe = report["request"]["expert_trajectory"]
        counts = Counter(recipe[:-1])
        extent = math.factorial(len(recipe) - 1) // math.prod(math.factorial(n) for n in counts.values())
        if extent > max_traces:
            raise ValueError(f"{extent} trajectories exceed the declared enumeration budget {max_traces}")
        self.traces = [(*body, recipe[-1]) for body in arrangements(counts, len(recipe) - 1)]
        self.event = digest(self.traces)
        self.sample = self.traces.index(tuple(report["projected_trajectory"]))
        if not report["request"]["prior_trajectories"]:
            raise ValueError("specimen needs a declared old trajectory to protect")
        self.prior = self.traces.index(tuple(report["request"]["prior_trajectories"][0]))
        self.tokens = report["base_policy"]["vocabulary"]
        self.contexts = list(report["base_policy"]["logits"])
        self.parameters = [x for row in report["base_policy"]["logits"].values() for x in row]
        self.horizon = len(recipe)
        self.rate = report["request"]["learning_rate"]
        self.source = report["projection_digest"]
        self.transitions = [self.addresses(trace) for trace in self.traces]
        self.rows = [[address // len(self.tokens) for address in trace] for trace in self.transitions]
        # All paths visit the same multiset of conditional rows. Repeated rows add curvature.
        self.curvature_scale = self.rate * max(Counter(self.rows[0]).values()) / (4 * self.horizon)

    def addresses(self, trace):
        return [self.contexts.index(previous) * len(self.tokens) + self.tokens.index(action)
                for previous, action in zip(("\x01", *trace[:-1]), trace)]

    def probabilities(self):
        width = len(self.tokens)
        output = []
        for first in range(0, len(self.parameters), width):
            row = self.parameters[first:first + width]
            peak = max(row)
            exp = [math.exp(x - peak) for x in row]
            total = sum(exp)
            output.extend(x / total for x in exp)
        return output

    def policy(self):
        width = len(self.tokens)
        return {"vocabulary": self.tokens, "logits": {name: self.parameters[i * width:(i + 1) * width]
                for i, name in enumerate(self.contexts)}}

    def masses(self, p):
        return [math.prod(p[j] for j in trace) for trace in self.transitions]

    def score(self, p, weighted):
        width = len(self.tokens)
        gradient = [0.0] * len(p)
        for trace, weight in weighted:
            for row, taken in zip(self.rows[trace], self.transitions[trace], strict=True):
                for j in range(row * width, (row + 1) * width):
                    gradient[j] += weight * ((1 if j == taken else 0) - p[j])
        return [g / self.horizon for g in gradient]

    def subject(self, phase, step):
        return {"source": self.source, "parameter_digest": digest(self.parameters),
                "phase": phase, "step": step}

    def scores(self, mass):
        return {"all": sum(mass), "sample": mass[self.sample], "prior": mass[self.prior],
                "uncovered": sum(m for i, m in enumerate(mass) if i not in (self.sample, self.prior))}


def apply_update(specimen, direction, gradients):
    margin = specimen.curvature_scale * sum(d * d for d in direction)
    for role, gradient in gradients.items():
        slope = sum(g * d for g, d in zip(gradient, direction, strict=True))
        if slope < margin - 1e-12:
            raise ValueError(f"proposal falls outside the {role} finite-step bound")
    specimen.parameters = [x + specimen.rate * d for x, d in zip(specimen.parameters, direction, strict=True)]


def train(specimen, process, receipts, steps):
    targets = [f"research.trajectory_update_{name}/1" for name in ("lower", "upper", "direction")]
    frames = []
    for step in range(steps):
        p = specimen.probabilities()
        mass = specimen.masses(p)
        before = specimen.scores(mass)
        obs = {"schema": "research.trajectory_update_gradients/1", "event": specimen.event,
               "subject": specimen.subject("training", step),
               "newTrace": specimen.score(p, [(specimen.sample, 1.0)]),
               "oldTrace": specimen.score(p, [(specimen.prior, 1.0)]),
               "eventGradient": specimen.score(p, [(i, m / before["all"]) for i, m in enumerate(mass)]),
               "curvatureScale": specimen.curvature_scale}
        (lower, upper, direction), receipt = readout(process, receipts, obs, targets)
        if not 0 <= lower <= upper <= 1:
            raise ValueError(f"empty update interval at step {step}: {lower}, {upper}")
        apply_update(specimen, direction, {role: obs[role] for role in ("newTrace", "oldTrace", "eventGradient")})
        frames.append({"before": before, "after": specimen.scores(specimen.masses(specimen.probabilities())),
                       "subject": obs["subject"], "child": digest(specimen.parameters),
                       "interval": [lower, upper], "receipt": receipt})
    return frames


def refine(specimen, process, receipts, training):
    """Send a newly measured failure back to the catalog as a separate objective."""
    baseline = training[0]["before"]["uncovered"]
    p = specimen.probabilities()
    mass = specimen.masses(p)
    before = specimen.scores(mass)
    if before["uncovered"] >= baseline:
        return None
    gradients = {"newTrace": specimen.score(p, [(specimen.sample, 1.0)]),
                 "oldTrace": specimen.score(p, [(specimen.prior, 1.0)]),
                 "eventGradient": specimen.score(p, [(i, m / before["all"]) for i, m in enumerate(mass)]),
                 "uncoveredGradient": specimen.score(p, [(i, m / before["uncovered"]) for i, m in enumerate(mass)
                                                         if i not in (specimen.sample, specimen.prior)])}
    toward_event = [c - n for c, n in zip(gradients["eventGradient"], gradients["newTrace"], strict=True)]
    slopes = [sum(g * d for g, d in zip(gradients[name], toward_event, strict=True))
              for name in ("oldTrace", "uncoveredGradient")]
    if not slopes[0] > 0 > slopes[1]:
        raise ValueError("the two mixture bounds need opposing slopes")
    obs = {"schema": "research.trajectory_update_gradients/1", "event": specimen.event,
           "subject": specimen.subject("refinement", len(training)), **gradients,
           "curvatureScale": specimen.curvature_scale}
    [overlap], diagnosis = readout(process, receipts, obs, ["research.trajectory_group_overlap/1"])
    if overlap >= 0:
        return {"uncovered_anchor": baseline, "before": before, "overlap": overlap, "diagnosis": diagnosis}
    [direction], receipt = readout(process, receipts, obs, ["research.trajectory_group_direction/1"])
    apply_update(specimen, direction, gradients)
    return {"uncovered_anchor": baseline, "before": before, "after": specimen.scores(specimen.masses(specimen.probabilities())),
            "subject": obs["subject"], "child": digest(specimen.parameters), "overlap": overlap,
            "diagnosis": diagnosis, "receipt": receipt}


def generate(specimen, process, receipts):
    target = "research.trajectory_event_mass/1"
    prefix = ()
    p = specimen.probabilities()
    full_masses = specimen.masses(p)
    frames = []
    while True:
        prefix_mass = math.prod(p[j] for j in specimen.addresses(prefix))
        contributions = [m / prefix_mass if trace[:len(prefix)] == prefix else 0.0
                         for trace, m in zip(specimen.traces, full_masses, strict=True)]
        obs = {"schema": "research.trajectory_event_probabilities/1", "event": specimen.event,
               "subject": {**specimen.subject("generation", len(prefix)), "prefix": digest(prefix)},
               "probabilities": contributions}
        [mass], receipt = readout(process, receipts, obs, [target])
        frames.append({"prefix": prefix, "subject": obs["subject"], "sampling_mass": mass, "receipt": receipt})
        if len(prefix) == specimen.horizon:
            return frames
        context = specimen.contexts.index(prefix[-1] if prefix else "\x01")
        start = context * len(specimen.tokens)
        index = max(range(len(specimen.tokens)), key=lambda i: p[start + i])
        prefix += (specimen.tokens[index],)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "source", "methods", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--max-traces", type=int, required=True, help="maximum exact event support to enumerate")
    parser.add_argument("--refine-uncovered", action="store_true", help="respond to observed loss of the uncovered group")
    args = parser.parse_args()
    report = json.loads(args.source.read_text(encoding="utf-8"))
    specimen = Specimen(report, args.max_traces)
    environment = {**os.environ, "ATLAS_MATH_METHODS": str(args.methods.resolve())}
    args.out.mkdir(parents=True, exist_ok=True)
    journal = args.out / "receipts.ndjson"
    with journal.open("w", encoding="utf-8", newline="\n") as receipts:
        with subprocess.Popen([str(args.atlas.resolve()), "component", "invoke", "--stream"],
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8", env=environment) as process:
            training = train(specimen, process, receipts, report["request"]["sft_steps"])
            refinement = refine(specimen, process, receipts, training) if args.refine_uncovered else None
            generation = generate(specimen, process, receipts)
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("Atlas component connection failed")
            process_id = process.pid
    rows = journal.read_text(encoding="utf-8").rstrip("\n").split("\n")
    (args.out / "receipts.json").write_text("[\n" + ",\n".join(rows) + "\n]\n", encoding="utf-8")
    (args.out / "study.json").write_text(json.dumps({"pid": process_id, "event": specimen.event,
        "traces": len(specimen.traces), "training": training, "refinement": refinement,
        "generation": generation, "trained_policy": specimen.policy()},
        ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
