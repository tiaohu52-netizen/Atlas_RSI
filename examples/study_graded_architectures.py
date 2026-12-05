"""Research the graded fiction through the native Agent and verify its fitted model off the corner grid.

Run from the repository root after building the artifacts:
    python -m examples.study_graded_architectures --atlas target/debug/atlas.exe --out "$ATLAS_WORK/graded-architectures-20261125"
The binary family could only be checked at cube vertices because every axis had two levels. Here the fitted
specimen claims values at fractional knob levels too, so this study compares the specimen with an independent
TorchScript forward at corners, at interior points, and at the midpoints between them. The recursion then runs on
that specimen with held-out interior audit points supplied, which the earlier study left empty.
"""

import argparse
import json
import os
import random
import tempfile
import time
from pathlib import Path

import torch

from examples.study_experimental_architectures import agent, research
from atlas_runtime.adapters.executable import PolynomialModel

CASES = (("graded", "graded.artifact", 400), ("graded-trained-75", "graded_trained_75.artifact", 400),
         ("graded-trained-300", "graded_trained_300.artifact", 400),
         ("graded-no-value", "graded_no_value.artifact", 400))


def axis_key(name):
    key, _, index = name.rpartition("[")
    return key, int(index[:-1])


def described(descriptor):
    return torch.tensor(descriptor["values"], dtype=getattr(torch, descriptor["dtype"].split(".")[-1]))


def physical_input(reference, levels):
    """Materialize one probe: fractional levels interpolate between the two bundled example values."""
    args = {k: described(v).clone() for k, v in reference["inputs"].items()}
    for name, amount in levels.items():
        key, index = axis_key(name)
        slot = args[key].reshape(-1)[index]
        other = described(reference["alternatives"][key]).reshape(-1)[index]
        if slot.is_floating_point():
            args[key].reshape(-1)[index] = slot.double() + (other.double() - slot.double()) * amount
        else:
            args[key].reshape(-1)[index] = other if amount >= .5 else slot
    return args


def probes(axes, continuous, count, seed):
    """Corner probes first, then interior probes, then blends of a corner and an interior probe.

    Discrete axes keep their 0/1 values in every family: the specimen domain only admits fractions on the axes
    the runtime registered as continuous.
    """
    rng = random.Random(seed)
    corners = [{axis: float((mask >> i) & 1) for i, axis in enumerate(axes)} for mask in range(1 << len(axes))]
    interior = [{axis: (rng.getrandbits(1) if axis not in continuous else round(rng.uniform(.05, .95), 6))
                 for axis in axes} for _ in range(count)]
    blends = [{axis: ((corner[axis] + inside[axis]) / 2 if axis in continuous else corner[axis])
               for axis in axes} for corner, inside in zip(corners, interior)]
    return ([("corner", p) for p in corners] + [("interior", p) for p in interior]
            + [("blend", p) for p in blends])


def verify(source, specimen, count, seed):
    """Independent forward per probe: the same readout set the specimen was fitted on."""
    reference = specimen["reference"]
    axes = specimen["axes"]
    continuous = set(specimen.get("continuous_axes", ()))
    module = torch.jit.load(str(source)).eval()
    fitted = PolynomialModel(specimen)
    leaves = specimen["readout"]["leaves"]
    worst, misses, families = 0., [], {}
    with torch.inference_mode():
        for family, levels in probes(axes, continuous, count, seed):
            raw = module(**physical_input(reference, levels))
            measured = []
            for leaf in leaves:
                measured.extend(raw.reshape(-1)[leaf["indices"]].double().tolist())
            predicted = list(fitted.forward(levels))
            gap = max(abs(a - b) for a, b in zip(measured, predicted))
            worst = max(worst, gap)
            stat = families.setdefault(family, dict(probes=0, over_tolerance=0, max_abs_error=0.))
            stat["probes"] += 1
            stat["max_abs_error"] = max(stat["max_abs_error"], gap)
            if gap > 1e-6:
                stat["over_tolerance"] += 1
                misses.append(dict(family=family, levels=levels, error=gap))
    return dict(probes=sum(s["probes"] for s in families.values()), max_abs_error=worst,
                over_tolerance=len(misses), by_family=families,
                worst_misses=sorted(misses, key=lambda r: -r["error"])[:3])


def study(executable, out):
    models = out / "models"
    index = json.loads((models / "index.json").read_text(encoding="utf8"))
    evidence = dict(device="cpu", torch=torch.__version__, atlas=str(executable), source=index, cases={}, recursion={})
    with tempfile.TemporaryDirectory(dir=out, prefix="scratch-") as temp:
        env = dict(os.environ, ATLAS_TMPDIR=temp, TMPDIR=temp, TMP=temp, TEMP=temp, PYTHONUTF8="1",
                   PYTHONDONTWRITEBYTECODE="1")
        for name, artifact, trials in CASES:
            raw, elapsed = research(executable, models / artifact, name, out / (name + "-tasks"), env, trials)
            (out / (name + ".json")).write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
            experiment, specimen = raw["experiment"], raw["experiment"]["specimen"]
            entry = dict(artifact=artifact, adapter=raw["access"].get("adapter"), axes=experiment["axes"],
                         continuous_axes=specimen.get("continuous_axes"), basis=specimen.get("basis"),
                         format=specimen.get("format"), terms=len(specimen["terms"]),
                         refinements=len(specimen.get("refinements", [])),
                         corners_measured=experiment["observed_inputs"], corners_possible=experiment["possible_inputs"],
                         all_corners_measured=experiment["all_corners_measured"], exhaustive=experiment["exhaustive"],
                         interior_trials=len(experiment.get("interior_trials", [])),
                         interior_max_abs_error=max((r.get("max_abs_error", 0.) for r in experiment.get("interior_trials", [])),
                                                    default=None),
                         audit=dict(held_out=len(experiment.get("audit", {}).get("trials", [])),
                                    max_abs_error=experiment.get("audit", {}).get("max_abs_error")),
                         forwards=raw["model_forward_calls"], elapsed_ms=elapsed, replay=raw["replay"],
                         commit_chain=experiment.get("commit_chain"))
            entry["verification"] = verify(models / artifact, specimen, 40, 7)
            evidence["cases"][name] = entry
            if name == "graded":
                evidence["recursion"] = recurse(executable, Path(raw["specimen_path"]), out, env)
        (out / "evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf8")
    return evidence


def recurse(executable, fitted, out, env):
    """Ask for the interior explicitly: audit points that are not corners, so extrapolation is testable."""
    rng = random.Random(11)
    points = []
    while len(points) < 12:
        point = [round(rng.uniform(.08, .92), 6) if i >= 4 else float(rng.getrandbits(1)) for i in range(8)]
        if point not in points:
            points.append(point)
    raw, elapsed = research(executable, fitted, "graded-recursion", out / "graded-recursion-tasks", env, 90,
                            settings={"recursion": {"depth": 3, "virtual_trials": 8, "audit_points": points}})
    (out / "graded-recursion.json").write_text(json.dumps(raw, ensure_ascii=False, indent=2), encoding="utf8")
    study_report = raw["recursive_study"]
    rounds = study_report["rounds"]
    widths = [row["upper"][0] - row["lower"][0] for row in rounds if row.get("upper")]
    nodes = [node for row in rounds for node in (row.get("virtual_nodes") or [])]
    flat = [node for node in nodes if len({round(s["value"][0], 12) for s in node["specimen"]["samples"]}) == 1]
    return dict(model=str(fitted), elapsed_ms=elapsed, status=study_report["status"],
                fit_points=study_report["fit_points"], anchors=len(study_report["specimen"]["samples"]),
                lipschitz=study_report["specimen"]["lipschitz"], domain=study_report["specimen"]["domain"],
                audit=[dict(point=row["point"], interval_excess=row.get("interval_excess"),
                            prediction_error=row.get("prediction_error")) for row in study_report["audit"]],
                audit_violations=sum(1 for row in study_report["audit"] if row.get("interval_excess", 0) > 0),
                envelope_scope=study_report.get("envelope_scope"),
                virtual_nodes=len(nodes), nodes_with_constant_objective=len(flat),
                round_interval_width=dict(distinct=len({round(w, 9) for w in widths}),
                                          min=min(widths) if widths else None,
                                          max=max(widths) if widths else None))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = study(args.atlas.resolve(), args.out.resolve())
    print(json.dumps(dict(cases={k: dict(continuous=v.get("continuous_axes"), refinements=v["refinements"],
                                          verification=v["verification"]) for k, v in result["cases"].items()},
                          recursion=result["recursion"]), ensure_ascii=False, indent=2))
