"""Run ordinary resident weight research on a patch encoder with a known pooled response."""
import argparse
import json
from pathlib import Path

import torch

from .architecture_studies import PatchEncoder


def vision():
    model = PatchEncoder(channels=1, width=1).eval()
    with torch.no_grad():
        model.stem.weight.fill_(.25)
        model.stem.bias.fill_(.5)
    return model


def row(intensity, target):
    return dict(inputs={"plane": [[[[intensity] * 2 for _ in range(2)]]]}, target=[target])


def study_cases():
    objective = dict(kind="coordinate_mse", path=["pooled"], coordinates=[0])
    fit = [row(0., .75), row(1., 1.75)]
    validation = [row(2., 2.75)]
    axis = dict(parameter="stem.bias", start=0, stop=1, scale=.25)
    edit = dict(method="recursive_edit", objective=objective, fit=fit, validation=validation,
                axes=[axis], points=[[-1], [0], [.5], [1], [2]], tile_elements=1,
                journal="disk", recursion={"trials": 6, "depth": 2, "virtual_trials": 4, "seed": 13})
    return dict(before=dict(method="reference_loss", objective=objective, panel=validation),
                dry=edit, paired=dict(method="paired_shift", objective=objective, axes=[axis],
                                      tile_elements=1, candidate_point=[1], groups=dict(raised=validation,
                                      preserved=[row(3., 3.5)]), prior=dict(raised=.5, preserved=.5),
                                      radii_nats=[0., .25]), commit=dict(edit, commit=True),
                after=dict(method="reference_loss", objective=objective, panel=validation))


def task(destination, task_id):
    destination.mkdir(parents=True, exist_ok=True)
    model = destination / "vision.artifact"
    torch.jit.script(vision()).save(str(model))
    steps = []
    for name, study in study_cases().items():
        bindings = {}
        if name != "before":
            parent = "commit" if name == "after" else "before"
            bindings["/study/expected_parent_sha256"] = dict(step=parent, pointer="/output/value/state_sha256")
        if name in ("paired", "commit"):
            bindings["/study/expected_candidate_sha256"] = dict(step="dry", pointer="/output/value/candidate_edits_sha256")
        steps.append(dict(id=name, request=dict(op="weight_study", model=str(model.resolve()), study=study),
                          bindings=bindings))
    outputs = {s["id"]: dict(step=s["id"], pointer="/output/value") for s in steps}
    operation = dict(op="compute_sequence", steps=steps, outputs=outputs, preload_limit=1, projection_storage="disk")
    return dict(id=task_id, goal="Measure and edit a noncausal patch encoder at its pooled output",
                budget=1, steps=[dict(kind="worker", id="vision", options={"device":"cpu"}, request=operation)])


def summarize(receipt):
    cells = receipt["outputs"]
    base, end = cells["before"]["state_sha256"], cells["after"]["state_sha256"]
    assert cells["before"]["value"] == .0625 and cells["after"]["value"] == 0
    assert cells["dry"]["eligible"] and not cells["dry"]["committed"] and cells["dry"]["state_sha256"] == base
    assert cells["paired"]["changes"] == {"raised": -.0625, "preserved": .0625}
    assert cells["paired"]["state_sha256"] == base and cells["commit"]["committed"]
    assert cells["commit"]["parent_state_sha256"] == base and cells["commit"]["state_sha256"] == end != base
    assert receipt["load_counts"]["loads"] == 1
    return dict(model="TorchScript PatchEncoder", output=cells["before"]["objective"],
                load_counts=receipt["load_counts"], root_forwards={key: value["root_forward_calls"] for key,value in cells.items()},
                validation_mse=[cells["before"]["value"], cells["after"]["value"]],
                group_changes=cells["paired"]["changes"], group_shifts=cells["paired"]["shifts"],
                parent_state_sha256=base, committed_state_sha256=end, dry_restored=True,
                paired_restored=True, committed_edits=cells["commit"]["edits"],
                candidate_sha256=cells["dry"]["candidate_edits_sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--id", default="vision-weights")
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt:
        print(json.dumps(summarize(json.loads(args.receipt.read_bytes())), indent=2))
    else:
        program = task(args.destination, args.id)
        (args.destination / "task.json").write_text(json.dumps(program, indent=2), encoding="utf8")
