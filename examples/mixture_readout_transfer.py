"""Prepare fresh named-source panels for a previous specimen readout study's saved integer heads."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import torch

from atlas_runtime import synth
from atlas_runtime.quantization_study import _read, sequence_ids
from external.executors.specimen_quantization import ChannelScaledHead, artifact, token_panel


@torch.no_grad()
def _prepare(prior, design, output, published):
    recipe = json.loads((prior/"recipe.json").read_bytes())
    old = json.loads((prior/"manifest.json").read_bytes())
    old_cases = {case["id"]:case for case in old["cases"]}
    output.mkdir(parents=True, exist_ok=False)
    manifest = {k:design[k] for k in ("seed", "selection_panel", "mixture_selection", "bootstrap_draws")}
    manifest["cases"] = []

    def from_prior(item):
        # Consumers verify these immutable files against the original recorded digests.
        return dict(item, path=Path(os.path.relpath(prior/item["path"], published)).as_posix())

    for model_spec in recipe["models"]:
        model = getattr(synth, model_spec["factory"])(**model_spec["config"]).eval()
        width, vocab = model.lm_head.in_features, model.lm_head.out_features
        order = torch.randperm(width, generator=torch.Generator().manual_seed(model_spec["config"]["seed"]))
        seen, observations = set(), {}
        for panel, groups in design["panels"].items():
            for source, split in groups.items():
                tokens = token_panel(split, vocab, split["length"], seen)
                observations[panel, source] = (tokens, model.encode(tokens), model(tokens).logits)
        new_ids = {key for ids, _, _ in observations.values() for key in sequence_ids(ids)}
        for view in recipe["views"]:
            case = old_cases[model_spec["id"]+"-"+view["id"]]
            previous_ids = set(case["training_sequences"])
            for stored in case["panels"].values():
                previous_ids.update(sequence_ids(_read(prior, stored)["tokens"]))
            if previous_ids & new_ids:
                raise ValueError("transfer sequence also occurs in a previous panel")
            head_path = from_prior(case["parent"])
            gain = torch.ones(width)
            n = view["channels_each"]
            gain[order[:n]], gain[order[n:2*n]] = view["gain"], 1./view["gain"]
            if not torch.equal(ChannelScaledHead(model.lm_head, gain).weight, _read(prior, case["parent"])["weight"]):
                raise ValueError("new panel's reference differs from the saved parent head")
            current = dict(id=case["id"], parent=head_path, training_sequences=case["training_sequences"],
                           excluded_sequences=sorted(previous_ids-set(case["training_sequences"])),
                           candidates=[from_prior(a) for a in case["candidates"]], panels={},
                           max_head_bytes=case["max_head_bytes"])
            sub = Path(str(len(manifest["cases"])))
            (output/sub).mkdir()
            for i, ((panel, source), (tokens, hidden, logits)) in enumerate(observations.items()):
                fields = current["panels"].setdefault(panel, {"sources":{}})["sources"]
                fields[source] = artifact(output, sub/f"{i}.safetensors", dict(tokens=tokens, inputs=hidden*gain, logits=logits))
            manifest["cases"].append(current)
    path = output/"manifest.json"
    path.write_text(json.dumps(manifest, indent=2), encoding="utf8")
    steps = []
    selection = design["selection_panel"]
    for panel in [selection, *(p for p in design["panels"] if p != selection)]:
        step = dict(id=panel, kind="worker", options={"device":"cpu"},
                    request=dict(op="quantization_study", manifest=str((published/"manifest.json").resolve()), panel=panel))
        if panel != selection:
            step["bindings"] = dict(frozen=dict(kind="step", step=selection, schema="application/json", pointer="/freeze"))
        steps.append(step)
    task = dict(id=design["id"], goal="Compare source mixtures using frozen integer readout heads",
                budget=len(steps), steps=steps)
    (output/"task.json").write_text(json.dumps(task, indent=2), encoding="utf8")


def prepare(prior, design, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix="readout-preparation-") as tmp:
        stage = Path(tmp)/"experiment"
        _prepare(prior, design, stage, output)
        stage.rename(output)
    return output/"manifest.json"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("prior", type=Path)
    p.add_argument("design", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    spec = json.loads(args.design.read_bytes())
    print(prepare(args.prior, spec.get("design",spec), args.output))
