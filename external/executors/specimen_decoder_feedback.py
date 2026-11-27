"""Apply Atlas readout proposals to an archived decoder and return measured child logits."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import torch

from . import specimen_decoder as decoder
from .specimen_retention import read_json, save, tensor
from .specimen_trajectory import digest, encode, invoke


def probe(index, tokens, features, logits):
    answer, = decoder.task(tokens)
    return {"id": f"old:{index}", "features": features.tolist(),
            "logits": logits.tolist(), "answer": answer}


def observe(model, head, prompts):
    with torch.no_grad():
        model.lm_head.weight.copy_(head)
    return decoder.observe(model, prompts)


def source(args):
    study = read_json(args.duel / "study.json")
    recipe = read_json(args.duel / "recipe.json")
    entry = next(item for item in study["transfer"] if item["spec"]["seed"] == args.model_seed)
    spec = entry["spec"]
    snapshot = args.duel / f"{spec['family']}-{spec['seed']}-parent.pt"
    model, body = decoder.load_routed(spec, recipe, snapshot)
    if body != entry["body"]:
        raise ValueError("the loaded decoder has a different body identity from its study")
    head = tensor(entry["arms"][args.arm]["head"])
    acquired = [i for i, row in enumerate(entry["sealed_old"])
                if i != args.target_index and row["parent_mass"] >= recipe["minimum_old_parent_mass"]]
    panel = [args.target_index, *acquired]
    prompts = [tuple(entry["sealed_old"][i]["tokens"]) for i in panel]
    features, logits = observe(model, head, prompts)
    target, *old = [probe(i, tokens, x, z) for i, tokens, x, z in zip(panel, prompts, features, logits, strict=True)]
    frame = decoder.checkpoint(body, head)
    identity = torch.eye(head.shape[1] // 2, dtype=head.dtype)
    request = {"schema": "atlas.readout_step_request/1", "run_id": digest([frame, panel]),
               "frame": body, "checkpoint": frame, "reference_checkpoint": frame, "split": "post_unseal",
               "target": target, "anchors": [{"probe": row, "reference_logits": row["logits"],
                  "loss_limit": recipe["retention_band"]} for row in old],
               "preserve_rows": torch.cat((identity, identity), dim=1).tolist(), "fixed_anchors": [],
               "direction": read_json(args.direction) if args.direction else None, "caliber": read_json(args.caliber),
               "provenance": f"{snapshot}; {args.duel / 'study.json'}; live CPU float64 forward"}
    return model, head, prompts, request


def measure_logits(model, head, prompts, ids):
    _, logits = observe(model, head, [prompts[name] for name in ids])
    return {name: row.tolist() for name, row in zip(ids, logits, strict=True)}


def observe_child(process, receipts, model, head, proposal, prompts, observation, index, args):
    target = proposal["request"]["target"]["id"]
    batch = list(prompts)
    if args.initial_probe_budget is not None:
        order = dict.fromkeys([target, *proposal["value"]["limiting_anchors"], *prompts])
        batch = list(order)[:args.initial_probe_budget]
    readings = measure_logits(model, head, prompts, batch)
    for phase in ("initial", "additional"):
        observation["readings"] = [{"id": name, "logits": readings[name]} for name in prompts if name in readings]
        feedback = invoke(process, receipts, "recursion.dynamic_feedback", {"proposal": proposal, "request": observation})
        if feedback["value"]["status"] != "missing" or phase == "additional":
            return feedback
        save(args.out / f"partial-{index}.json", feedback)
        needs = feedback["value"]["next_observations"]
        missing = [name for need in needs if need["kind"] == "child_logits" for name in need["probes"]]
        readings.update(measure_logits(model, head, prompts, missing))


def apply_steps(process, receipts, events, model, parent, prompts, request, args):
    proposal = invoke(process, receipts, "recursion.readout_step", {"request": request})
    ids = [request["target"]["id"], *(anchor["probe"]["id"] for anchor in request["anchors"])]
    probes = dict(zip(ids, prompts, strict=True))
    head = parent
    run = []
    for index in range(args.rounds):
        value = proposal["value"]
        save(args.out / f"step-{index}.json", proposal)
        if value["step"] is None:
            break
        # The only model mutation is here in the external executor.
        head = head + value["step"] * tensor(value["direction"])
        checkpoint = decoder.checkpoint(request["frame"], head)
        observation = {"schema": "atlas.dynamic_feedback_request/1",
                       "proposal_digest": proposal["proposal_digest"], "frame": request["frame"],
                       "parent_checkpoint": proposal["request"]["checkpoint"], "child_checkpoint": checkpoint,
                       "applied_step": value["step"],
                       "additional_anchor_budget": args.additional_anchor_budget,
                       "provenance": f"independent PyTorch terminal logits at {checkpoint}"}
        feedback = observe_child(process, receipts, model, head, proposal, probes, observation, index, args)
        save(args.out / f"observation-{index}.json", observation)
        save(args.out / f"feedback-{index}.json", feedback)
        state = feedback["value"]
        target_logits = next(row["logits"] for row in observation["readings"] if row["id"] == ids[0])
        frame = {"parent": observation["parent_checkpoint"], "child": checkpoint,
                 "step": value["step"], "limiting_anchors": value["limiting_anchors"],
                 "added_anchors": state["added_anchors"], "status": state["status"],
                 "target_probability": tensor(target_logits).softmax(dim=0)[request["target"]["answer"]].item(),
                 "report_digest": feedback["report_digest"]}
        run.append(frame)
        events.write(encode(frame) + "\n")
        events.flush()
        proposal = state["next"]
        if proposal is None:
            break
    return head, run


def summarize(model, parent, head, prompts, request, args):
    old_before, _ = decoder.measure(model, parent, prompts)
    old_after, _ = decoder.measure(model, head, prompts)
    new = decoder.panel(args.novel_panel_seed, args.novel_examples_per_layout, decoder.NEW, decoder.SEALED)
    new_before, _ = decoder.measure(model, parent, new)
    new_after, _ = decoder.measure(model, head, new)
    generation = [{"prefix": prefix, "token": token, "logits": logits.tolist()}
                  for prefix, logits, token in decoder.decode(model, parent, new[0], args.generation_steps)]
    new_generation = [{"prefix": prefix, "token": token, "logits": logits.tolist()}
                      for prefix, logits, token in decoder.decode(model, head, new[0], args.generation_steps)]
    return {"target": request["target"]["id"], "before": old_before[0].item(), "after": old_after[0].item(),
            "acquired_old": len(prompts) - 1,
            "max_old_loss_nats": (old_before[1:] / old_after[1:]).log().max().item(),
            "novel_new": len(new), "max_new_mass_shift": (new_before - new_after).abs().max().item(),
            "parent_generation": generation, "child_generation": new_generation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("atlas", "duel", "out", "caliber"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--direction", type=Path, help="supplied head direction in action-by-feature order")
    parser.add_argument("--initial-probe-budget", type=int,
                        help="measure this many child probes first, then collect Atlas's requested logits")
    parser.add_argument("--arm", required=True)
    for name in ("model-seed", "target-index", "rounds", "additional-anchor-budget", "novel-panel-seed",
                 "novel-examples-per-layout", "generation-steps"):
        parser.add_argument(f"--{name}", type=int, required=True)
    args = parser.parse_args()
    if args.initial_probe_budget is not None and args.initial_probe_budget < 1:
        parser.error("--initial-probe-budget must include at least the target")
    model, parent, prompts, request = source(args)
    args.out.mkdir(parents=True, exist_ok=True)
    save(args.out / "request.json", request)
    with (args.out / "receipts.ndjson").open("w", encoding="utf-8", newline="\n") as receipts, (
        args.out / "events.ndjson"
    ).open("w", encoding="utf-8", newline="\n") as events, subprocess.Popen(
        [str(args.atlas.resolve()), "component", "invoke", "--stream"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8"
    ) as process:
        head, frames = apply_steps(process, receipts, events, model, parent, prompts, request, args)
        process.stdin.close()
        if process.wait() != 0:
            raise RuntimeError("Atlas component connection failed")
    checkpoint = decoder.checkpoint(request["frame"], head)
    save(args.out / "head.json", {"frame": request["frame"], "parent": request["checkpoint"],
                                 "checkpoint": checkpoint, "head": head.tolist()})
    save(args.out / "study.json", {"checkpoint": checkpoint, "frames": frames,
                                  **summarize(model, parent, head, prompts, request, args)})


if __name__ == "__main__":
    main()
