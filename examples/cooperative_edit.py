"""Run a declared corpus study through the public Atlas Agent; use an existing workspace host."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import time
import uuid


def inline(schema, value):
    return {"kind": "inline", "value": {"schema": schema, "value": value}}


def previous(step, schema):
    return {"kind": "step", "step": step, "pointer": "", "schema": schema}


def token_stream(chapters, vocab):
    raw = bytearray(b"ATLSTREAM1" + struct.pack("<II", len(chapters), vocab))
    for ids in chapters:
        raw.extend(struct.pack("<I", len(ids)))
        for token in ids:
            raw.extend(struct.pack("<I", token))
    return {
        "schema": "atlas.token_stream/1",
        "chapters": chapters,
        "vocab_size": vocab,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "n_bytes": len(raw),
    }


def reference_steps(spec, state, name):
    rows = spec["cases"]
    chapters = [row["tokens"] for row in rows]
    train = sum(r["split"] == "fit" for r in rows)
    if any((i < train) != (r["split"] == "fit") for i, r in enumerate(rows)):
        raise ValueError("fit chapters must precede all evaluation chapters")
    stream = token_stream(chapters, spec["vocab_size"])
    identity = {
        "model_id": state["model"],
        "weight_hash": state["base_model_digest"],
        "declaration_hash": spec["declaration_hash"],
        "corpus_id": spec["id"],
        "corpus_path": spec["source"],
        "corpus_fingerprint": stream["sha256"],
        "tokenizer_id": spec["tokenizer_id"],
        "train_chapters": train,
        "holdout_chapters": len(rows) - train,
    }
    controls = spec["reference"]
    time_id = spec["created_at"]
    trajectory = {
        **identity,
        "order": controls["trajectory_order"],
        "threshold": controls["threshold"],
        "cap": controls["cap"],
        "min_separation": controls["min_separation"],
        "bootstrap_resamples": controls["bootstrap_resamples"],
        "created_at": time_id,
    }

    def invoke(step, op, inputs):
        return {"id": step, "kind": "invoke", "invocation": {"operation": op, "inputs": inputs}}

    token_input = inline(stream["schema"], stream)
    steps = [
        invoke(
            "trajectory",
            "prescribe.ideal_traj",
            {"request": inline("atlas.ideal_traj_request/1", trajectory), "stream": token_input},
        )
    ]
    frozen = previous("trajectory", "atlas.ideal_traj/1")
    ideal = {
        "order": controls["model_order"],
        "bootstrap_resamples": controls["bootstrap_resamples"],
        "created_at": time_id,
    }
    steps.append(
        invoke(
            "ideal",
            "prescribe.ideal",
            {
                "request": inline("atlas.ideal_request/1", ideal),
                "stream": token_input,
                "ideal_traj": frozen,
            },
        )
    )
    num_rounds = max(row.get("round", 0) for row in rows)
    if num_rounds < 1:
        raise ValueError("provide an independent audit panel for each round")
    for rnd in range(1, num_rounds + 1):
        cases = []
        for chapter, row in enumerate(rows):
            if row["split"] == "audit" and row["round"] != rnd:
                continue
            case = {k: row[k] for k in ("id", "split", "role", "group", "position", "weight", "target")}
            cases.append({**case, "chapter": chapter})
        recipe = {
            "schema": "atlas.cooperative_edit_recipe/1",
            "id": name,
            "source": spec["source"],
            "cases": cases,
            **{k: spec[k] for k in ("regions", "search", "policy", "budget")},
        }
        steps.append(
            invoke(
                f"study-{rnd}",
                "prescribe.edit_study",
                {
                    "recipe": inline(recipe["schema"], recipe),
                    "stream": token_input,
                    "ideal": previous("ideal", "atlas.ideal/1"),
                    "ideal_traj": frozen,
                },
            )
        )
    return steps, num_rounds


class Agent:
    def __init__(self, atlas, root=None):
        self.atlas = str(Path(atlas).resolve())
        self.root = ["--root", str(Path(root).resolve())] if root else []

    def command(self, *args, data=None):
        result = subprocess.run(
            [self.atlas, "agent", *args, *self.root, "--json"],
            input=None if data is None else json.dumps(data, allow_nan=False),
            text=True,
            encoding="utf-8",
            capture_output=True,
        )
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout)
        return json.loads(result.stdout)

    def live(self, action, **kw):
        return self.command("live", "-", data={"action": action, **kw})

    def wait(self, task_id, timeout):
        deadline = time.monotonic() + timeout
        while True:
            task = self.command("show", task_id)
            if task["status"] == "completed":
                return task
            if task["status"] not in ("ready", "running") or time.monotonic() > deadline:
                raise RuntimeError(json.dumps(task, ensure_ascii=False)[-8000:])
            time.sleep(0.25)


def boundary(state):
    return dict(
        session=state["session"], expected_position=state["position"], expected_revision=state["revision"]
    )


def write_json(path, value):
    path.write_text(
        json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def run(atlas, root, model, spec, out, *, device="cpu", timeout=300, include_logits=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    agent = Agent(atlas, root)
    name = spec["id"] + "-" + uuid.uuid4().hex[:12]
    setup_id, cycle_id = name + "-references", name + "-cycle"
    state = agent.live(
        "open",
        model=model,
        input_ids=spec["prompt"],
        device=device,
        fingerprint_chunk_bytes=spec["fingerprint_chunk_bytes"],
        observe=spec.get("observe"),
    )
    try:
        # Generate first; the entire research loop below stays at that acknowledged token boundary.
        state = agent.live("step", **boundary(state))
        steps, rounds = reference_steps(spec, state, name)
        setup = {
            "schema": "atlas.agent_task_request/1",
            "id": setup_id,
            "goal": "Bind the frozen corpus references to this checkpoint",
            "budget": len(steps),
            "steps": steps,
        }
        write_json(out / "reference-task.json", setup)
        agent.command("create", "-", data=setup)
        references = agent.command("run", setup_id)
        if references["status"] != "completed":
            raise RuntimeError(json.dumps(references, ensure_ascii=False)[-8000:])
        results = {s["id"]: s["attempts"][-1] for s in references["steps"]}
        bindings = [results[f"study-{n + 1}"]["binding"] for n in range(rounds)]
        cycle = {
            "schema": "atlas.cooperative_edit_cycle/1",
            "id": cycle_id,
            "goal": spec["goal"],
            **boundary(state),
            "rounds": bindings,
            "save_patches": True,
            "max_forwards": sum(spec["budget"]["max_forwards"] for _ in bindings),
            "max_backwards": sum(spec["budget"]["max_backwards"] for _ in bindings),
        }
        write_json(out / "cycle.json", cycle)
        agent.command("evolve", "-", data=cycle)
        task = agent.wait(cycle_id, timeout)
        write_json(out / "cycle-task.json", task)
        patches = []
        for n in range(1, task["evolution"]["adopted"] + 1):
            result = agent.command("result", cycle_id, f"adopt-{n}", "--value")
            patches.append(result["patch"])
            write_json(out / f"patch-{n}.json", patches[-1])
        current = agent.live("status", session=state["session"])
        if current["position"] != state["position"]:
            raise RuntimeError("research unexpectedly advanced generation")
        next_state = agent.live("step", **boundary(current), include_logits=include_logits)
        summary = {
            "task": cycle_id,
            "reference_task": setup_id,
            "model": model,
            "initial_revision": state["revision"],
            "position_during_research": current["position"],
            "evolution": task["evolution"],
            "next_token": next_state["token"],
            "next_revision": next_state["revision"],
            "weight_chain": next_state["weight_chain"],
            "patches": [p["id"] for p in patches],
            "base_model_digest": state["base_model_digest"],
        }
        write_json(out / "summary.json", summary)
        return summary, next_state, patches
    finally:
        current = agent.live("status", session=state["session"])
        agent.live("close", **boundary(current))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--model", type=Path, required=True, help="directory containing the chosen local checkpoint"
    )
    parser.add_argument(
        "--study", type=Path, default=Path(__file__).with_name("cooperative-tinystories.json")
    )
    parser.add_argument("--out", type=Path, required=True, help="new directory for experiment receipts")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    spec = json.loads(args.study.read_text(encoding="utf-8"))
    for field, filename in (("declaration_hash", "config.json"), ("tokenizer_id", "tokenizer.json")):
        identity = spec[field]
        if (
            identity.startswith("sha256:")
            and identity != "sha256:" + hashlib.sha256((args.model / filename).read_bytes()).hexdigest()
        ):
            parser.error(f"{filename} does not match the study's recorded identity")
    result, _, _ = run(
        args.atlas, args.root, "hf:" + str(args.model.resolve()), spec, args.out, device=args.device
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
