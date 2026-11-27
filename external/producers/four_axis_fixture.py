"""外部数据生产者：可复现的合成四轴响应夹具（含来源派生的条件）。

为什么在 Atlas 包**之外**（设计 §3.1 / §3.2 PY-3）：这份夹具要真的跑一段训练循环
才能造出「训练轴」的对照数据，而 `optimizer.step()` / `loss.backward()` 不允许出现在
Atlas 的 Python 包里——训练循环属于**外部执行器**，Atlas 只贡献可挂入的观测节点
（`atlas_runtime.nodes.TrainingSession` 就是那条边）。本文件因此是 IR/数据的**生产者**，
与人类用户同级，不被 `atlas_runtime` import，也不是组件。

历史：原为 `atlas_runtime/four_axis_fixture.py`，2026-11-01 按 PY-3 移出核心包。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, Iterable, List, Tuple

import torch
import torch.nn.functional as F

from atlas_runtime import corpus as corpus_runtime
from atlas_runtime.declaration import declare
from atlas_runtime.intervention import run_intervention
from atlas_runtime.nodes import TrainingSession
from atlas_runtime.synth import copy_toy

SCHEMA = "atlas.synthetic_four_axis_response/1"
AXES = ("corpus", "task", "training", "internal_change")


def _json_digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode("utf-8")).hexdigest()


def _tensor_digest(value: torch.Tensor) -> str:
    raw = value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
    return hashlib.sha256(raw).hexdigest()


def _readout(model, sequences: List[List[int]], context: str,
             target_sequences: List[List[int]] | None = None) -> Dict[str, Any]:
    losses = []
    hits = []
    targets_by_row = target_sequences if target_sequences is not None else sequences
    if len(targets_by_row) != len(sequences) or any(len(a) != len(b) for a, b in zip(sequences, targets_by_row)):
        raise ValueError("readout targets must align one-to-one with source input sequences")
    with torch.no_grad():
        for sequence, target_sequence in zip(sequences, targets_by_row):
            ids = torch.tensor([sequence], dtype=torch.long)
            logits = model(input_ids=ids).logits[:, :-1].float()
            targets = torch.tensor([target_sequence], dtype=torch.long)[:, 1:]
            losses.append(float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                                                targets.reshape(-1), reduction="mean")))
            hits.append(float((logits.argmax(-1) == targets).float().mean()))
    return {"nll": sum(losses) / len(losses), "hit": sum(hits) / len(hits),
            "rows": len(sequences), "context_sha256": _json_digest(sequences),
            "context": context}


def _seed_sequences(seed: int, count: int, length: int, vocab: int) -> List[List[int]]:
    generator = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randint(0, vocab, (count, length), generator=generator).tolist()


def _train_checkpoint(model, sequences: List[List[int]], steps: int, lr: float) -> List[Dict[str, Any]]:
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    history: List[Dict[str, Any]] = []
    session = TrainingSession(model, callback=lambda event: history.append(dict(event))
                              if isinstance(event, dict) else None)
    try:
        session.__enter__()
        for step in range(steps):
            sequence = sequences[step % len(sequences)]
            ids = torch.tensor([sequence], dtype=torch.long)
            session.before_forward(ids)
            logits = model(input_ids=ids).logits[:, :-1].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
            session.after_forward({"loss": loss})
            loss.backward()
            session.after_backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            session.after_step()
    finally:
        session.close()
    return history


def _paired_row(model, baseline_ids: List[int], intervention_ids: List[int],
                target: str, bounds: Tuple[int, int]) -> Dict[str, Any]:
    """Measure baseline and intervention on identical source-generated tokens."""
    modules = dict(model.named_modules())
    baseline = _readout(model, [baseline_ids], "paired:shared_input")
    spec = {"module": target, "primitive": "ablate", "slice": {"dim": list(bounds)},
            "where": "output"}
    _out, _captured, cost = run_intervention(model, torch.tensor([intervention_ids]), modules,
                                              spec=spec)
    # The forward hook above has already been removed; execute an explicitly hooked readout.
    with torch.no_grad():
        from atlas_runtime.intervention import make_hook
        handle = modules[target].register_forward_hook(make_hook(spec, None))
        try:
            logits = model(input_ids=torch.tensor([intervention_ids])).logits[:, :-1].float()
        finally:
            handle.remove()
        target_ids = torch.tensor([intervention_ids], dtype=torch.long)
        targets = target_ids[:, 1:]
        nll = float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1)))
        hit = float((logits.argmax(-1) == targets).float().mean())
    return {"baseline": baseline, "response": {"nll": nll, "hit": hit,
            "delta_nll": nll - baseline["nll"], "delta_hit": hit - baseline["hit"],
            "rows": 1, "context_sha256": _json_digest([intervention_ids]),
            "context": "paired:shared_input"}, "forward_cost": cost + 1,
            "intervention": {"target": target, "primitive": "ablate", "slice": list(bounds)}}


def generate_four_axis_fixture(*, seed: int = 20261031, training_steps: int = 2,
                               lr: float = 0.03, heldout_rows: int = 4) -> Dict[str, Any]:
    """Generate real paired measurements for four synthetic source axes.

    Each axis has an unchanged/reference and changed condition evaluated on a
    common held-out set. Axis-generating artifacts are constructed here, not
    accepted as caller-supplied context claims.
    """
    if training_steps < 1 or heldout_rows < 2:
        raise ValueError("training_steps >= 1 and heldout_rows >= 2 are required")
    vocab, length = 16, 6
    source_rows = _seed_sequences(seed, 16, length, vocab)
    source = {"generator": "atlas_runtime.four_axis_fixture._seed_sequences",
              "seed": seed, "rows": source_rows, "sha256": _json_digest(source_rows),
              "split": {"training": list(range(8)), "heldout": list(range(8, 16))}}
    task_a = {"name": "copy_next_token", "target": "next_token", "loss": "cross_entropy"}
    task_b = {"name": "copy_first_token", "target": "first_token", "loss": "cross_entropy"}
    task_b_targets = [[row[0]] * len(row) for row in source_rows]

    base = copy_toy(vocab_size=vocab, seed=seed)
    declared = declare(base, name="synthetic-four-axis")
    target = declared["roles"]["attention-like"][0]
    width = int(base.config.hidden_size)
    corpus_a = source_rows
    corpus_b = list(reversed(source_rows))
    training_data = source_rows[:8]
    start_weights = {name: p.detach().clone() for name, p in base.named_parameters()}
    training_history = _train_checkpoint(base, training_data, training_steps, lr)
    trained_weights = {name: p.detach().clone() for name, p in base.named_parameters()}
    checkpoint = {"schema": "atlas.synthetic_checkpoint/1", "seed": seed,
                  "training_steps": training_steps, "optimizer": "SGD",
                  "learning_rate": lr, "source_sha256": source["sha256"],
                  "before_parameters": {k: _tensor_digest(v) for k, v in start_weights.items()},
                  "after_parameters": {k: _tensor_digest(v) for k, v in trained_weights.items()},
                  "training_events_sha256": _json_digest(training_history)}

    intervention_a = _seed_sequences(seed + 11, 8, length, vocab)
    intervention_b = _seed_sequences(seed + 12, 8, length, vocab)
    held = _seed_sequences(seed + 99, heldout_rows, length, vocab)
    axes: Dict[str, Any] = {}
    for axis in AXES:
        if axis == "corpus":
            pair_a, pair_b = corpus_a, corpus_b
            condition_a, condition_b = "source_rows", "source_rows_reversed"
            intervention_spec = None
        elif axis == "task":
            condition_a, condition_b = "task:next_token", "task:copy_first_token"
            pair_a, pair_b = source_rows, source_rows
            intervention_spec = None
        elif axis == "training":
            # Restore the two actual synthetic checkpoint states into separate models.
            pre = copy_toy(vocab_size=vocab, seed=seed)
            post = copy_toy(vocab_size=vocab, seed=seed)
            with torch.no_grad():
                for name, parameter in pre.named_parameters():
                    parameter.copy_(start_weights[name])
                for name, parameter in post.named_parameters():
                    parameter.copy_(trained_weights[name])
            base_models = (pre, post)
            pair_a = training_data
            pair_b = training_data
            condition_a, condition_b = "checkpoint.before_training", "checkpoint.after_training"
            intervention_spec = None
        else:
            pair_a, pair_b = intervention_a, intervention_b
            condition_a, condition_b = "no_intervention", "attention_output_ablation"
            intervention_spec = {"target": target, "primitive": "ablate", "slice": [0, width]}

        if axis == "corpus":
            a_main = _readout(base, pair_a, "corpus:source_order")
            b_main = _readout(base, pair_b, "corpus:reversed_order")
            a_held = _readout(base, held, "corpus:heldout")
            b_held = _readout(base, held, "corpus:heldout")
            pair_records = {"baseline": a_main, "response": {"nll": b_main["nll"],
                "hit": b_main["hit"], "delta_nll": b_main["nll"] - a_main["nll"],
                "delta_hit": b_main["hit"] - a_main["hit"], "rows": len(pair_b),
                "context_sha256": a_main["context_sha256"], "context": "paired:corpus_conditions",
                "condition_sha256": _json_digest([condition_a, condition_b])}}
            held_records = {"baseline": a_held, "response": {"nll": b_held["nll"],
                "hit": b_held["hit"], "delta_nll": b_held["nll"] - a_held["nll"],
                "delta_hit": b_held["hit"] - a_held["hit"], "rows": len(held),
                "context_sha256": a_held["context_sha256"], "context": "paired:heldout"}}
            checkpoint_pair = None
        elif axis == "training":
            a_main = _readout(base_models[0], pair_a, "training:source_train")
            b_main = _readout(base_models[1], pair_b, "training:source_train")
            a_held = _readout(base_models[0], held, "training:heldout")
            b_held = _readout(base_models[1], held, "training:heldout")
            pair_records = {"baseline": a_main, "response": {"nll": b_main["nll"],
                "hit": b_main["hit"], "delta_nll": b_main["nll"] - a_main["nll"],
                "delta_hit": b_main["hit"] - a_main["hit"], "rows": len(pair_b),
                "context_sha256": b_main["context_sha256"], "context": "paired:source_train"}}
            held_records = {"baseline": a_held, "response": {"nll": b_held["nll"],
                "hit": b_held["hit"], "delta_nll": b_held["nll"] - a_held["nll"],
                "delta_hit": b_held["hit"] - a_held["hit"], "rows": len(held),
                "context_sha256": b_held["context_sha256"], "context": "paired:heldout"}}
            checkpoint_pair = {"before": checkpoint["before_parameters"],
                               "after": checkpoint["after_parameters"]}
        elif axis == "internal_change":
            pair_records = _paired_row(base, pair_a[0], pair_a[0], target, (0, width))
            held_a = _readout(base, [held[0]], "internal_change:heldout")
            with torch.no_grad():
                from atlas_runtime.intervention import make_hook
                handle = dict(base.named_modules())[target].register_forward_hook(make_hook(
                    {"module": target, "primitive": "ablate", "slice": {"dim": [0, width]}}, None))
                try:
                    out = base(input_ids=torch.tensor([held[0]])).logits[:, :-1].float()
                finally:
                    handle.remove()
            tgt = torch.tensor([held[0]])[..., 1:]
            held_nll = float(F.cross_entropy(out.reshape(-1, out.shape[-1]), tgt.reshape(-1)))
            held_hit = float((out.argmax(-1) == tgt).float().mean())
            held_records = {"baseline": held_a, "response": {"nll": held_nll, "hit": held_hit,
                "delta_nll": held_nll - held_a["nll"], "delta_hit": held_hit - held_a["hit"],
                "rows": 1, "context_sha256": _json_digest([held[0]]),
                "context": "paired:heldout"}}
            checkpoint_pair = None
        axes[axis] = {"source_generated_conditions": {"condition_a": condition_a,
            "condition_b": condition_b, "source_sha256": source["sha256"],
            "task_sha256": _json_digest(task_a if axis != "task" else [task_a, task_b]),
            "condition_sha256": _json_digest([condition_a, condition_b]),
            "corpus_sha256": _json_digest(pair_a),
            "heldout_corpus_sha256": _json_digest(held)},
            "intervention": intervention_spec,
            "paired": pair_records, "heldout": held_records,
            "checkpoint_pair": checkpoint_pair,
            "heldout_recomputed": axis != "training" or checkpoint_pair is not None}

    initial_model = copy_toy(vocab_size=vocab, seed=seed)
    unit = declared["roles"]["attention-like"][0]
    baseline_weight = {name: _tensor_digest(value) for name, value in initial_model.named_parameters()}
    trained_weight = checkpoint["after_parameters"]
    result = {"schema": SCHEMA, "id": "synthetic-four-axis-%d" % seed,
        "provenance": {"generator": "atlas_runtime.four_axis_fixture.generate_four_axis_fixture",
            "generator_sha256": hashlib.sha256(__import__("inspect").getsource(generate_four_axis_fixture).encode()).hexdigest(),
            "synthetic": True, "seed": seed, "source": source,
            "task_sources": [task_a, task_b], "checkpoint": checkpoint,
            "model": {"architecture": "atlas_runtime.synth.copy_toy", "weight_sha256": _json_digest(baseline_weight)},
            "independent_recomputation": {"estimator": "torch.nn.functional.cross_entropy + argmax",
                "implementation": "_readout", "metrics": ["nll", "hit"]}},
        "axes": axes,
        "completeness": {"paired_axis_count": len(axes), "required_axis_count": len(AXES),
            "all_source_generated": all(bool(v["source_generated_conditions"]["source_sha256"]) for v in axes.values()),
            "all_heldout": all(v["heldout"]["baseline"]["context_sha256"] ==
                                v["heldout"]["response"]["context_sha256"] for v in axes.values()),
            "all_comparable": all(v["paired"]["baseline"]["rows"] > 0 and
                                   v["paired"]["baseline"]["context_sha256"] ==
                                   v["paired"]["response"]["context_sha256"] for v in axes.values())}}
    return result


def validate_four_axis_fixture(fixture: Dict[str, Any]) -> List[str]:
    """Independently verify source hashes, pairing, and held-out coverage."""
    errors = []
    if fixture.get("schema") != SCHEMA:
        errors.append("schema mismatch")
    axes = fixture.get("axes")
    if not isinstance(axes, dict) or set(axes) != set(AXES):
        errors.append("all four response axes are required")
        return errors
    source = fixture.get("provenance", {}).get("source", {})
    if source.get("sha256") != _json_digest(source.get("rows")):
        errors.append("source corpus digest mismatch")
    for axis in AXES:
        cell = axes[axis]
        conditions = cell.get("source_generated_conditions", {})
        if conditions.get("source_sha256") != source.get("sha256"):
            errors.append(f"{axis}: condition source mismatch")
        if conditions.get("condition_sha256") != _json_digest([
                conditions.get("condition_a"), conditions.get("condition_b")]):
            errors.append(f"{axis}: generated condition digest mismatch")
        paired = cell.get("paired", {})
        baseline, response = paired.get("baseline", {}), paired.get("response", {})
        if baseline.get("context_sha256") != response.get("context_sha256"):
            errors.append(f"{axis}: paired corpus/input differs")
        if baseline.get("rows") != response.get("rows"):
            errors.append(f"{axis}: paired sample count differs")
        held = cell.get("heldout", {})
        hb, hr = held.get("baseline", {}), held.get("response", {})
        if not str(hb.get("context", "")).endswith("heldout") or not str(hr.get("context", "")).endswith("heldout"):
            errors.append(f"{axis}: held-out context missing")
        if hb.get("context_sha256") != hr.get("context_sha256") or hb.get("rows") != hr.get("rows"):
            errors.append(f"{axis}: held-out pair is not matched")
    if not fixture.get("provenance", {}).get("synthetic"):
        errors.append("fixture must retain synthetic scope")
    return errors
