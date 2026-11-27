"""Select measured quantized readouts and score the frozen choices on subsequent panels.

A manifest or case may opt into `mixture_selection` with a choice of `nominal`
or `robust` and the source proportions and intervals accepted by mixture_selection.select.
A panel may map names to artifacts in `sources`, or label its sequence hashes in
`sequence_sources`. An observation is the mean full-vocabulary KL across one
sequence's positions. Source mixtures therefore weight complete requests, even
when the source files have different sequence lengths.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load

from .specimens.quantized_readout import compare


def _read(root, artifact):
    data = (root / artifact["path"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != artifact["sha256"]:
        raise ValueError(f"artifact changed: {artifact['path']}")
    return load(data)


def sequence_ids(tokens):
    if tokens.ndim != 2 or tokens.dtype != torch.int64:
        raise ValueError("each sequence needs its original integer token IDs")
    return [hashlib.sha256(row.cpu().numpy().astype("<i8").tobytes()).hexdigest() for row in tokens]


def _paired_difference(trial, control, draws, seed):
    delta = (trial - control).numpy()
    output = {"mean_delta_kl_nats": float(delta.mean()), "sequences": len(delta)}
    if draws:
        rng = np.random.default_rng(seed)
        means = [rng.choice(delta, len(delta), replace=True).mean() for _ in range(draws)]
        output["paired_sequence_bootstrap_95"] = np.quantile(means, [.025, .975]).tolist()
    return output


def _panel_batches(root, descriptor):
    """Read each source at its native sequence length, or one conventional shared tensor."""
    if "sources" in descriptor:
        parts = descriptor["sources"]
        if ("path" in descriptor or "sequence_sources" in descriptor or not isinstance(parts, dict) or not parts
                or any(not isinstance(s, str) or not s for s in parts)):
            raise ValueError("a grouped panel needs named source artifacts")
    else:
        parts = {None: descriptor}
    batches, ids, labels = [], [], []
    for source, artifact in parts.items():
        data = _read(root, artifact)
        tokens, x, logits = data["tokens"], data["inputs"], data["logits"]
        batch_ids = sequence_ids(tokens)
        if tokens.shape != x.shape[:2] or not batch_ids:
            raise ValueError("panel needs distinct, token-aligned sequences")
        if source is not None:
            labels.extend([source]*len(batch_ids))
        elif "sequence_sources" in descriptor:
            named = descriptor["sequence_sources"]
            if not isinstance(named, dict) or set(named) != set(batch_ids):
                raise ValueError("sequence_sources must label the measured sequence hashes exactly")
            labels.extend(named[i] for i in batch_ids)
        ids.extend(batch_ids)
        batches.append((source, x, logits))
    if len(set(ids)) != len(ids):
        raise ValueError("panel needs distinct, token-aligned sequences")
    return batches, ids, labels


def _measure_arm(batches, parent, tensors, arm):
    measurements = [compare(x, parent, logits, tensors, arm) for _,x,logits in batches]
    if len(measurements) == 1:
        return measurements[0]
    per_sequence = torch.cat([v for _,v in measurements])
    # Preserve local diagnostics per source even when sequence lengths differ.
    score = dict(mean_kl_nats=float(per_sequence.mean()), worst_sequence_kl_nats=float(per_sequence.max()),
                 tensor_bytes=measurements[0][0]["tensor_bytes"],
                 source_metrics={b[0]:m[0] for b,m in zip(batches,measurements)})
    return score, per_sequence


@torch.no_grad()
def measure(request, *, expected_selection=None):
    source = Path(request["manifest"])
    raw = source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    spec = json.loads(raw)
    panel = request["panel"]
    selection = panel == spec["selection_panel"]
    if expected_selection is not None and selection != expected_selection:
        raise ValueError("quantization mode does not match the manifest panel role")
    frozen = request.get("frozen")
    if selection and frozen is not None:
        raise ValueError("selection takes fresh measurements")
    if not selection and (not frozen or frozen["manifest_sha256"] != digest):
        raise ValueError("audit requires the selection frozen for this manifest")
    decisions, rows = {}, []
    calls = reference_calls = 0
    for case in spec["cases"]:
        name = case["id"]
        if name in decisions:
            raise ValueError(f"repeated specimen ID {name}")
        batches, ids, labels = _panel_batches(source.parent, case["panels"][panel])
        parent = _read(source.parent, case["parent"])["weight"]
        excluded = set(case["training_sequences"])
        excluded.update(case.get("excluded_sequences", ()))
        if not selection:
            excluded.update(frozen["cases"][name]["selection_sequences"])
        if excluded.intersection(ids):
            raise ValueError("panel contains a training or selection sequence")
        scores, vectors = {}, {}
        for arm in case["candidates"]:
            key = arm["id"]
            if key in scores:
                raise ValueError(f"repeated candidate ID {key}")
            scores[key], vectors[key] = _measure_arm(batches, parent, _read(source.parent, arm), arm)
            calls += len(batches)
        for arm in case["candidates"]:
            control = arm.get("compare_to")
            if control is not None:
                scores[arm["id"]]["comparison"] = _paired_difference(
                    vectors[arm["id"]], vectors[control], spec.get("bootstrap_draws", 0), spec["seed"])
        options = case.get("mixture_selection", spec.get("mixture_selection"))
        limit = case.get("max_head_bytes")
        extra = {}
        if options is not None:
            from .mixture_selection_readout import evaluate
            previous = None if selection else frozen["cases"][name]
            info, choices = evaluate(options, labels, vectors, scores, limit, previous)
            if all(a is not None for a in choices.values()):
                paired = {}
                for s in info["source_counts"]:
                    positions = [i for i,label in enumerate(labels) if label == s]
                    paired[s] = _paired_difference(vectors[choices["robust"]][positions],
                                                   vectors[choices["nominal"]][positions],
                                                   spec.get("bootstrap_draws", 0), spec["seed"])
                info["robust_minus_nominal_by_source"] = paired
            extra["mixture_selection"] = info
            winner = choices[info["choice"]]
            if selection:
                decisions[name] = dict(candidate=winner, selection_sequences=ids, mixture_candidates=choices,
                                       mixture_sources=sorted(info["source_counts"]))
            else:
                decisions[name] = previous
        elif selection:
            eligible = [key for key, score in scores.items() if limit is None or score["tensor_bytes"] <= limit]
            winner = min(eligible, key=lambda k: (scores[k]["mean_kl_nats"], scores[k]["tensor_bytes"], k),
                         default=None)
            decisions[name] = dict(candidate=winner, selection_sequences=ids)
        else:
            decisions[name] = frozen["cases"][name]
            winner = decisions[name]["candidate"]
        rows.append(dict(id=name, selected=winner, scores=scores, sequences=len(ids),
                         positions=sum(z.shape[0]*z.shape[1] for _,_,z in batches), vocabulary=parent.shape[0],
                         reference_replay_max_abs=max(float((x @ parent.T - z).abs().max()) for _,x,z in batches),
                         **extra))
        reference_calls += len(batches)
    report = dict(panel=panel, cases=rows, candidate_head_calls=calls, reference_head_calls=reference_calls,
                  head_calls=calls + reference_calls, emitted_tokens=0)
    if selection:
        report["freeze"] = dict(manifest_sha256=digest, cases=decisions)
    return report
