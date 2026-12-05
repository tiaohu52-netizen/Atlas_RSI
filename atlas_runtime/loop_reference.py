"""Score two fixed weight states on external reference tokens under the same execution plan."""

import hashlib
import inspect
import json
import math
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import torch
from torch.nn import functional as F

from .contract.generated import schema_id
from .cooperative_lineage import digest
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .cooperative_study import integer, number, text
from .loop_campaign_state import frozen_versions
from .loop_internal import Boundary
from .loop_layout import FixedLoopPlans
from .loop_reference_stats import summarize
from .loop_weight_edit import resident_model
from .model_identity import state_sha256
from .nodes.generation import _split_output


def check_tokenizer(raw):
    from .adapters import adapter_for
    spec = text(raw["model"], "model")
    source = adapter_for(spec).location or spec
    assets = raw["tokenizer"]
    if not isinstance(assets, dict) or not assets:
        raise ValueError(
            "external token IDs require the identity of the tokenizer that produced them"
        )
    for name, expected in assets.items():
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError("tokenizer assets must be relative to their checkpoint")
        if Path(source).is_dir():
            path = Path(source) / name
        else:
            from transformers.utils.hub import cached_file

            path = Path(cached_file(source, name, local_files_only=True))
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"external target tokenizer differs from the model tokenizer: {name}")


def load_cases(raw):
    protocol = raw["protocol"]
    for k in (
        "max_elements",
        "max_regions",
        "fingerprint_chunk_bytes",
        "position_chunk",
        "loop_count",
    ):
        integer(raw[k], 1, k)
    integer(protocol["bootstrap_draws"], 2, "bootstrap_draws")
    integer(protocol["bootstrap_seed"], 0, "bootstrap_seed")
    if (
        not 0 < number(protocol["confidence"], "confidence") < 1
        or raw["loop_count"] != protocol["loop_count"]
    ):
        raise ValueError("invalid confidence or inconsistent fixed loop count")
    names = [v["name"] for v in raw["versions"]]
    expected = [protocol["reference_version"], protocol["candidate_version"]]
    if (
        len(names) != 2
        or set(names) != set(expected)
        or len(set(names)) != 2
        or "root" in names
        or len({raw["root_digest"], *(v["digest"] for v in raw["versions"])}) != 3
    ):
        raise ValueError(
            "supply two different frozen edited weights and identify their comparison order"
        )
    if any(
        v["patch"]["base_model_digest"] != raw["root_digest"]
        or v["patch"]["parent_chain"] != raw["root_digest"]
        for v in raw["versions"]
    ):
        raise ValueError("external comparison requires original-relative verified patches")
    return read_external_rows(raw["reference_corpus"], raw["sources"])


def read_external_rows(corpus, sources):
    rows = []
    hasher = hashlib.sha256()
    ids = set()
    units = set()
    source_rows = set()
    with Path(corpus["path"]).open("rb") as src:
        for line in src:
            hasher.update(line)
            r = json.loads(line)
            identity = text(r["id"], "example id")
            unit = (text(r["panel"], "panel"), text(r["unit"], "independent unit"))
            coordinate = (text(r["file"], "file"), integer(r["row"], 0, "source row"))
            text(r["group"], "stratum")
            if identity in ids or unit in units or coordinate in source_rows:
                raise ValueError("duplicate example, source row or paired unit")
            if coordinate[0] not in sources:
                raise ValueError("missing reference source identity")
            for key in ("prefix_ids", "target_ids"):
                values = r[key]
                if (
                    not isinstance(values, list)
                    or not values
                    or any(type(x) is not int or x < 0 for x in values)
                ):
                    raise ValueError(f"require nonempty, valid external {key}")
            ids.add(identity)
            units.add(unit)
            source_rows.add(coordinate)
            rows.append(r)
    if not rows or hasher.hexdigest() != corpus["sha256"]:
        raise ValueError(
            "frozen reference token manifest is empty or differs from its source digest"
        )
    return rows


def reference_logits(model, device, prefix, target, keep_tail):
    # The last prompt position predicts the first reference token. The final target is never
    # fed to a forward solely to score itself. The same causal alignment applies to raw prose.
    ids = torch.tensor([prefix + target[:-1]], device=device, dtype=torch.long)
    kwargs = {"input_ids": ids, "use_cache": False, "return_dict": True}
    if keep_tail:
        kwargs["logits_to_keep"] = len(target)
    output = model(**kwargs)
    logits, _, _ = _split_output(output)
    if (
        not torch.is_tensor(logits)
        or logits.ndim != 3
        or logits.shape[0] != 1
        or logits.shape[1] not in (len(target), ids.shape[1])
    ):
        raise NotImplementedError(
            "needs_backend: official causal forward must expose logits for all requested target positions"
        )
    logits = logits[0, -len(target) :]
    if max(target) >= logits.shape[-1]:
        raise ValueError("target is outside the measured vocabulary")
    return logits


def score(model, device, prefix, target, position_chunk, keep_tail):
    logits = reference_logits(model, device, prefix, target, keep_tail)
    return target_loss(logits, target, position_chunk), logits.shape[-1]


def target_loss(logits, target, position_chunk):
    labels = torch.tensor(target, device=logits.device, dtype=torch.long)
    parts = [
        F.cross_entropy(
            logits[i : i + position_chunk].float(), labels[i : i + position_chunk], reduction="none"
        )
        for i in range(0, len(target), position_chunk)
    ]
    values = torch.cat(parts).tolist()
    if not all(math.isfinite(v) and v >= 0 for v in values):
        raise ValueError("nonfinite external reference loss")
    loss_sum = math.fsum(values)
    return dict(
        position_nll_nats=values, sum_nll_nats=loss_sum, mean_nll_nats=loss_sum / len(target)
    )


@torch.no_grad()
def measure(live, rows, raw, emit=None):
    boundary = Boundary(live.model, live.device)
    plans = FixedLoopPlans(live.model)
    protocol = raw["protocol"]
    loop_count = raw["loop_count"]
    if loop_count not in plans.plans:
        raise NotImplementedError(
            "needs_backend: no verified provider execution plan for the requested loop count"
        )
    getter = getattr(live.model, "get_output_embeddings", None)
    head = getter() if callable(getter) else None
    if not isinstance(head, torch.nn.Module):
        raise NotImplementedError(
            "needs_backend: expose the official vocabulary head to score external reference tokens"
        )
    keep_tail = "logits_to_keep" in inspect.signature(live.model.forward).parameters
    embedding_getter = getattr(live.model, "get_input_embeddings", None)
    embedding = embedding_getter() if callable(embedding_getter) else None
    width = getattr(embedding, "num_embeddings", None)
    output_width = getattr(head, "out_features", None)
    for row in rows:
        if width is not None and (
            max(row["prefix_ids"]) >= width or any(i >= width for i in row["target_ids"][:-1])
        ):
            raise ValueError("external prefix is outside the model input embedding")
        if output_width is not None and max(row["target_ids"]) >= output_width:
            raise ValueError("external target is outside the model output vocabulary")
    counts = {n: Counter() for n in ["root", *(v["name"] for v in raw["versions"])]}
    active = "root"
    records = []
    vocab = None
    with ExitStack() as scope:
        scope.enter_context(isolate_torch_rng(live.model))
        for module, key in (
            (plans.text, "decoder_forwards"),
            (head, "output_head_calls"),
            (boundary.last, "loop_exit_visits"),
        ):

            def count(module, args, key=key):
                counts[active][key] += 1

            scope.callback(module.register_forward_pre_hook(count).remove)
        states, identities = frozen_versions(live, boundary.allowed, raw)
        order = (protocol["reference_version"], protocol["candidate_version"])
        with plans.plan(loop_count):
            for index, row in enumerate(rows):
                prefix, target = row["prefix_ids"], row["target_ids"]
                scores = {}
                for name in order if index % 2 == 0 else reversed(order):
                    with transaction(list(states[name].values())):
                        active = name
                        try:
                            result, width = score(
                                live.model,
                                live.device,
                                prefix,
                                target,
                                raw["position_chunk"],
                                keep_tail,
                            )
                        finally:
                            active = "root"
                    if vocab is not None and width != vocab:
                        raise ValueError("vocabulary changed across paired observations")
                    vocab = width
                    scores[name] = result
                records.append(
                    {k: v for k, v in row.items() if k not in ("prefix_ids", "target_ids")}
                    | dict(prefix_tokens=len(prefix), target_tokens=len(target), scores=scores)
                )
                if emit:
                    emit(
                        "external_reference",
                        index + 1,
                        {"id": row["id"], "panel": row["panel"], "target_tokens": len(target)},
                    )
        if (
            counts["root"]
            or live.position != 0
            or state_sha256(live.model, raw["fingerprint_chunk_bytes"]) != live.base_model_digest
        ):
            raise RuntimeError(
                "unexpected base forward, generated token or changed root weight state"
            )
        for name in states:
            if counts[name] != Counter(
                decoder_forwards=len(rows),
                output_head_calls=len(rows),
                loop_exit_visits=len(rows) * loop_count,
            ):
                raise RuntimeError(
                    "observed head/decoder/loop visits do not match the frozen same-compute protocol"
                )
    resources = dict(
        windows=len(rows),
        target_positions=sum(r["target_tokens"] for r in records),
        decoder_forwards=sum(c["decoder_forwards"] for c in counts.values()),
        output_head_calls=sum(c["output_head_calls"] for c in counts.values()),
        root_forwards=counts["root"]["decoder_forwards"],
        emitted_tokens=live.position,
        by_version={
            name: {k: c[k] for k in ("decoder_forwards", "output_head_calls", "loop_exit_visits")}
            for name, c in counts.items()
        },
    )
    return dict(
        schema=schema_id("loop_reference_likelihood"),
        model=live.spec,
        versions=identities,
        protocol=protocol,
        resources=resources,
        rows=records,
        panels=summarize(records, protocol),
        provenance=dict(
            restored_root_digest=live.base_model_digest,
            study_digest=digest(raw),
            manifest_sha256=raw["reference_corpus"]["sha256"],
            sources=raw["sources"],
            tokenizer=raw["tokenizer"],
            vocabulary=vocab,
            physical_plan=list(plans.plans[loop_count][0]),
            torch=str(torch.__version__),
            device=str(live.device),
            tail_logits_requested=keep_tail,
            numerical_method="Official causal logits, FP32 full-vocabulary target cross-entropy, double accumulation. Only external continuation tokens are scored.",
        ),
        uncertainty="Stratified paired resampling quantifies variation across the selected source units at fixed weights. Pretraining overlap, free-generation quality and task success are not identified by this likelihood.",
    )


def run_reference(worker, req, emit=None):
    raw = req["study"]
    check_tokenizer(raw)
    rows = load_cases(raw)
    with resident_model(worker, req, raw, rows[0]["prefix_ids"]) as live:
        return measure(live, rows, raw, emit)
