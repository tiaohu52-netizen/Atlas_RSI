"""Compare two frozen children at every physical visit of one resident decoder."""

from collections import Counter
from contextlib import ExitStack
from types import SimpleNamespace
import math

import torch

from .contract.generated import schema_id
from .cooperative_catalog import components
from .cooperative_measure import isolate_torch_rng
from .cooperative_regions import transaction
from .cooperative_study import integer, number
from .loop_campaign_state import Weights
from .loop_internal import Boundary, _BoundaryReached, summarize
from .loop_weight_edit import choose_programs, resident
from .model_identity import state_sha256


def trace(boundary, ids, state):
    plan = tuple(boundary.text._loop_plan)
    result = []

    def capture(layer):
        def read(module, inputs, value):
            if len(result) >= len(plan) or plan[len(result)] != layer:
                raise ValueError("physical layer visit occurred out of order")
            if not torch.is_tensor(value) or value.ndim != 3 or value.shape[:2] != (1, len(ids)):
                raise ValueError("layer did not return a token-aligned hidden state")
            result.append(value[0].detach().clone())
            if len(result) == len(plan):
                raise _BoundaryReached

        return read

    with ExitStack() as scope:
        scope.enter_context(transaction(list(state.values())))
        for layer, module in enumerate(boundary.text.layers):
            scope.callback(module.register_forward_hook(capture(layer)).remove)
        try:
            boundary.text(input_ids=torch.tensor([ids], device=boundary.device), use_cache=False)
        except _BoundaryReached:
            pass
    if len(result) != len(plan):
        raise ValueError("decoder did not visit all declared layers")
    boundary.forwards += 1
    return result


def additions(left, right):
    # Accumulate squared energy across documents before taking the relative norm.
    values = []
    for a, b in zip(left, right, strict=True):
        difference = b.float() - a.float()
        bytes_a = a.contiguous().view(torch.uint8)
        bytes_b = b.contiguous().view(torch.uint8)
        values.append(
            torch.stack(
                (
                    difference.square().sum(dtype=torch.float64),
                    a.float().square().sum(dtype=torch.float64),
                    (bytes_a != bytes_b).any(dim=-1).count_nonzero(),
                )
            )
        )
    return torch.stack(values)


def visits(plan, sums, positions):
    counts = Counter()
    result = []
    for layer, (delta, norm, changed) in zip(plan, sums.tolist(), strict=True):
        if not all(math.isfinite(x) for x in (delta, norm, changed)) or norm <= 0:
            raise ValueError("invalid hidden-state norm in footprint")
        counts[layer] += 1
        result.append(
            dict(
                layer=layer,
                visit=counts[layer],
                positions=positions,
                changed_positions=int(changed),
                relative_l2=math.sqrt(delta / norm),
            )
        )
    return result


@torch.no_grad()
def measure(live, rows, raw, on_window=None):
    boundary = Boundary(live.model, live.device)
    plan = tuple(boundary.text._loop_plan)
    exits = [i for i, layer in enumerate(plan) if layer == boundary.frame["last_layer"]]
    states = {}
    for name in ("seed", "child"):
        patch, identity = raw[name]["patch"], raw[name]["digest"]
        if patch["parent_chain"] != live.base_model_digest:
            raise ValueError("both footprint patches must start at the unedited model")
        settings = dict(
            initial_patch=patch,
            initial_model_digest=identity,
            max_regions=raw["max_regions"],
        )
        bank = Weights(live, dict(raw, campaign=settings))
        states[name] = bank.seed(boundary.allowed)
    readings = {"seed": {}, "child": {}}
    seed_sums = torch.zeros((len(plan), 3), dtype=torch.float64, device=live.device)
    root_sums = torch.zeros_like(seed_sums)
    total = 0
    head_calls = 0

    def forbid_head(*_):
        nonlocal head_calls
        head_calls += 1
        raise RuntimeError("output head reached during footprint measurement")

    with ExitStack() as scope:
        scope.callback(
            live.model.get_output_embeddings().register_forward_pre_hook(forbid_head).remove
        )
        scope.enter_context(isolate_torch_rng(live.model))
        for row in rows:
            ids = row["ids"]
            root = trace(boundary, ids, {})
            seed = trace(boundary, ids, states["seed"])
            child = trace(boundary, ids, states["child"])
            teacher = root[exits[-1]].float()
            gap = (root[exits[0]].float() - teacher).square().sum()
            if not torch.isfinite(gap).item() or gap.item() <= 0:
                raise ValueError("footprint comparison has no finite positive original gap")
            for name, observed in (("seed", seed), ("child", child)):
                first = (observed[exits[0]].float() - teacher).square().sum() / gap
                last = (observed[exits[-1]].float() - teacher).square().sum() / gap
                readings[name][row["id"]] = {
                    "first_gap": first.item(),
                    "final_drift": last.item(),
                }
            seed_sums.add_(additions(seed, child))
            root_sums.add_(additions(root, child))
            total += len(ids)
            del root, seed, child, observed
            if on_window:
                on_window(len(readings["child"]), row, len(plan), readings["child"][row["id"]])
    if state_sha256(live.model, raw["fingerprint_chunk_bytes"]) != live.base_model_digest:
        raise RuntimeError("footprint measurement did not restore the original model")
    seed_result, child_result = (summarize(readings[k]) for k in ("seed", "child"))
    regions = sorted(states["child"].keys() | states["seed"].keys())
    with components() as invoke:
        decision = choose_programs(
            invoke,
            "audit",
            [SimpleNamespace(id=r["id"]) for r in rows],
            seed_result,
            [("frozen", regions, 1.0, child_result)],
            raw,
        )
    return dict(
        schema=schema_id("loop_footprint"),
        model=live.spec,
        root_digest=live.base_model_digest,
        seed_digest=raw["seed"]["digest"],
        child_digest=raw["child"]["digest"],
        contexts=rows,
        seed=seed_result,
        child=child_result,
        decision=decision,
        forwards=boundary.forwards,
        seed_to_child=visits(plan, seed_sums, total),
        root_to_child=visits(plan, root_sums, total),
        output_head_calls=head_calls,
        emitted_tokens=live.position,
    )


def run(worker, req, on_window=None):
    raw = req["study"]
    for key in (
        "max_elements",
        "max_regions",
        "fingerprint_chunk_bytes",
        "input_tokens",
    ):
        integer(raw[key], 1, key)
    for key in ("min_gap_reduction", "max_final_drift"):
        if number(raw[key], key) <= 0:
            raise ValueError(f"{key} must be positive")
    rows = raw["contexts"]
    if not rows or any(c["split"] != "audit" for c in rows):
        raise ValueError("footprint requires a nonempty frozen audit panel")
    for key in ("id", "document_sha256"):
        if len({c[key] for c in rows}) != len(rows):
            raise ValueError("audit context identities and documents must be distinct")
    for c in rows:
        if (
            integer(c.get("input_tokens", raw["input_tokens"]), 1, "input_tokens")
            > raw["input_tokens"]
        ):
            raise ValueError("context exceeds the footprint input limit")
    with resident(worker, req, raw) as (live, tokenized):
        return measure(live, tokenized, raw, on_window)
