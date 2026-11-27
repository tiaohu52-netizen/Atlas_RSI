"""Measure actual incremental inference on fixed corpus tokens with a fresh cache per arm."""

import hashlib
import inspect
import math
import statistics
import time
import numpy as np
import torch
from torch.nn import functional as F

from .nodes.generation import CacheLengthObservation, _split_output


def timing_panel(cases, protocol):
    size = protocol["decode_warmup"] + protocol["decode_steps"] + 1
    groups = {}
    excluded = set(protocol.get("excluded_source_units", []))
    for r in cases:
        if excluded and r["unit"] in excluded:
            continue
        if (
            len(r["target_ids"]) >= size
            and len(r["prefix_ids"]) <= protocol["maximum_prefix_tokens"]
        ):
            order = hashlib.sha256(f"{protocol['seed']}|{r['id']}".encode()).hexdigest()
            groups.setdefault((r["panel"], r["group"]), []).append((order, r))
    required = {(r["panel"], r["group"]) for r in cases}
    if groups.keys() != required:
        raise ValueError("a timing stratum has no eligible reference sequence")
    selected = []
    warm = []
    for key, items in sorted(groups.items()):
        items.sort(key=lambda v: v[0])
        n = protocol["pairs_per_stratum"]
        if len(items) < n + 1:
            raise ValueError(f"insufficient fixed-token cases in {key}")
        selected.extend(r for _, r in items[:n])
        warm.append(items[n])
    # Interleave the strata using source-independent, frozen order.
    selected.sort(
        key=lambda r: hashlib.sha256((protocol["seed"] + "|pairs|" + r["id"]).encode()).digest()
    )
    return selected, min(warm, key=lambda v: v[0])[1]


@torch.no_grad()
def cached_replay(model, device, case, warmup, steps, observe_cache=None):
    prefix = case["prefix_ids"]
    targets = case["target_ids"][: warmup + steps + 1]
    if len(targets) != warmup + steps + 1:
        raise ValueError("not enough external tokens for cached replay")
    ids = torch.tensor([prefix], device=device, dtype=torch.long)
    fixed = torch.tensor([targets], device=device, dtype=torch.long)
    device = torch.device(device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    opts = {"use_cache": True, "return_dict": True}
    if "logits_to_keep" in inspect.signature(model.forward).parameters:
        opts["logits_to_keep"] = 1
    cache = None
    clock = CacheLengthObservation()
    logits = []
    elapsed = []
    for i in range(len(targets)):
        inputs = ids if i == 0 else fixed[:, i - 1 : i]
        sync()
        start = time.perf_counter()
        output = model(input_ids=inputs, past_key_values=cache, **opts)
        full, cache, _ = _split_output(output)
        if cache is None or not torch.is_tensor(full):
            raise NotImplementedError(
                "needs_backend: actual cached causal logits are required for timing"
            )
        row = full[0, -1].detach()
        sync()
        elapsed.append(time.perf_counter() - start)
        clock.observe(cache, inputs.shape[1])
        logits.append(row.clone() if full.shape[1] != 1 else row)
        del output, full, row
        if observe_cache is not None:
            observe_cache(cache, i, len(targets))
    length = clock.length
    if length is None:
        raise NotImplementedError("needs_backend: a cache token count or observed growth across the supplied prefix")
    if length != len(prefix) + len(targets) - 1:
        raise ValueError("recorded tokens did not advance the actual model cache correctly")
    matrix = torch.stack(logits)
    losses = F.cross_entropy(matrix.float(), fixed[0], reduction="none")
    if not torch.isfinite(losses).all().item():
        raise ValueError("nonfinite external-token probability")
    return dict(
        prefill_seconds=elapsed[0],
        warmup_seconds=elapsed[1 : 1 + warmup],
        decode_seconds=elapsed[1 + warmup :],
        cache_length=length,
        cache_length_source=clock.source,
        cache_growth_witnesses=clock.growth_witnesses(),
        mean_reference_nll_nats=float(losses.double().mean()),
    ), matrix.cpu()


def speed_summary(pairs, protocol):
    log_ratios = [
        math.log(
            math.fsum(v["reference"]["decode_seconds"])
            / math.fsum(v["optimized"]["decode_seconds"])
        )
        for v in pairs
    ]
    rng = np.random.Generator(np.random.PCG64(protocol["bootstrap_seed"]))
    array = np.asarray(log_ratios)
    # The timing panel is balanced by source stratum. Re-sample full paired prompts within strata.
    groups = {}
    for i, row in enumerate(pairs):
        groups.setdefault((row["panel"], row["group"]), []).append(i)
    bounds = None
    if all(len(indices) >= 2 for indices in groups.values()):
        resampled = np.zeros(protocol["bootstrap_draws"])
        for key, indices in sorted(groups.items()):
            x = array[indices]
            resampled += x[rng.integers(0, len(x), (len(resampled), len(x)))].mean(axis=1) / len(
                groups
            )
        tail = (1 - protocol["confidence"]) / 2
        bounds = np.exp(np.quantile(resampled, (tail, 1 - tail))).tolist()
    rates = {
        arm: sum(len(v[arm]["decode_seconds"]) for v in pairs)
        / math.fsum(t for v in pairs for t in v[arm]["decode_seconds"])
        for arm in ("reference", "optimized")
    }
    pre = {
        arm: statistics.median(v[arm]["prefill_seconds"] for v in pairs)
        for arm in ("reference", "optimized")
    }
    return dict(
        geometric_decode_speedup=math.exp(statistics.fmean(log_ratios)),
        paired_ci=bounds,
        interval_status="observed" if bounds else "undetermined",
        interval_reason=None
        if bounds
        else "need at least two independent sources in every timing stratum",
        decode_tokens_per_second=rates,
        median_prefill_seconds=pre,
        confidence=protocol["confidence"],
        pairs=len(pairs),
        timed_decode_positions_per_arm=sum(len(v["reference"]["decode_seconds"]) for v in pairs),
    )
