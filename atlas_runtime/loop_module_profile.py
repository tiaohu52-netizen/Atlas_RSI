"""Measure physical module calls during cached replay on CPU or CUDA."""

import math
from collections import Counter, defaultdict
from contextlib import ExitStack, nullcontext
from time import perf_counter_ns

import torch

from .contract.generated import schema_id
from .loop_layout import loop_plans
from .loop_replay import cached_replay, timing_panel
from .model_identity import state_sha256


def module_groups(model, plans, declaration=None):
    if declaration is not None:
        if not isinstance(declaration, dict) or not all(isinstance(v, str) and v for v in declaration.values()):
            raise ValueError("profile_modules must map physical module paths to group names")
        groups = {model.get_submodule(path): group for path, group in declaration.items()}
        if len(groups) != len(declaration):
            raise ValueError("profile_modules names multiple paths to the same module instance")
        return groups
    if callable(getattr(plans, "profile_modules", None)):
        return plans.profile_modules(model)
    return {module: path for path, module in model.named_modules() if not any(module.children())}


def measured_replay(model, device, clock_module, groups, case, warmup, steps):
    events = defaultdict(list)
    pending = defaultdict(list)
    index = -1
    cuda = torch.device(device).type == "cuda"

    def stamp():
        if not cuda:
            return perf_counter_ns()
        event = torch.cuda.Event(enable_timing=True)
        event.record(torch.cuda.current_stream(device))
        return event

    def next_step(module, args):
        nonlocal index
        index += 1

    def begin(module, args):
        if index > warmup:
            pending[module].append(stamp())

    def end(module, args, output):
        if index > warmup:
            events[module].append((pending[module].pop(), stamp()))

    with ExitStack() as scope:
        scope.callback(clock_module.register_forward_pre_hook(next_step).remove)
        for module in groups:
            scope.callback(module.register_forward_pre_hook(begin).remove)
            scope.callback(module.register_forward_hook(end).remove)
        timing, logits = cached_replay(model, device, case, warmup, steps)
    if cuda:
        torch.cuda.synchronize(device)
    if index != warmup + steps or any(pending.values()):
        raise RuntimeError("module intervals did not cover every requested cache position")
    totals = {
        module: dict(calls=len(pairs), milliseconds=math.fsum(
            a.elapsed_time(b) if cuda else (b-a)/1e6 for a, b in pairs))
        for module, pairs in events.items()
    }
    return timing, logits, totals


@torch.no_grad()
def profile_checkpoint(worker, raw, cases, protocol, emit=None):
    device = torch.device(worker.device)
    if device.type not in {"cpu", "cuda"}:
        raise NotImplementedError(f"needs_backend: synchronized module timing for {device.type}")
    spec = raw["model"]
    loaded = worker.load(spec)
    try:
        model = loaded.model
        if state_sha256(model, raw["fingerprint_chunk_bytes"]) != raw["weight_digest"]:
            raise ValueError("profiling checkpoint identity differs")
        plans = loop_plans(model) if "loop_count" in protocol else None
        clock_module = plans.text if plans else model
        program = getattr(clock_module, "_atlas_handoff_program_id", None)
        if program != raw.get("program_id"):
            raise ValueError("profile is bound to a different resident loop program")
        groups = module_groups(model, plans, protocol.get("profile_modules"))
        paths = {module: path for path, module in model.named_modules()}
        path_ms = Counter()
        path_calls = Counter()
        select, primer = timing_panel(cases, protocol)
        warmup, steps = protocol["decode_warmup"], protocol["decode_steps"]
        rows = []
        total_ms = Counter()
        total_calls = Counter()
        calls = 0
        model_calls = 0

        def count(module, args):
            nonlocal calls
            calls += 1

        def count_model(module, args):
            nonlocal model_calls
            model_calls += 1

        with (plans.plan(protocol["loop_count"]) if plans else nullcontext()), ExitStack() as scope:
            scope.callback(clock_module.register_forward_pre_hook(count).remove)
            scope.callback(model.register_forward_pre_hook(count_model).remove)
            cached_replay(model, worker.device, primer, 1, 2)
            for i, case in enumerate(select):
                order = ("normal", "instrumented") if i % 2 == 0 else ("instrumented", "normal")
                for name in order:
                    if name == "instrumented":
                        timed, logged, intervals = measured_replay(
                            model, worker.device, clock_module, groups, case, warmup, steps
                        )
                    else:
                        normal, unlogged = cached_replay(model, worker.device, case, warmup, steps)
                if not torch.equal(unlogged, logged):
                    raise RuntimeError("timing hooks altered full logits")
                groupsums = defaultdict(lambda: {"milliseconds": 0.0, "calls": 0})
                for module, v in intervals.items():
                    name = groups[module]
                    path_ms[paths[module]] += v["milliseconds"]
                    path_calls[paths[module]] += v["calls"]
                    groupsums[name]["milliseconds"] += v["milliseconds"]
                    groupsums[name]["calls"] += v["calls"]
                    total_ms[name] += v["milliseconds"]
                    total_calls[name] += v["calls"]
                rows.append(
                    dict(
                        id=case["id"],
                        panel=case["panel"],
                        group=case["group"],
                        order=list(order),
                        normal=normal,
                        instrumented=timed,
                        groups=groupsums,
                        full_logits_equal=True,
                    )
                )
                if emit:
                    emit(i + 1, dict(id=case["id"], source_units=i + 1))
        positions = len(rows) * steps
        summary = {
            k: dict(
                milliseconds_per_token=v / positions, calls_per_token=total_calls[k] / positions
            )
            for k, v in total_ms.items()
        }
        identity = state_sha256(model, raw["fingerprint_chunk_bytes"])
        if identity != raw["weight_digest"]:
            raise RuntimeError("profile changed the physical weights")
        return dict(
            schema=schema_id("loop_efficiency"),
            action="decode_profile",
            model=spec,
            baseline=dict(digest=identity, program_id=program),
            protocol=protocol,
            evidence=dict(
                rows=rows,
                groups=summary,
                module_intervals={p: {"milliseconds_per_token": ms / positions,
                                      "calls_per_token": path_calls[p] / positions} for p, ms in path_ms.items()},
                normal_ms_per_token=1000
                * math.fsum(t for r in rows for t in r["normal"]["decode_seconds"])
                / positions,
                instrumented_ms_per_token=1000
                * math.fsum(t for r in rows for t in r["instrumented"]["decode_seconds"])
                / positions,
            ),
            resources=dict(
                windows=len(rows),
                decoder_forwards=calls,
                model_forwards=model_calls,
                **({"root_forwards": 0} if plans else {}),
                emitted_tokens=0,
                timed_positions_per_arm=positions,
            ),
            selection=dict(
                ranked_module_groups=sorted(
                    summary,
                    key=lambda k: -summary[k]["milliseconds_per_token"],
                )
            ),
            provenance=dict(
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                timer="CUDA events" if device.type == "cuda" else "perf_counter_ns",
                manifest_sha256=raw["reference_corpus"]["sha256"],
                profile_modules={paths[module]: group for module, group in groups.items()},
            ),
        )
    finally:
        worker.unload(spec)
