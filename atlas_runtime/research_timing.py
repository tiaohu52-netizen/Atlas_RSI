"""Discover reached model helpers and compare a compiler specialization on cached decode."""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
import inspect
import statistics
import sys
import time

from .nodes.generation import CacheLengthObservation, _call_forward, _last_logits, _split_output


class HelperProfile:
    def __init__(self, model):
        self.functions = {}
        self.readings = {}
        for name in sorted({type(m).__module__ for m in model.modules()}):
            module = sys.modules.get(name)
            if module is None or name.startswith("torch."):
                continue
            for key, obj in vars(module).items():
                if inspect.isfunction(obj) and obj.__module__ == name and obj.__name__ == key:
                    self.functions[obj.__code__] = (module, obj)

    @contextmanager
    def observe(self):
        import torch
        active = {}

        def trace(frame, event, arg):
            if frame.f_code not in self.functions:
                return
            if event == "call":
                active[id(frame)] = time.perf_counter()
            elif event == "return" and id(frame) in active:
                elapsed = time.perf_counter() - active.pop(id(frame))
                if torch.is_tensor(arg):
                    entry = self.readings.setdefault(frame.f_code, [0, 0.0])
                    entry[0] += 1
                    entry[1] += elapsed

        previous = sys.getprofile()
        if previous is not None:
            raise RuntimeError("a Python profiler already owns this worker thread")
        sys.setprofile(trace)
        try:
            yield
        finally:
            sys.setprofile(previous)

    def ranked(self):
        out = []
        for code, (calls, seconds) in self.readings.items():
            module, fn = self.functions[code]
            out.append(({"function": module.__name__ + "." + fn.__name__,
                         "calls": calls, "host_seconds": seconds}, module, fn))
        return sorted(out, key=lambda e: (-e[0]["host_seconds"], e[0]["function"]))


def compile_helper(module, fn):
    import torch
    optimized = torch.compile(fn, fullgraph=True, dynamic=True)

    @contextmanager
    def activate():
        key = fn.__name__
        if getattr(module, key) is not fn:
            raise RuntimeError(f"model helper changed since observation: {key}")
        setattr(module, key, optimized)
        try:
            yield
        finally:
            setattr(module, key, fn)
    return activate


def decode(meter, prefix, tokens, profile=None):
    import torch
    device = torch.device(meter.live.device)
    sync = (lambda: torch.cuda.synchronize(device)) if device.type == "cuda" else (lambda: None)
    predicted, seconds, rows = [], [], []
    ids = torch.tensor([prefix], dtype=torch.long, device=device)
    past = None
    clock = CacheLengthObservation()
    with torch.inference_mode():
        for i in range(tokens + 1):
            meter.study.check("max_forwards", meter.counters["forwards"] + 1)
            meter.counters["forwards"] += 1
            meter.live.forward_calls += 1
            sync()
            start = time.perf_counter()
            with profile.observe() if profile is not None and i == 1 else nullcontext():
                result = _call_forward(meter.live.model, ids, past=past, use_cache=True)
                logits, past, _ = _split_output(result)
                row = _last_logits(logits)[0].detach()
                ids = row.argmax().view(1, 1)
            sync()
            elapsed = time.perf_counter() - start
            if past is None or clock.observe(past, len(prefix) if i == 0 else 1) not in (None, len(prefix) + i):
                raise NotImplementedError("needs_backend: timing requires an actual incremental KV cache")
            if i:
                seconds.append(elapsed)
            predicted.append(ids.item())
            rows.append(row.to(device="cpu", dtype=torch.float32, copy=True))
            del logits, result, row
    return predicted, seconds, rows


def paired(meter, cases, timing, activate):
    import torch
    rows = []
    tokens = timing["decode_tokens"]
    for i in range(-1, timing["pairs"]):
        case = cases[max(i, 0) % len(cases)]
        sides = {}
        order = ("parent", "trial") if i % 2 == 0 else ("trial", "parent")
        for side in order:
            with activate() if side == "trial" else nullcontext():
                sides[side] = decode(meter, case.prefix, tokens)
        a, b = sides["parent"], sides["trial"]
        diff = max((x - y).abs().amax().item() for x, y in zip(a[2], b[2]))
        if not all(torch.isfinite(v).all().item() for side in (a, b) for v in side[2]):
            raise ValueError("nonfinite logits in equivalence comparison")
        rows.append({"case": case.id, "warmup": i < 0, "order": list(order), "parent": a[1],
                     "trial": b[1], "parent_tokens": a[0], "trial_tokens": b[0],
                     "max_logit_error": diff, "same_tokens": a[0] == b[0],
                     "speedup": sum(a[1]) / sum(b[1])})
    speed = statistics.median(r["speedup"] for r in rows if not r["warmup"])
    veto = []
    if any(not r["same_tokens"] or r["max_logit_error"] > timing["max_logit_error"] for r in rows):
        veto.append("logit_or_token_change")
    if speed < timing["min_speedup"] or any(r["speedup"] <= 1 for r in rows if not r["warmup"]):
        veto.append("paired_decode_speed")
    return {"eligible": not veto, "reasons": veto, "median_speedup": speed, "pairs": rows}
