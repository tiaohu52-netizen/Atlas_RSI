"""Bounded taps on the forward that actually produced a token."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping
from contextlib import ExitStack, contextmanager
import math


class LiveObservations:
    def __init__(self, model, spec):
        spec = {} if spec is None else spec
        if not isinstance(spec, dict) or set(spec) - {"modules", "top_k", "vocab_chunk_size", "last_position_only"}:
            raise ValueError("unknown live observation option")
        self.vocab_chunk_size = spec.get("vocab_chunk_size")
        if self.vocab_chunk_size is not None and (type(self.vocab_chunk_size) is not int or self.vocab_chunk_size < 1):
            raise ValueError("vocab_chunk_size must be a positive integer")
        self.last_position_only = spec.get("last_position_only", True)
        if type(self.last_position_only) is not bool:
            raise ValueError("last_position_only must be boolean")
        names = spec.get("modules", [])
        if (not isinstance(names, list) or
                any(not isinstance(name, str) or not name for name in names) or
                len(set(names)) != len(names)):
            raise ValueError("observe.modules requires distinct named module paths")
        self.top_k = spec.get("top_k", 1)
        if type(self.top_k) is not int or self.top_k < 0:
            raise ValueError("observe.top_k must be a nonnegative integer")
        modules = dict(model.named_modules()) if names else {}
        self._model_ref = model
        for name in names:
            if name not in modules:
                raise ValueError(f"observation module absent from model: {name}")
        self.modules = {name: modules[name] for name in names}
        self.reset()

    def reset(self):
        # A rejected KV path may trigger a second, full-prefix forward in this step.
        self.samples = defaultdict(list)
        self.notes = []

    def _tap(self, name):
        import torch

        def observe(module, inputs, output):
            if isinstance(output, (tuple, list)) and output:
                output = output[0]
            elif isinstance(output, Mapping):
                output = output.get("last_hidden_state")
            if not (torch.is_tensor(output) and output.is_floating_point() and output.ndim == 3
                    and output.shape[0] == 1 and output.shape[1] and output.shape[2]):
                self.notes.append(f"{name}: expected [1, sequence, features] floating output")
                return
            try:
                vector = output[0, -1].detach()
                if vector.dtype != torch.float64:
                    vector = vector.float()
                self.samples[name].append((torch.dot(vector, vector), vector.numel()))
            except (RuntimeError, TypeError, ValueError) as exc:
                self.notes.append(f"{name}: activation observation unavailable: {exc}")
        return observe

    @contextmanager
    def attached(self):
        with ExitStack() as cleanup:
            if hasattr(self._model_ref, "attach_hook_bus") and self.modules:
                from .hooks import HookBus, model_hooks

                bus = HookBus()

                def _on_post(ctx):
                    vec = ctx.output
                    if isinstance(vec, (list, tuple)) and vec and not isinstance(vec[0], (list, tuple)):
                        vals = [float(v) for v in vec]
                        sum_sq = sum(v * v for v in vals)
                        import torch
                        self.samples[ctx.target].append((torch.tensor(sum_sq, dtype=torch.float64), len(vals)))

                for name in self.modules:
                    bus.register("post_forward", _on_post, target=name)
                cleanup.enter_context(model_hooks(self._model_ref, bus))
                yield
                return
            for name, module in self.modules.items():
                hook = module.register_forward_hook(self._tap(name))
                cleanup.callback(hook.remove)
            yield

    def readings(self, row, selected, *, greedy_selected=True):
        result = []
        self.notes.extend(f"{name}: no usable output" for name in self.modules
                          if name not in self.samples and not any(n.startswith(name + ":") for n in self.notes))
        for name, hits in self.samples.items():
            for index, (moment, width) in enumerate(hits):
                key = name if len(hits) == 1 else f"{name} [{index + 1}/{len(hits)}]"
                value = moment.item()
                if math.isfinite(value):
                    result.append({"name": key, "sum_sq": value, "elements": width})
                else:
                    self.notes.append(f"{key}: non-finite activation moment")
        count = min(self.top_k, row.numel())
        if count == 1:
            top_id=selected if greedy_selected else int(row.argmax().item())
            top = [{"token": top_id, "logit": row[top_id].item()}]
        elif count:
            values, ids = row.topk(count)
            top = [{"token": token, "logit": logit} for token, logit in zip(ids.tolist(), values.tolist())]
        else:
            top = []
        values = {"activation_moments": result, "top_logits": top}
        if not self.modules:
            values["layer_note"] = "本会话未订阅模块输出"
        elif self.notes:
            values["layer_note"] = " / ".join(self.notes)
        return values
