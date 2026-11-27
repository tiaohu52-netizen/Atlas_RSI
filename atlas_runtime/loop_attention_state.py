"""Explicit attention memory along recurrent depth, independent of token caches.

The native attention still computes Q/K/V, RoPE, masks, gates and output maps.
This adapter uses its cache.update surface to return either the current K/V or
the first round's K/V at unchanged token positions. It never appends tokens.
Module paths, layer kinds and policy bindings are caller data.
"""
from contextlib import contextmanager


class LoopAttentionState:
    POLICIES = {"refresh", "first_kv", "first_output", "first_input"}

    def __init__(self, declaration):
        self.declaration = declaration
        if not declaration.get("policies") or any(p not in self.POLICIES for p in declaration["policies"].values()):
            raise ValueError("attention policy must be refresh, first_kv, first_output or first_input")
        self.memory = {}
        self.receipt = {"samples": 0, "token_cache_append": False, "by_kind": {}}

    def begin_sample(self):
        self.memory.clear()
        self.receipt["samples"] += 1

    @contextmanager
    def bind(self, source, spec, kwargs):
        import torch

        kind = str(getattr(source, self.declaration["kind_attribute"]))
        policy = self.declaration["policies"][kind]
        slot = str(spec.get("memory_slot", spec["module"]))
        round_id = spec["round"]
        if isinstance(round_id, bool) or not isinstance(round_id, int) or round_id < 0:
            raise ValueError("attention state requires explicit nonnegative integer round")
        cache_arg = self.declaration["cache_argument"]
        if kwargs.get(cache_arg) is not None:
            raise ValueError("loop memory cannot be combined with an external token cache")
        attention = source.get_submodule(self.declaration["attention_module"])
        memory = self.memory.get(slot)
        if memory is None:
            if round_id != 0:
                raise ValueError("memory slot has no first-round observation: " + slot)
            memory = {"kind": kind, "first_expert": spec["expert"], "last_round": -1}
            self.memory[slot] = memory
        if memory["kind"] != kind or round_id <= memory["last_round"]:
            raise ValueError("memory slot kind changed or round did not advance: " + slot)
        memory["last_round"] = round_id
        counts = self.receipt["by_kind"].setdefault(kind, {
            "policy": policy, "attention_calls": 0, "native_kv_updates": 0,
            "kv_first_stored": 0, "kv_reused": 0, "kv_refreshed": 0,
            "output_reused": 0, "input_reused": 0, "max_kv_tokens": 0,
            "cross_expert_kv_reuses": 0})
        counts["attention_calls"] += 1
        updates_before = counts["native_kv_updates"]
        expected_updates = 0 if policy == "first_output" and "output" in memory else 1
        calls = [0]

        class CacheView:
            def update(self, key, value, layer_idx, cache_kwargs=None):
                counts["native_kv_updates"] += 1
                counts["max_kv_tokens"] = max(counts["max_kv_tokens"], key.shape[-2])
                position = (cache_kwargs or {}).get("cache_position")
                if position is None:
                    raise ValueError("native cache update must expose cache_position")
                if "position" in memory and not torch.equal(position, memory["position"]):
                    raise ValueError("token positions changed across loop rounds")
                if "position" not in memory:
                    memory["position"] = position.detach().clone()
                if policy == "first_kv":
                    if "kv" not in memory:
                        memory["kv"] = (key.detach().clone(), value.detach().clone())
                        counts["kv_first_stored"] += 1
                    else:
                        old_key, old_value = memory["kv"]
                        if old_key.shape != key.shape or old_value.shape != value.shape or old_key.dtype != key.dtype or old_key.device != key.device:
                            raise ValueError("K/V layout changed across loop rounds")
                        counts["kv_reused"] += 1
                        if memory["first_expert"] != spec["expert"]:
                            counts["cross_expert_kv_reuses"] += 1
                    return memory["kv"]
                # Replacement, never concatenation: native attention uses current
                # K/V; the local record simply remembers the latest observation.
                counts["kv_refreshed"] += 1
                return key, value

        original = attention.forward
        had_instance_forward = "forward" in attention.__dict__
        hidden_arg = self.declaration.get("hidden_argument", "hidden_states")

        def forward(*args, **inner_kwargs):
            calls[0] += 1
            hidden = args[0] if args else inner_kwargs[hidden_arg]
            position = inner_kwargs.get(self.declaration.get("position_argument", "cache_position"))
            if position is not None and "position" in memory and not torch.equal(position, memory["position"]):
                raise ValueError("token positions changed across loop rounds")
            if "hidden_shape" in memory and tuple(hidden.shape) != memory["hidden_shape"]:
                raise ValueError("attention input shape changed across loop rounds")
            memory["hidden_shape"] = tuple(hidden.shape)
            if policy == "first_output" and "output" in memory:
                counts["output_reused"] += 1
                return memory["output"]
            if policy == "first_input":
                if "input" not in memory:
                    memory["input"] = hidden.detach().clone()
                else:
                    counts["input_reused"] += 1
                if args:
                    args = (memory["input"], *args[1:])
                else:
                    inner_kwargs = {**inner_kwargs, hidden_arg: memory["input"]}
            result = original(*args, **inner_kwargs)
            if policy == "first_output":
                memory["output"] = result
            return result

        attention.forward = forward
        try:
            yield {**kwargs, cache_arg: CacheView()}
            if calls[0] != 1 or counts["native_kv_updates"] - updates_before != expected_updates:
                raise RuntimeError("declared attention/cache.update surface did not execute exactly once")
        finally:
            if had_instance_forward:
                attention.forward = original
            else:
                del attention.forward
