"""Coordinate contract of the Llama GQA → independent MHA block-copy producer.

A row is [physical head, component] in a K/V Linear weight, never an
individually interleaved replica of one row. No model libraries or I/O here.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass


BASE = {"parent": None, "expanded": "parent", "shared_edit": "parent",
        "single_edit": "expanded", "sync_edit": "expanded"}


def digest(value):
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def integer(value, name, lower=0, upper=None):
    if type(value) is not int or value < lower or (upper is not None and value >= upper):
        raise ValueError(f"{name} must be an integer in [{lower}, {upper if upper is not None else '∞'}), got {value!r}")
    return value


@dataclass(frozen=True)
class Layout:
    heads: int
    groups: int
    dim: int
    width: int
    layers: int

    @classmethod
    def from_config(cls, config):
        if config.get("model_type") != "llama":
            raise ValueError("needs_backend: producer requires a local HF Llama config")
        heads, groups, width, layers = [integer(config.get(key), key, 1) for key in (
            "num_attention_heads", "num_key_value_heads", "hidden_size", "num_hidden_layers")]
        if groups >= heads or heads % groups:
            raise ValueError("GQA requires a proper integral number of queries per physical KV head")
        dim = config.get("head_dim")
        if dim is None:
            if width % heads:
                raise ValueError("missing head_dim for non-divisible hidden_size")
            dim = width // heads  # HF LlamaConfig's declared convention
        return cls(heads, groups, integer(dim, "head_dim", 1), width, layers)

    def group(self, q):
        return integer(q, "query_head", upper=self.heads) // (self.heads // self.groups)

    def head_map(self, expanded):
        return [q if expanded else self.group(q) for q in range(self.heads)]

    def edit_rows(self, state, edit):
        q = edit["query_head"]
        group = self.group(q)
        component = integer(edit["v_component"], "v_component", upper=self.dim)
        physical = {"shared_edit": [group], "single_edit": [q],
                    "sync_edit": [h for h in range(self.heads) if self.group(h) == group]}
        return [head * self.dim + component for head in physical[state]]

    def check_case(self, case, vocab_size):
        for key in ("input_ids", "position_ids"):
            if not isinstance(case.get(key), list) or not case[key]:
                raise ValueError(f"case.{key} must be a nonempty array")
        for x in case["input_ids"]:
            integer(x, "input token", upper=vocab_size)
        for x in case["position_ids"]:
            integer(x, "RoPE position id")
        n = len(case["input_ids"])
        if len(case["position_ids"]) != n:
            raise ValueError("position_ids and input_ids lengths differ")
        if 'attention_mask' in case:
            mask = case['attention_mask']
            if not isinstance(mask, list) or len(mask) != n or any(type(x) is not int or x != 1 for x in mask):
                raise ValueError('needs_backend: only unpadded all-one attention_mask is implemented')
        position = integer(case.get("position"), "sequence index", upper=n)
        if case.get("cached_prefix_length") is not None:
            integer(case["cached_prefix_length"], "cached_prefix_length", 1, position + 1)
        integer(case.get("layer"), "layer", upper=self.layers)
        integer(case.get("logit_token"), "logit_token", upper=vocab_size)
        edit = case["edit"]
        self.edit_rows("shared_edit", edit)
        integer(edit.get("input_column"), "V input_column", upper=self.width)
        delta = edit.get("delta")
        if type(delta) not in (int, float) or not math.isfinite(delta) or delta == 0:
            raise ValueError("V edit delta must be finite and nonzero")

    def physical_map(self, expanded):
        mapping = self.head_map(expanded)
        return {"physical_kv_heads": max(mapping) + 1, "logical_query_to_physical_kv": mapping,
                "head_dim": self.dim, "layers": self.layers, "projections": ["k_proj", "v_proj"],
                "packed_axis": 0, "row_interval_by_logical_query": [
                    [h * self.dim, (h + 1) * self.dim] for h in mapping],
                "row_interval_convention": "zero-based half-open"}
