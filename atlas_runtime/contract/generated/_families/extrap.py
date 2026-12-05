# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=extrap。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (316, "length_extrapolation", "atlas.length_extrapolation/1"),
    (317, "alibi_decay", "atlas.alibi_decay/1"),
    (318, "rope_extrapolation", "atlas.rope_extrapolation/1"),
    (319, "attention_length_shift", "atlas.attention_length_shift/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (19, ("alibi_decay", 1), "atlas.alibi_decay/1"),
    (39, ("attention_length_shift", 1), "atlas.attention_length_shift/1"),
    (351, ("length_extrapolation", 1), "atlas.length_extrapolation/1"),
    (622, ("rope_extrapolation", 1), "atlas.rope_extrapolation/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (19, ("alibi_decay", 1), "current"),
    (39, ("attention_length_shift", 1), "current"),
    (351, ("length_extrapolation", 1), "current"),
    (622, ("rope_extrapolation", 1), "current"),
)
