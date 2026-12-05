# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=attention。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (282, "arch_declaration", "atlas.arch_declaration/1"),
    (283, "rope_spectrum", "atlas.rope_spectrum/1"),
    (284, "position_resolution", "atlas.position_resolution/1"),
    (285, "hybrid_rope_spectrum", "atlas.hybrid_rope_spectrum/1"),
    (286, "attention_output_gate", "atlas.attention_output_gate/1"),
    (287, "attention_saturation", "atlas.attention_saturation/1"),
    (288, "linear_attention_state", "atlas.linear_attention_state/1"),
    (289, "gqa_quotient", "atlas.gqa_quotient/1"),
    (290, "attention_cache_bound", "atlas.attention_cache_bound/1"),
    (291, "attention_observation", "atlas.attention_observation/1"),
    (292, "attention_kernel_observation", "atlas.attention_kernel_observation/1"),
    (293, "attention_cache_bound_summary", "atlas.attention_cache_bound_summary/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (33, ("arch_declaration", 1), "atlas.arch_declaration/1"),
    (36, ("attention_cache_bound", 1), "atlas.attention_cache_bound/1"),
    (37, ("attention_cache_bound_summary", 1), "atlas.attention_cache_bound_summary/1"),
    (38, ("attention_kernel_observation", 1), "atlas.attention_kernel_observation/1"),
    (40, ("attention_observation", 1), "atlas.attention_observation/1"),
    (41, ("attention_output_gate", 1), "atlas.attention_output_gate/1"),
    (42, ("attention_saturation", 1), "atlas.attention_saturation/1"),
    (282, ("gqa_quotient", 1), "atlas.gqa_quotient/1"),
    (294, ("hybrid_rope_spectrum", 1), "atlas.hybrid_rope_spectrum/1"),
    (352, ("linear_attention_state", 1), "atlas.linear_attention_state/1"),
    (516, ("position_resolution", 1), "atlas.position_resolution/1"),
    (623, ("rope_spectrum", 1), "atlas.rope_spectrum/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (33, ("arch_declaration", 1), "current"),
    (36, ("attention_cache_bound", 1), "current"),
    (37, ("attention_cache_bound_summary", 1), "current"),
    (38, ("attention_kernel_observation", 1), "current"),
    (40, ("attention_observation", 1), "current"),
    (41, ("attention_output_gate", 1), "current"),
    (42, ("attention_saturation", 1), "current"),
    (282, ("gqa_quotient", 1), "current"),
    (294, ("hybrid_rope_spectrum", 1), "current"),
    (352, ("linear_attention_state", 1), "current"),
    (516, ("position_resolution", 1), "current"),
    (623, ("rope_spectrum", 1), "current"),
)
