# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=tokens。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (199, "token_streams", "atlas.token_streams/1"),
    (200, "tokens_coverage", "atlas.tokens.coverage/1"),
    (201, "tokens_coverage_input", "atlas.tokens.coverage_input/1"),
    (202, "tokenizer_artifact_census", "atlas.tokenizer_artifact_census/1"),
    (203, "tokenizer_artifact_census_input", "atlas.tokenizer_artifact_census_input/1"),
    (204, "tokenizer_artifact_overlap", "atlas.tokenizer_artifact_overlap/1"),
    (205, "tokenizer_artifact_overlap_input", "atlas.tokenizer_artifact_overlap_input/1"),
    (206, "tokenizer_sample_estimate", "atlas.tokenizer_sample_estimate/1"),
    (207, "tokenizer_sample_estimate_input", "atlas.tokenizer_sample_estimate_input/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (754, ("token_streams", 1), "atlas.token_streams/1"),
    (755, ("tokenizer_artifact_census", 1), "atlas.tokenizer_artifact_census/1"),
    (756, ("tokenizer_artifact_census_input", 1), "atlas.tokenizer_artifact_census_input/1"),
    (757, ("tokenizer_artifact_overlap", 1), "atlas.tokenizer_artifact_overlap/1"),
    (758, ("tokenizer_artifact_overlap_input", 1), "atlas.tokenizer_artifact_overlap_input/1"),
    (759, ("tokenizer_sample_estimate", 1), "atlas.tokenizer_sample_estimate/1"),
    (760, ("tokenizer_sample_estimate_input", 1), "atlas.tokenizer_sample_estimate_input/1"),
    (761, ("tokens.coverage", 1), "atlas.tokens.coverage/1"),
    (762, ("tokens.coverage_input", 1), "atlas.tokens.coverage_input/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (754, ("token_streams", 1), "current"),
    (755, ("tokenizer_artifact_census", 1), "current"),
    (756, ("tokenizer_artifact_census_input", 1), "current"),
    (757, ("tokenizer_artifact_overlap", 1), "current"),
    (758, ("tokenizer_artifact_overlap_input", 1), "current"),
    (759, ("tokenizer_sample_estimate", 1), "current"),
    (760, ("tokenizer_sample_estimate_input", 1), "current"),
    (761, ("tokens.coverage", 1), "current"),
    (762, ("tokens.coverage_input", 1), "current"),
)
