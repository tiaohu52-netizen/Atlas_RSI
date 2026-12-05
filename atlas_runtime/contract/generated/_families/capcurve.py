# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=capcurve。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (539, "capcurve_points", "atlas.capcurve_points/1"),
    (540, "capcurve_point", "atlas.capcurve_point/1"),
    (541, "capcurve_fit", "atlas.capcurve_fit/1"),
    (542, "capcurve_eval_extract", "atlas.capcurve_eval_extract/1"),
    (543, "capcurve_extract_request", "atlas.capcurve_extract_request/1"),
    (544, "capcurve_extract_meta", "atlas.capcurve_extract_meta/1"),
    (545, "capcurve_scaling_input", "atlas.capcurve_scaling_input/1"),
    (546, "capcurve_scaling_estimate", "atlas.capcurve_scaling_estimate/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (102, ("capcurve_eval_extract", 1), "atlas.capcurve_eval_extract/1"),
    (103, ("capcurve_extract_meta", 1), "atlas.capcurve_extract_meta/1"),
    (104, ("capcurve_extract_request", 1), "atlas.capcurve_extract_request/1"),
    (105, ("capcurve_fit", 1), "atlas.capcurve_fit/1"),
    (106, ("capcurve_point", 1), "atlas.capcurve_point/1"),
    (107, ("capcurve_points", 1), "atlas.capcurve_points/1"),
    (108, ("capcurve_scaling_estimate", 1), "atlas.capcurve_scaling_estimate/1"),
    (109, ("capcurve_scaling_input", 1), "atlas.capcurve_scaling_input/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (102, ("capcurve_eval_extract", 1), "current"),
    (103, ("capcurve_extract_meta", 1), "current"),
    (104, ("capcurve_extract_request", 1), "current"),
    (105, ("capcurve_fit", 1), "current"),
    (106, ("capcurve_point", 1), "current"),
    (107, ("capcurve_points", 1), "current"),
    (108, ("capcurve_scaling_estimate", 1), "current"),
    (109, ("capcurve_scaling_input", 1), "current"),
)
