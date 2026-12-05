# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=cost。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (294, "hardware_params", "atlas.hardware_params/1"),
    (295, "cost_request", "atlas.cost_request/1"),
    (296, "op_cost", "atlas.op_cost/1"),
    (297, "io_bound", "atlas.io_bound/1"),
    (298, "fusion_certificate", "atlas.fusion_certificate/1"),
    (299, "checkpoint_plan", "atlas.checkpoint_plan/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (119, ("checkpoint_plan", 1), "atlas.checkpoint_plan/1"),
    (162, ("cost_request", 1), "atlas.cost_request/1"),
    (269, ("fusion_certificate", 1), "atlas.fusion_certificate/1"),
    (293, ("hardware_params", 1), "atlas.hardware_params/1"),
    (325, ("io_bound", 1), "atlas.io_bound/1"),
    (477, ("op_cost", 1), "atlas.op_cost/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (119, ("checkpoint_plan", 1), "current"),
    (162, ("cost_request", 1), "current"),
    (269, ("fusion_certificate", 1), "current"),
    (293, ("hardware_params", 1), "current"),
    (325, ("io_bound", 1), "current"),
    (477, ("op_cost", 1), "current"),
)
