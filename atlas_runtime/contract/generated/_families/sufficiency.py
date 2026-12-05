# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=sufficiency。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (681, "sufficiency_request", "atlas.sufficiency_request/1"),
    (682, "sufficiency_dpi", "atlas.sufficiency_dpi/1"),
    (683, "sufficiency_blackwell", "atlas.sufficiency_blackwell/1"),
    (684, "sufficiency_fano", "atlas.sufficiency_fano/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (735, ("sufficiency_blackwell", 1), "atlas.sufficiency_blackwell/1"),
    (736, ("sufficiency_dpi", 1), "atlas.sufficiency_dpi/1"),
    (737, ("sufficiency_fano", 1), "atlas.sufficiency_fano/1"),
    (738, ("sufficiency_request", 1), "atlas.sufficiency_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (735, ("sufficiency_blackwell", 1), "current"),
    (736, ("sufficiency_dpi", 1), "current"),
    (737, ("sufficiency_fano", 1), "current"),
    (738, ("sufficiency_request", 1), "current"),
)
