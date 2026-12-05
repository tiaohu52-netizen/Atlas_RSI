# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=spectral。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (258, "spectral_reference_request", "atlas.spectral_reference_request/1"),
    (259, "spectral_reference", "atlas.spectral_reference/1"),
    (260, "spectral_deviation_request", "atlas.spectral_deviation_request/1"),
    (261, "spectral_deviation", "atlas.spectral_deviation/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (704, ("spectral_deviation", 1), "atlas.spectral_deviation/1"),
    (705, ("spectral_deviation_request", 1), "atlas.spectral_deviation_request/1"),
    (706, ("spectral_reference", 1), "atlas.spectral_reference/1"),
    (707, ("spectral_reference_request", 1), "atlas.spectral_reference_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (704, ("spectral_deviation", 1), "current"),
    (705, ("spectral_deviation_request", 1), "current"),
    (706, ("spectral_reference", 1), "current"),
    (707, ("spectral_reference_request", 1), "current"),
)
