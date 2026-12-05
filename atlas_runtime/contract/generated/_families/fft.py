# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=fft。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (373, "fft_request", "atlas.fft_request/1"),
    (374, "fft", "atlas.fft/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (227, ("fft", 1), "atlas.fft/1"),
    (230, ("fft_request", 1), "atlas.fft_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (227, ("fft", 1), "current"),
    (230, ("fft_request", 1), "current"),
)
