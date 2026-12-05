# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=spectrum。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (674, "spectrum_request", "atlas.spectrum_request/1"),
    (675, "spectrum_laplacian", "atlas.spectrum_laplacian/1"),
    (676, "spectrum_fiedler", "atlas.spectrum_fiedler/1"),
    (677, "spectrum_cheeger", "atlas.spectrum_cheeger/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (708, ("spectrum_cheeger", 1), "atlas.spectrum_cheeger/1"),
    (709, ("spectrum_fiedler", 1), "atlas.spectrum_fiedler/1"),
    (710, ("spectrum_laplacian", 1), "atlas.spectrum_laplacian/1"),
    (711, ("spectrum_request", 1), "atlas.spectrum_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (708, ("spectrum_cheeger", 1), "current"),
    (709, ("spectrum_fiedler", 1), "current"),
    (710, ("spectrum_laplacian", 1), "current"),
    (711, ("spectrum_request", 1), "current"),
)
