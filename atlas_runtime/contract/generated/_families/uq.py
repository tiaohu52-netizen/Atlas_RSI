# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=uq。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (320, "pce_expansion_request", "atlas.pce_expansion_request/1"),
    (321, "pce_expansion", "atlas.pce_expansion/1"),
    (322, "sobol_indices_request", "atlas.sobol_indices_request/1"),
    (323, "sobol_indices", "atlas.sobol_indices/1"),
    (324, "morris_screening_request", "atlas.morris_screening_request/1"),
    (325, "morris_screening", "atlas.morris_screening/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (446, ("morris_screening", 1), "atlas.morris_screening/1"),
    (447, ("morris_screening_request", 1), "atlas.morris_screening_request/1"),
    (500, ("pce_expansion", 1), "atlas.pce_expansion/1"),
    (501, ("pce_expansion_request", 1), "atlas.pce_expansion_request/1"),
    (688, ("sobol_indices", 1), "atlas.sobol_indices/1"),
    (689, ("sobol_indices_request", 1), "atlas.sobol_indices_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (446, ("morris_screening", 1), "current"),
    (447, ("morris_screening_request", 1), "current"),
    (500, ("pce_expansion", 1), "current"),
    (501, ("pce_expansion_request", 1), "current"),
    (688, ("sobol_indices", 1), "current"),
    (689, ("sobol_indices_request", 1), "current"),
)
