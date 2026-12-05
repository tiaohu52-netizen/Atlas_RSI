# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=cacheio。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (385, "cacheio_request", "atlas.cacheio_request/2"),
    (386, "cacheio", "atlas.cacheio/1"),
    (387, "forward_cache", "atlas.forward_cache/1"),
    (388, "forward_cache_plan", "atlas.forward_cache_plan/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (76, ("cacheio", 1), "atlas.cacheio/1"),
    (77, ("cacheio_request", 2), "atlas.cacheio_request/2"),
    (246, ("forward_cache", 1), "atlas.forward_cache/1"),
    (247, ("forward_cache_plan", 1), "atlas.forward_cache_plan/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (76, ("cacheio", 1), "current"),
    (77, ("cacheio_request", 2), "current"),
    (246, ("forward_cache", 1), "current"),
    (247, ("forward_cache_plan", 1), "current"),
)
