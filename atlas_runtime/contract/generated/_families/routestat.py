# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=routestat。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (547, "routestat_snapshot", "atlas.routestat_snapshot/1"),
    (548, "routestat_layer", "atlas.routestat_layer/1"),
    (549, "routestat_report", "atlas.routestat_report/1"),
    (550, "routestat_compare", "atlas.routestat_compare/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (624, ("routestat_compare", 1), "atlas.routestat_compare/1"),
    (625, ("routestat_layer", 1), "atlas.routestat_layer/1"),
    (626, ("routestat_report", 1), "atlas.routestat_report/1"),
    (627, ("routestat_snapshot", 1), "atlas.routestat_snapshot/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (624, ("routestat_compare", 1), "current"),
    (625, ("routestat_layer", 1), "current"),
    (626, ("routestat_report", 1), "current"),
    (627, ("routestat_snapshot", 1), "current"),
)
