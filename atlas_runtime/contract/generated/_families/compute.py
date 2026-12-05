# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=compute。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (84, "computation", "atlas.computation/2"),
    (85, "computation_result", "atlas.computation_result/2"),
    (86, "computation_dispatch", "atlas.computation_dispatch/2"),
    (87, "computation_shard", "atlas.computation_shard/1"),
    (88, "comparison", "atlas.comparison/1"),
    (89, "query", "atlas.query/1"),
    (90, "query_result", "atlas.query_result/1"),
    (91, "model", "atlas.model/1"),
    (92, "corpus", "atlas.corpus/1"),
    (93, "variable", "atlas.variable/1"),
    (94, "task", "atlas.task/1"),
    (95, "condition", "atlas.condition/1"),
    (96, "derivation", "atlas.derivation/1"),
    (97, "nla_certificate_request", "atlas.nla_certificate_request/1"),
    (98, "nla_stability_certificate", "atlas.nla_stability_certificate/1"),
    (99, "nla_method_table", "atlas.nla_method_table/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (124, ("comparison", 1), "atlas.comparison/1"),
    (137, ("computation", 2), "atlas.computation/2"),
    (138, ("computation_dispatch", 2), "atlas.computation_dispatch/2"),
    (139, ("computation_result", 2), "atlas.computation_result/2"),
    (140, ("computation_shard", 1), "atlas.computation_shard/1"),
    (141, ("condition", 1), "atlas.condition/1"),
    (160, ("corpus", 1), "atlas.corpus/1"),
    (185, ("derivation", 1), "atlas.derivation/1"),
    (413, ("model", 1), "atlas.model/1"),
    (451, ("nla_certificate_request", 1), "atlas.nla_certificate_request/1"),
    (452, ("nla_method_table", 1), "atlas.nla_method_table/1"),
    (453, ("nla_stability_certificate", 1), "atlas.nla_stability_certificate/1"),
    (565, ("query", 1), "atlas.query/1"),
    (570, ("query_result", 1), "atlas.query_result/1"),
    (744, ("task", 1), "atlas.task/1"),
    (846, ("variable", 1), "atlas.variable/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (124, ("comparison", 1), "current"),
    (137, ("computation", 2), "current"),
    (138, ("computation_dispatch", 2), "current"),
    (139, ("computation_result", 2), "current"),
    (140, ("computation_shard", 1), "current"),
    (141, ("condition", 1), "current"),
    (160, ("corpus", 1), "current"),
    (185, ("derivation", 1), "current"),
    (413, ("model", 1), "current"),
    (451, ("nla_certificate_request", 1), "current"),
    (452, ("nla_method_table", 1), "current"),
    (453, ("nla_stability_certificate", 1), "current"),
    (565, ("query", 1), "current"),
    (570, ("query_result", 1), "current"),
    (744, ("task", 1), "current"),
    (846, ("variable", 1), "current"),
)
