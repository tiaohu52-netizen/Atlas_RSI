# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=equivalence。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (300, "implementation_equivalence", "atlas.implementation_equivalence/1"),
    (301, "condition_manifest", "atlas.condition_manifest/1"),
    (302, "divergence_measurement", "atlas.divergence_measurement/1"),
    (303, "metamorphic_coverage_request", "atlas.metamorphic_coverage_request/1"),
    (304, "metamorphic_coverage", "atlas.metamorphic_coverage/1"),
    (305, "affine_representation", "atlas.affine_representation/1"),
    (306, "linear_equivalence", "atlas.linear_equivalence/1"),
    (307, "continuous_equivalence_report", "atlas.continuous_equivalence_report/1"),
    (308, "specimen_operator_report", "atlas.specimen_operator_report/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (17, ("affine_representation", 1), "atlas.affine_representation/1"),
    (142, ("condition_manifest", 1), "atlas.condition_manifest/1"),
    (147, ("continuous_equivalence_report", 1), "atlas.continuous_equivalence_report/1"),
    (192, ("divergence_measurement", 1), "atlas.divergence_measurement/1"),
    (305, ("implementation_equivalence", 1), "atlas.implementation_equivalence/1"),
    (353, ("linear_equivalence", 1), "atlas.linear_equivalence/1"),
    (399, ("metamorphic_coverage", 1), "atlas.metamorphic_coverage/1"),
    (400, ("metamorphic_coverage_request", 1), "atlas.metamorphic_coverage_request/1"),
    (699, ("specimen_operator_report", 1), "atlas.specimen_operator_report/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (17, ("affine_representation", 1), "current"),
    (142, ("condition_manifest", 1), "current"),
    (147, ("continuous_equivalence_report", 1), "current"),
    (192, ("divergence_measurement", 1), "current"),
    (305, ("implementation_equivalence", 1), "current"),
    (353, ("linear_equivalence", 1), "current"),
    (399, ("metamorphic_coverage", 1), "current"),
    (400, ("metamorphic_coverage_request", 1), "current"),
    (699, ("specimen_operator_report", 1), "current"),
)
