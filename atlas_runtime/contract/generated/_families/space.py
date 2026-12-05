# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=space。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (65, "model_space", "atlas.model_space/1"),
    (66, "space_diagnosis", "atlas.space_diagnosis/1"),
    (67, "response", "atlas.response/1"),
    (68, "response_run", "atlas.response_run/1"),
    (69, "response_expectations", "atlas.response_expectations/1"),
    (70, "response_reconciliation", "atlas.response_reconciliation/1"),
    (71, "response_prompts", "atlas.response_prompts/1"),
    (72, "response_contrast", "atlas.response_contrast/1"),
    (73, "intervention_geometry", "atlas.intervention_geometry/1"),
    (74, "intervention_plan", "atlas.intervention_plan/1"),
    (75, "region_unit", "atlas.region_unit/1"),
    (76, "mechanism_candidate", "atlas.mechanism_candidate/1"),
    (77, "unit", "atlas.unit/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (321, ("intervention_geometry", 1), "atlas.intervention_geometry/1"),
    (322, ("intervention_plan", 1), "atlas.intervention_plan/1"),
    (395, ("mechanism_candidate", 1), "atlas.mechanism_candidate/1"),
    (434, ("model_space", 1), "atlas.model_space/1"),
    (588, ("region_unit", 1), "atlas.region_unit/1"),
    (599, ("response", 1), "atlas.response/1"),
    (600, ("response_contrast", 1), "atlas.response_contrast/1"),
    (601, ("response_expectations", 1), "atlas.response_expectations/1"),
    (602, ("response_prompts", 1), "atlas.response_prompts/1"),
    (603, ("response_reconciliation", 1), "atlas.response_reconciliation/1"),
    (604, ("response_run", 1), "atlas.response_run/1"),
    (690, ("space_diagnosis", 1), "atlas.space_diagnosis/1"),
    (827, ("unit", 1), "atlas.unit/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (321, ("intervention_geometry", 1), "current"),
    (322, ("intervention_plan", 1), "current"),
    (395, ("mechanism_candidate", 1), "current"),
    (434, ("model_space", 1), "current"),
    (588, ("region_unit", 1), "current"),
    (599, ("response", 1), "current"),
    (600, ("response_contrast", 1), "current"),
    (601, ("response_expectations", 1), "current"),
    (602, ("response_prompts", 1), "current"),
    (603, ("response_reconciliation", 1), "current"),
    (604, ("response_run", 1), "current"),
    (690, ("space_diagnosis", 1), "current"),
    (827, ("unit", 1), "current"),
)
