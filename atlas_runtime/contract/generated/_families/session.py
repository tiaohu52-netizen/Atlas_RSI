# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=session。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (126, "model_view", "atlas.model_view/1"),
    (127, "session", "atlas.session/1"),
    (128, "session_report", "atlas.session_report/1"),
    (129, "session_revalidation", "atlas.session_revalidation/1"),
    (130, "session_open_request", "atlas.session_open_request/1"),
    (131, "session_append_request", "atlas.session_append_request/1"),
    (132, "session_revalidate_request", "atlas.session_revalidate_request/1"),
    (133, "measurement_session", "atlas.measurement_session/1"),
    (134, "measurement_artifact", "atlas.measurement_artifact/1"),
    (135, "measurement_plan", "atlas.measurement_plan/1"),
    (136, "measurement_run", "atlas.measurement_run/1"),
    (137, "measurement_route", "atlas.measurement_route/1"),
    (138, "measurement_ensemble", "atlas.measurement_ensemble/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (387, ("measurement_artifact", 1), "atlas.measurement_artifact/1"),
    (390, ("measurement_ensemble", 1), "atlas.measurement_ensemble/1"),
    (391, ("measurement_plan", 1), "atlas.measurement_plan/1"),
    (392, ("measurement_route", 1), "atlas.measurement_route/1"),
    (393, ("measurement_run", 1), "atlas.measurement_run/1"),
    (394, ("measurement_session", 1), "atlas.measurement_session/1"),
    (441, ("model_view", 1), "atlas.model_view/1"),
    (675, ("session", 1), "atlas.session/1"),
    (676, ("session_append_request", 1), "atlas.session_append_request/1"),
    (677, ("session_open_request", 1), "atlas.session_open_request/1"),
    (678, ("session_report", 1), "atlas.session_report/1"),
    (679, ("session_revalidate_request", 1), "atlas.session_revalidate_request/1"),
    (680, ("session_revalidation", 1), "atlas.session_revalidation/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (387, ("measurement_artifact", 1), "current"),
    (390, ("measurement_ensemble", 1), "current"),
    (391, ("measurement_plan", 1), "current"),
    (392, ("measurement_route", 1), "current"),
    (393, ("measurement_run", 1), "current"),
    (394, ("measurement_session", 1), "current"),
    (441, ("model_view", 1), "current"),
    (675, ("session", 1), "current"),
    (676, ("session_append_request", 1), "current"),
    (677, ("session_open_request", 1), "current"),
    (678, ("session_report", 1), "current"),
    (679, ("session_revalidate_request", 1), "current"),
    (680, ("session_revalidation", 1), "current"),
)
