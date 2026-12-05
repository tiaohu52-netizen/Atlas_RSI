# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""契约分片 · family=process。

由 scripts/gen_python_contract.py 生成：一个 family 一片。
条目形如 (序号, 键, 值)：序号是条目在来源输出里的原始位置；
聚合器按序号归并，因此键顺序与来源输出逐项一致（与 family 的字典序无关）。
"""
from __future__ import annotations

SCHEMA_IDS_ENTRIES = (
    (102, "process_batch", "atlas.process_batch/1"),
    (103, "process_benchmark_arm", "atlas.process_benchmark_arm/1"),
    (104, "process_region_measures", "atlas.process_region_measures/1"),
    (105, "capture_taps", "atlas.capture.taps/1"),
    (106, "capture_result", "atlas.capture.result/1"),
    (107, "unit_evaluate_request", "atlas.unit_evaluate_request/1"),
    (108, "unit_result", "atlas.unit_result/1"),
    (109, "unit_transport_request", "atlas.unit_transport_request/1"),
    (110, "unit_transport", "atlas.unit_transport/1"),
    (111, "unit_composition_request", "atlas.unit_composition_request/1"),
    (112, "unit_composition", "atlas.unit_composition/1"),
    (113, "function_candidates_request", "atlas.function_candidates_request/1"),
    (114, "function_candidate", "atlas.function_candidate/1"),
    (115, "function_candidates_result", "atlas.function_candidates_result/1"),
    (116, "explanation_obligation", "atlas.explanation_obligation/1"),
    (117, "obligation_ledger", "atlas.obligation_ledger/1"),
    (118, "obligation_report", "atlas.obligation_report/1"),
    (119, "unit_trajectory_request", "atlas.unit_trajectory_request/1"),
    (120, "unit_trajectory", "atlas.unit_trajectory/1"),
    (121, "process_validation", "atlas.process_validation/1"),
    (122, "process_fork_comparison", "atlas.process_fork_comparison/1"),
    (123, "process_persistent_comparison", "atlas.process_persistent_comparison/1"),
    (124, "process_benchmark_comparison", "atlas.process_benchmark_comparison/1"),
    (125, "process_region_selection", "atlas.process_region_selection/1"),
)

ARTIFACT_IDS_ENTRIES = (
    (110, ("capture.result", 1), "atlas.capture.result/1"),
    (111, ("capture.taps", 1), "atlas.capture.taps/1"),
    (217, ("explanation_obligation", 1), "atlas.explanation_obligation/1"),
    (260, ("function_candidate", 1), "atlas.function_candidate/1"),
    (261, ("function_candidates_request", 1), "atlas.function_candidates_request/1"),
    (262, ("function_candidates_result", 1), "atlas.function_candidates_result/1"),
    (466, ("obligation_ledger", 1), "atlas.obligation_ledger/1"),
    (467, ("obligation_report", 1), "atlas.obligation_report/1"),
    (524, ("process_batch", 1), "atlas.process_batch/1"),
    (525, ("process_benchmark_arm", 1), "atlas.process_benchmark_arm/1"),
    (526, ("process_benchmark_comparison", 1), "atlas.process_benchmark_comparison/1"),
    (527, ("process_fork_comparison", 1), "atlas.process_fork_comparison/1"),
    (528, ("process_persistent_comparison", 1), "atlas.process_persistent_comparison/1"),
    (529, ("process_region_measures", 1), "atlas.process_region_measures/1"),
    (530, ("process_region_selection", 1), "atlas.process_region_selection/1"),
    (531, ("process_validation", 1), "atlas.process_validation/1"),
    (828, ("unit_composition", 1), "atlas.unit_composition/1"),
    (829, ("unit_composition_request", 1), "atlas.unit_composition_request/1"),
    (830, ("unit_evaluate_request", 1), "atlas.unit_evaluate_request/1"),
    (831, ("unit_result", 1), "atlas.unit_result/1"),
    (832, ("unit_trajectory", 1), "atlas.unit_trajectory/1"),
    (833, ("unit_trajectory_request", 1), "atlas.unit_trajectory_request/1"),
    (834, ("unit_transport", 1), "atlas.unit_transport/1"),
    (835, ("unit_transport_request", 1), "atlas.unit_transport_request/1"),
)

ARTIFACT_ID_STATES_ENTRIES = (
    (110, ("capture.result", 1), "current"),
    (111, ("capture.taps", 1), "current"),
    (217, ("explanation_obligation", 1), "current"),
    (260, ("function_candidate", 1), "current"),
    (261, ("function_candidates_request", 1), "current"),
    (262, ("function_candidates_result", 1), "current"),
    (466, ("obligation_ledger", 1), "current"),
    (467, ("obligation_report", 1), "current"),
    (524, ("process_batch", 1), "current"),
    (525, ("process_benchmark_arm", 1), "current"),
    (526, ("process_benchmark_comparison", 1), "current"),
    (527, ("process_fork_comparison", 1), "current"),
    (528, ("process_persistent_comparison", 1), "current"),
    (529, ("process_region_measures", 1), "current"),
    (530, ("process_region_selection", 1), "current"),
    (531, ("process_validation", 1), "current"),
    (828, ("unit_composition", 1), "current"),
    (829, ("unit_composition_request", 1), "current"),
    (830, ("unit_evaluate_request", 1), "current"),
    (831, ("unit_result", 1), "current"),
    (832, ("unit_trajectory", 1), "current"),
    (833, ("unit_trajectory_request", 1), "current"),
    (834, ("unit_transport", 1), "current"),
    (835, ("unit_transport_request", 1), "current"),
)
