//! 规则常量与注册表。
//!
//! 每条规则的 id、阈值、修法集中在这里；检查函数按主题放在子模块。

use std::sync::OnceLock;

use serde_json::Value;

use crate::report::{violation, Rule, Violation};
use crate::{KIND_ANY, KIND_BUNDLE, KIND_MODEL_MANIFEST, KIND_PROTOCOL, KIND_SCENE, KIND_SNAPSHOT};

mod assembly;
mod backend;
pub(crate) mod bundle;
mod capability;
mod capability_backend;
mod capability_closure;
mod cooperation;
mod shared_plan;
mod compute;
mod coupling;
mod envelope;
mod equivalence;
mod flow;
mod foundry;
mod function;
mod geometry;
mod manifest;
mod object;
mod obligation;
mod observe;
mod producer;
mod proposition;
mod protocol;
mod recursion;
mod response;
mod rsi;
mod scene;
mod session;
mod table;
mod unit;
mod weights;

use self::weights::{
    check_weights_address_sound, check_weights_edit_sound, FIX_WEIGHTS_ADDRESS_SOUND,
    FIX_WEIGHTS_EDIT_SOUND, ID_WEIGHTS_ADDRESS_SOUND, ID_WEIGHTS_EDIT_SOUND,
    TH_WEIGHTS_ADDRESS_SOUND, TH_WEIGHTS_EDIT_SOUND,
};
use self::backend::check_backend_semantics;
use self::compute::{
    check_comparison_semantics, check_compute_semantics, check_graph_arg_ports,
    check_graph_comparability, check_graph_identity_comparability, check_graph_level,
    check_graph_no_action, check_graph_op_declared, check_graph_orphan, check_graph_parameter_frame,
    check_graph_reference, check_graph_unit, check_graph_vector_frame, check_query_semantics,
};
use self::coupling::check_coupling_semantics;
use self::equivalence::{
    check_continuous_equivalence_sound, check_hybrid_report_sound, check_paper_report_sound,
    FIX_CONTINUOUS_EQUIVALENCE_SOUND, FIX_HYBRID_REPORT_SOUND, FIX_PAPER_REPORT_SOUND,
    ID_CONTINUOUS_EQUIVALENCE_SOUND, ID_HYBRID_REPORT_SOUND, ID_PAPER_REPORT_SOUND,
    TH_CONTINUOUS_EQUIVALENCE_SOUND, TH_HYBRID_REPORT_SOUND, TH_PAPER_REPORT_SOUND,
};
use self::envelope::{
    check_evidence_assessment, check_executable_witness, check_method_sensitivity,
    check_update_assessment, FIX_ASSESSMENT_CONSISTENCY, FIX_SENSITIVITY_CONSISTENCY,
    FIX_UPDATE_CONSISTENCY, FIX_WITNESS_CONSISTENCY, ID_ASSESSMENT_CONSISTENCY,
    ID_SENSITIVITY_CONSISTENCY, ID_UPDATE_CONSISTENCY, ID_WITNESS_CONSISTENCY,
    TH_ASSESSMENT_CONSISTENCY, TH_SENSITIVITY_CONSISTENCY, TH_UPDATE_CONSISTENCY,
    TH_WITNESS_CONSISTENCY,
};
use self::assembly::{
    check_capability_graph, check_component_definition, FIX_CAPABILITY_GRAPH,
    FIX_COMPONENT_DEFINITION, ID_CAPABILITY_GRAPH, ID_COMPONENT_DEFINITION, TH_CAPABILITY_GRAPH,
    TH_COMPONENT_DEFINITION,
};
use self::capability::{
    check_basis_cost_face_sound, check_basis_cost_selection_sound, check_capability_discovery,
    check_capability_plan, check_plan_basis_coverage, check_receipt_collection_sound,
    check_semantic_hypothesis_sound, FIX_BASIS_COST_FACE_SOUND, FIX_BASIS_COST_SELECTION_SOUND,
    FIX_CAPABILITY_DISCOVERY_LAW, FIX_CAPABILITY_PLAN_LAW, FIX_PLAN_BASIS_COVERAGE,
    FIX_RECEIPT_COLLECTION_SOUND, FIX_SEMANTIC_HYPOTHESIS_SOUND, ID_BASIS_COST_FACE_SOUND,
    ID_BASIS_COST_SELECTION_SOUND, ID_CAPABILITY_DISCOVERY_LAW, ID_CAPABILITY_PLAN_LAW,
    ID_PLAN_BASIS_COVERAGE, ID_RECEIPT_COLLECTION_SOUND, ID_SEMANTIC_HYPOTHESIS_SOUND,
    TH_BASIS_COST_FACE_SOUND, TH_BASIS_COST_SELECTION_SOUND, TH_CAPABILITY_DISCOVERY_LAW,
    TH_CAPABILITY_PLAN_LAW, TH_PLAN_BASIS_COVERAGE, TH_RECEIPT_COLLECTION_SOUND,
    TH_SEMANTIC_HYPOTHESIS_SOUND,
};
use self::capability_backend::{
    check_backend_route_sound, FIX_BACKEND_ROUTE_SOUND, ID_BACKEND_ROUTE_SOUND,
    TH_BACKEND_ROUTE_SOUND,
};
use self::capability_closure::{
    check_closure_fixpoint, check_consumption_bundle_sound, check_consumption_graph_sound,
    check_crystal_lineage, check_shared_plan_receipt_sound,
    check_recursion_catalog_attestation_offline, recursion_catalog_attestation_entry,
    FIX_CLOSURE_FIXPOINT, FIX_CONSUMPTION_BUNDLE_SOUND, FIX_CONSUMPTION_GRAPH_SOUND,
    FIX_CRYSTAL_LINEAGE, FIX_RECURSION_CATALOG_ATTESTATION, ID_RECURSION_CATALOG_ATTESTATION,
    TH_RECURSION_CATALOG_ATTESTATION, FIX_SHARED_PLAN_RECEIPT_SOUND, ID_CLOSURE_FIXPOINT,
    ID_CONSUMPTION_BUNDLE_SOUND, ID_CONSUMPTION_GRAPH_SOUND, ID_CRYSTAL_LINEAGE,
    ID_SHARED_PLAN_RECEIPT_SOUND, TH_CLOSURE_FIXPOINT, TH_CONSUMPTION_BUNDLE_SOUND,
    TH_CONSUMPTION_GRAPH_SOUND, TH_CRYSTAL_LINEAGE, TH_SHARED_PLAN_RECEIPT_SOUND,
};
pub use self::capability_closure::{check_bundle, BundleArtifactReport, BundleReport};
use self::shared_plan::{
    check_cache_subsumption, check_shared_plan, check_shared_plan_result,
    FIX_CACHE_SUBSUMPTION_SOUND, FIX_SHARED_PLAN_RESULT_COMPLETE, FIX_SHARED_PLAN_STRUCTURE,
    ID_CACHE_SUBSUMPTION_SOUND, ID_SHARED_PLAN_RESULT_COMPLETE, ID_SHARED_PLAN_STRUCTURE,
    TH_CACHE_SUBSUMPTION_SOUND, TH_SHARED_PLAN_RESULT_COMPLETE, TH_SHARED_PLAN_STRUCTURE,
};
use self::foundry::{
    check_foundry_axis_realized, check_foundry_cast_report, check_foundry_declare_validation,
    check_foundry_emergent_validation, check_foundry_fuzz_classification,
    check_foundry_identifiability, check_foundry_judge_calibration_sound,
    check_foundry_killrate_sound, check_foundry_killrate_summary_sound,
    check_foundry_math_validation, check_foundry_substitution_sound,
    check_foundry_truth_recovery, FIX_FOUNDRY_AXIS_REALIZED, FIX_FOUNDRY_CAST_REPORT,
    FIX_FOUNDRY_DECLARE_VALIDATION, FIX_FOUNDRY_EMERGENT_VALIDATION,
    FIX_FOUNDRY_FUZZ_CLASSIFICATION, FIX_FOUNDRY_IDENTIFIABILITY_SOUND,
    FIX_FOUNDRY_JUDGE_CALIBRATION_SOUND, FIX_FOUNDRY_KILLRATE_SOUND,
    FIX_FOUNDRY_KILLRATE_SUMMARY_SOUND, FIX_FOUNDRY_MATH_VALIDATION,
    FIX_FOUNDRY_SUBSTITUTION_SOUND, FIX_FOUNDRY_TRUTH_RECOVERY, ID_FOUNDRY_AXIS_REALIZED,
    ID_FOUNDRY_CAST_REPORT, ID_FOUNDRY_DECLARE_VALIDATION, ID_FOUNDRY_EMERGENT_VALIDATION,
    ID_FOUNDRY_FUZZ_CLASSIFICATION, ID_FOUNDRY_IDENTIFIABILITY_SOUND,
    ID_FOUNDRY_JUDGE_CALIBRATION_SOUND, ID_FOUNDRY_KILLRATE_SOUND,
    ID_FOUNDRY_KILLRATE_SUMMARY_SOUND, ID_FOUNDRY_MATH_VALIDATION,
    ID_FOUNDRY_SUBSTITUTION_SOUND, ID_FOUNDRY_TRUTH_RECOVERY, TH_FOUNDRY_AXIS_REALIZED,
    TH_FOUNDRY_CAST_REPORT, TH_FOUNDRY_DECLARE_VALIDATION, TH_FOUNDRY_EMERGENT_VALIDATION,
    TH_FOUNDRY_FUZZ_CLASSIFICATION, TH_FOUNDRY_IDENTIFIABILITY_SOUND,
    TH_FOUNDRY_JUDGE_CALIBRATION_SOUND, TH_FOUNDRY_KILLRATE_SOUND,
    TH_FOUNDRY_KILLRATE_SUMMARY_SOUND, TH_FOUNDRY_MATH_VALIDATION,
    TH_FOUNDRY_SUBSTITUTION_SOUND, TH_FOUNDRY_TRUTH_RECOVERY,
};
use self::recursion::{
    check_gate_evidence_collection_sound, check_improvement_proposal_sound,
    check_improvement_verdict_sound, check_instrument_faces_sound,
    check_instrument_invalidation_sound, check_instrument_state_sound,
    check_kernel_improvement_plan_sound, check_recursion_chain_sound,
    check_recursion_chain_sound_2, check_recursion_registry_sound, check_recursion_round_sound,
    check_recursion_round_sound_2, check_recursion_transition_sound,
    check_recursion_transition_sound_2, FIX_GATE_EVIDENCE_COLLECTION_SOUND,
    FIX_IMPROVEMENT_PROPOSAL_SOUND, FIX_IMPROVEMENT_VERDICT_SOUND, FIX_INSTRUMENT_FACES_SOUND,
    FIX_INSTRUMENT_INVALIDATION_SOUND, FIX_INSTRUMENT_STATE_SOUND,
    FIX_KERNEL_IMPROVEMENT_PLAN_SOUND, FIX_RECURSION_CHAIN_SOUND, FIX_RECURSION_CHAIN_SOUND_2,
    FIX_RECURSION_REGISTRY_SOUND, FIX_RECURSION_ROUND_SOUND, FIX_RECURSION_ROUND_SOUND_2,
    FIX_RECURSION_TRANSITION_SOUND, FIX_RECURSION_TRANSITION_SOUND_2,
    ID_GATE_EVIDENCE_COLLECTION_SOUND, ID_IMPROVEMENT_PROPOSAL_SOUND, ID_IMPROVEMENT_VERDICT_SOUND,
    ID_INSTRUMENT_FACES_SOUND, ID_INSTRUMENT_INVALIDATION_SOUND, ID_INSTRUMENT_STATE_SOUND,
    ID_KERNEL_IMPROVEMENT_PLAN_SOUND, ID_RECURSION_CHAIN_SOUND, ID_RECURSION_CHAIN_SOUND_2,
    ID_RECURSION_REGISTRY_SOUND, ID_RECURSION_ROUND_SOUND, ID_RECURSION_ROUND_SOUND_2,
    ID_RECURSION_TRANSITION_SOUND, ID_RECURSION_TRANSITION_SOUND_2,
    TH_GATE_EVIDENCE_COLLECTION_SOUND, TH_IMPROVEMENT_PROPOSAL_SOUND, TH_IMPROVEMENT_VERDICT_SOUND,
    TH_INSTRUMENT_FACES_SOUND, TH_INSTRUMENT_INVALIDATION_SOUND, TH_INSTRUMENT_STATE_SOUND,
    TH_KERNEL_IMPROVEMENT_PLAN_SOUND, TH_RECURSION_CHAIN_SOUND, TH_RECURSION_CHAIN_SOUND_2,
    TH_RECURSION_REGISTRY_SOUND, TH_RECURSION_ROUND_SOUND, TH_RECURSION_ROUND_SOUND_2,
    TH_RECURSION_TRANSITION_SOUND, TH_RECURSION_TRANSITION_SOUND_2,
};
use self::rsi::{
    check_rsi_round_feedback_sound, check_rsi_specimen_round_sound, FIX_RSI_ROUND_FEEDBACK_SOUND,
    FIX_RSI_SPECIMEN_ROUND_SOUND, ID_RSI_ROUND_FEEDBACK_SOUND, ID_RSI_SPECIMEN_ROUND_SOUND,
    TH_RSI_ROUND_FEEDBACK_SOUND, TH_RSI_SPECIMEN_ROUND_SOUND,
    check_rsi_readout_step_sound, FIX_RSI_READOUT_STEP_SOUND, ID_RSI_READOUT_STEP_SOUND,
    TH_RSI_READOUT_STEP_SOUND,
    check_placebo_axis_consistent, FIX_PLACEBO_AXIS_CONSISTENT, ID_PLACEBO_AXIS_CONSISTENT,
    TH_PLACEBO_AXIS_CONSISTENT,
    check_trigger_proposal_authority, FIX_TRIGGER_PROPOSAL_AUTHORITY,
    ID_TRIGGER_PROPOSAL_AUTHORITY, TH_TRIGGER_PROPOSAL_AUTHORITY,
    check_rsi_closed_loop_sound, check_rsi_coevolution_sound, check_rsi_curriculum_sound,
    check_rsi_debt_ledger_sound, check_rsi_debt_ticket_sound, check_rsi_discovery_sound,
    check_rsi_dynamic_feedback_sound,
    check_loop_audit, ID_LOOP_AUDIT, TH_LOOP_AUDIT, FIX_LOOP_AUDIT,
    check_rsi_emergence_sound, check_rsi_exhaustive_sound, check_rsi_judge_calibration_sound,
    check_rsi_jump_sound,
    check_rsi_machine_sound, check_rsi_projection_sound, check_rsi_proposals_sound,
    check_rsi_report_sound, check_rsi_retrieval_feedback_sound, check_rsi_specimen_lab_sound,
    check_rsi_storage_sound,
    check_rsi_substrate_sound, check_rsi_topology_real_sound, FIX_RSI_CLOSED_LOOP_SOUND,
    FIX_RSI_COEVOLUTION_SOUND, FIX_RSI_CURRICULUM_SOUND,
    FIX_RSI_DEBT_LEDGER_SOUND, FIX_RSI_DEBT_TICKET_SOUND, FIX_RSI_DISCOVERY_SOUND,
    FIX_RSI_EMERGENCE_SOUND, FIX_RSI_EXHAUSTIVE_SOUND, FIX_RSI_JUDGE_CALIBRATION_SOUND,
    FIX_RSI_JUMP_SOUND, FIX_RSI_MACHINE_SOUND, FIX_RSI_PROJECTION_SOUND,
    FIX_RSI_PROPOSALS_SOUND, FIX_RSI_REPORT_SOUND, FIX_RSI_RETRIEVAL_FEEDBACK_SOUND,
    FIX_RSI_DYNAMIC_FEEDBACK_SOUND, FIX_RSI_SPECIMEN_LAB_SOUND, FIX_RSI_STORAGE_SOUND,
    FIX_RSI_SUBSTRATE_SOUND, FIX_RSI_TOPOLOGY_REAL_SOUND, ID_RSI_CLOSED_LOOP_SOUND,
    ID_RSI_COEVOLUTION_SOUND,
    ID_RSI_CURRICULUM_SOUND, ID_RSI_DEBT_LEDGER_SOUND, ID_RSI_DEBT_TICKET_SOUND,
    ID_RSI_DISCOVERY_SOUND, ID_RSI_DYNAMIC_FEEDBACK_SOUND, ID_RSI_EMERGENCE_SOUND,
    ID_RSI_EXHAUSTIVE_SOUND, ID_RSI_JUDGE_CALIBRATION_SOUND, ID_RSI_JUMP_SOUND,
    ID_RSI_MACHINE_SOUND,
    ID_RSI_PROJECTION_SOUND, ID_RSI_PROPOSALS_SOUND, ID_RSI_REPORT_SOUND,
    ID_RSI_RETRIEVAL_FEEDBACK_SOUND,
    ID_RSI_SPECIMEN_LAB_SOUND, ID_RSI_STORAGE_SOUND, ID_RSI_SUBSTRATE_SOUND,
    ID_RSI_TOPOLOGY_REAL_SOUND,
    TH_RSI_CLOSED_LOOP_SOUND, TH_RSI_COEVOLUTION_SOUND, TH_RSI_CURRICULUM_SOUND,
    TH_RSI_DEBT_LEDGER_SOUND,
    TH_RSI_DEBT_TICKET_SOUND, TH_RSI_DISCOVERY_SOUND, TH_RSI_DYNAMIC_FEEDBACK_SOUND,
    TH_RSI_EMERGENCE_SOUND, TH_RSI_EXHAUSTIVE_SOUND, TH_RSI_JUDGE_CALIBRATION_SOUND, TH_RSI_JUMP_SOUND,
    TH_RSI_MACHINE_SOUND, TH_RSI_PROJECTION_SOUND, TH_RSI_PROPOSALS_SOUND,
    TH_RSI_REPORT_SOUND, TH_RSI_RETRIEVAL_FEEDBACK_SOUND, TH_RSI_SPECIMEN_LAB_SOUND,
    TH_RSI_STORAGE_SOUND, TH_RSI_SUBSTRATE_SOUND,
    TH_RSI_TOPOLOGY_REAL_SOUND,
};
use self::proposition::{
    check_counterexample_sound, check_law_quality_order_sound, check_law_reference_sound,
    check_law_revision_sound, check_law_sound, check_proposition_sound,
    check_reference_acceptance_sound, check_reference_evidence_sound, check_transfer_sound,
    FIX_COUNTEREXAMPLE_SOUND, FIX_LAW_QUALITY_ORDER_SOUND, FIX_LAW_REFERENCE_SOUND,
    FIX_LAW_REVISION_SOUND, FIX_LAW_SOUND, FIX_PROPOSITION_SOUND, FIX_REFERENCE_ACCEPTANCE_SOUND,
    FIX_REFERENCE_EVIDENCE_SOUND, FIX_TRANSFER_SOUND, ID_COUNTEREXAMPLE_SOUND,
    ID_LAW_QUALITY_ORDER_SOUND, ID_LAW_REFERENCE_SOUND, ID_LAW_REVISION_SOUND, ID_LAW_SOUND,
    ID_PROPOSITION_SOUND, ID_REFERENCE_ACCEPTANCE_SOUND, ID_REFERENCE_EVIDENCE_SOUND,
    ID_TRANSFER_SOUND, TH_COUNTEREXAMPLE_SOUND, TH_LAW_QUALITY_ORDER_SOUND, TH_LAW_REFERENCE_SOUND,
    TH_LAW_REVISION_SOUND, TH_LAW_SOUND, TH_PROPOSITION_SOUND, TH_REFERENCE_ACCEPTANCE_SOUND,
    TH_REFERENCE_EVIDENCE_SOUND, TH_TRANSFER_SOUND,
};
use self::geometry::{
    check_intervention_geometry, check_intervention_plan, check_mechanism_candidate,
    check_region_unit, FIX_GEOMETRY, FIX_MECHANISM, FIX_PLAN, FIX_REGION, ID_GEOMETRY,
    ID_MECHANISM, ID_PLAN, ID_REGION, TH_GEOMETRY, TH_MECHANISM, TH_PLAN, TH_REGION,
};
use self::manifest::check_model_manifest;
use self::producer::{
    check_capture_result, check_composition_result, check_operation_result, check_traj_trace,
    FIX_CAPTURE_RESULT, FIX_COMPOSITION_RESULT, FIX_OPERATION_RESULT, FIX_TRAJ_TRACE,
    ID_CAPTURE_RESULT, ID_COMPOSITION_RESULT, ID_OPERATION_RESULT, ID_TRAJ_TRACE,
    TH_CAPTURE_RESULT, TH_COMPOSITION_RESULT, TH_OPERATION_RESULT, TH_TRAJ_TRACE,
};
use self::function::{
    check_function_candidate, check_function_candidates, FIX_FUNCTION_CANDIDATE,
    FIX_FUNCTION_CANDIDATES, ID_FUNCTION_CANDIDATE, ID_FUNCTION_CANDIDATES,
    TH_FUNCTION_CANDIDATE, TH_FUNCTION_CANDIDATES,
};
use self::obligation::{
    check_explanation_obligation, check_obligation_ledger, check_obligation_report,
    FIX_EXPLANATION_OBLIGATION, FIX_OBLIGATION_LEDGER, FIX_OBLIGATION_REPORT,
    ID_EXPLANATION_OBLIGATION, ID_OBLIGATION_LEDGER, ID_OBLIGATION_REPORT,
    TH_EXPLANATION_OBLIGATION, TH_OBLIGATION_LEDGER, TH_OBLIGATION_REPORT,
};
use self::unit::{
    check_unit_composition, check_unit_result, check_unit_trajectory, check_unit_transport,
    FIX_UNIT_COMPOSITION, FIX_UNIT_RESULT, FIX_UNIT_TRAJECTORY, FIX_UNIT_TRANSPORT,
    ID_UNIT_RESULT, ID_UNIT_TRAJECTORY, TH_UNIT_COMPOSITION, TH_UNIT_RESULT, TH_UNIT_TRAJECTORY,
    TH_UNIT_TRANSPORT,
};
pub(crate) use self::unit::{ID_UNIT_COMPOSITION, ID_UNIT_TRANSPORT};
use self::table::{infer_registry, lint_registry};
use self::observe::{check_observation_plan_semantics, check_observation_semantics};
use self::response::{check_response_contrast, check_response_semantics};
use self::session::{
    check_model_view, check_session, check_session_revalidation, FIX_MODEL_VIEW,
    FIX_REVALIDATION, FIX_SESSION, ID_MODEL_VIEW, ID_REVALIDATION, ID_SESSION, TH_MODEL_VIEW,
    TH_REVALIDATION, TH_SESSION,
};
pub(crate) use self::flow::{check_flow_plan, is_plan};
use self::object::check_object_semantics;

use self::bundle::{
    check_bundle_axis_labels, check_bundle_caliber_n, check_bundle_no_infinite,
    check_bundle_script, check_bundle_value_base64, check_bundle_value_bytes,
    check_fitness_train_requires_hidden_drift,
};
use self::protocol::{
    check_protocol_error_location_key, check_protocol_response_single_layer,
    check_protocol_top_level_key,
};
use self::scene::{
    check_scene_edge_endpoints, check_scene_field_layer_ids, check_scene_instance_scale,
    infer_scene_bbox_overlap, infer_scene_depth, infer_scene_edge_coverage,
    infer_snapshot_n_bundles,
};

// ---------------------------------------------------------------------------
// 规则常量：id / 阈值 / 修法
//
// **为什么写成常量**：同一个规则的 id、阈值、修法要在「注册表」与「检查函数」两处出现。
// 分开写早晚漂移（注册表写 `≤ 0`，消息里写 `< 1`），
// 而负例测试断言的正是「消息里含注册表里的阈值与修法」—— 漂移会被测试当场抓住。
// ---------------------------------------------------------------------------

// 语义 lint 层 —— 作业图（没有 Rust schema，但有真实校验）
pub(crate) const ID_FLOW_PLAN: &str = "flow.plan_valid";

// 语义 lint 层 —— bundle
pub(crate) const ID_AXIS_LABELS: &str = "bundle.axis_labels_match_shape";
pub(crate) const TH_AXIS_LABELS: &str = "轴标签数与它所配那一维长度的差必须 ≤ 0，且轴数等于秩";
pub(crate) const FIX_AXIS_LABELS: &str = "把每条轴的 labels 补齐到与它那一维等长（秩 1 即 shape[0]），轴数改成等于 value.shape 的维数";

pub(crate) const ID_VALUE_BASE64: &str = "bundle.value_base64_decodable";
pub(crate) const TH_VALUE_BASE64: &str = "不可解码的 data_base64 数必须 ≤ 0";
pub(crate) const FIX_VALUE_BASE64: &str = "把 data_base64 重新按标准 base64 编码";

pub(crate) const ID_VALUE_BYTES: &str = "bundle.value_bytes_match_shape";
pub(crate) const TH_VALUE_BYTES: &str = "解码字节数与 shape 乘积×dtype 宽度的差必须 ≤ 0";
pub(crate) const FIX_VALUE_BYTES: &str = "按 shape 重新导出值，或把 dtype 改回真实类型";

pub(crate) const ID_NO_INF: &str = "bundle.no_infinite_value";
pub(crate) const TH_NO_INF: &str = "值为 Inf 的单元数必须 ≤ 0";
pub(crate) const FIX_NO_INF: &str = "把产生 Inf 的单元改回有限值，或按协议置为 NaN";

pub(crate) const ID_CALIBER_N: &str = "bundle.caliber_n_at_least_one";
pub(crate) const TH_CALIBER_N: &str = "caliber.n 必须 ≥ 1";
pub(crate) const FIX_CALIBER_N: &str = "补足参与聚合的行数，或在没有数据时不要产出这个 bundle";

pub(crate) const ID_SCRIPT: &str = "bundle.provenance_script_present";
pub(crate) const TH_SCRIPT: &str = "显式记录的复跑命令应有内容";
pub(crate) const FIX_SCRIPT: &str = "填入复跑命令，或省略此字段";

// 语义 lint 层 —— fitness
pub(crate) const ID_FITNESS_DRIFT: &str = "fitness.train_requires_hidden_drift";
pub(crate) const TH_FITNESS_DRIFT: &str = "verdict=train 且 drift_h=null 的条目数必须 ≤ 0";
pub(crate) const FIX_FITNESS_DRIFT: &str = "补 hidden drift 测量，或把判定改为 needs_measurement";

// 语义 lint 层 —— 模型清单（atlas.model_manifest/1）
pub(crate) const ID_MANIFEST_CONSISTENCY: &str = "model_manifest.roles_and_counts_consistent";
pub(crate) const TH_MANIFEST_CONSISTENCY: &str =
    "roles 与 role_params 的角色集合必须相同；n_unmapped 必须等于 unmapped 条数；层号不得重复；n_params=0 与「有角色」同时出现的次数必须 ≤ 0";
pub(crate) const FIX_MANIFEST_CONSISTENCY: &str =
    "重跑扫描，让 roles、role_params 与结构来自同一次扫描；扫不出的部分记进 unmapped，不要手填";

// 语义 lint 层 —— scene
pub(crate) const ID_INSTANCE_SCALE: &str = "scene.instance_scale_positive";
pub(crate) const TH_INSTANCE_SCALE: &str = "实例 scale 的每一维必须 > 0";
pub(crate) const FIX_INSTANCE_SCALE: &str = "把零尺寸实例的 scale 改成正数";

pub(crate) const ID_FIELD_LAYER_IDS: &str = "scene.field_layer_ids_match_values";
pub(crate) const TH_FIELD_LAYER_IDS: &str = "|layer_ids| 与 |values| 的差必须 ≤ 0";
pub(crate) const FIX_FIELD_LAYER_IDS: &str = "把 layer_ids 补齐到与 values 等长";

pub(crate) const ID_EDGE_ENDPOINT: &str = "scene.edge_endpoints_exist";
pub(crate) const TH_EDGE_ENDPOINT: &str = "悬空边端点数必须 ≤ 0";
pub(crate) const FIX_EDGE_ENDPOINT: &str = "把 from/to 改成实际存在的实例 id";

// 产物反推层 —— scene
pub(crate) const ID_BBOX: &str = "scene.instance_bbox_overlap";
pub(crate) const TH_BBOX: &str = "实例包围盒重叠体积占比必须 ≤ 1%";
pub(crate) const FIX_BBOX: &str = "把重叠的实例拉开距离，或改用 lane/column 通道分层摆放";

pub(crate) const ID_COVERAGE: &str = "scene.edge_endpoint_coverage";
pub(crate) const TH_COVERAGE: &str = "未被任何边引用的实例数必须 ≤ 0";
pub(crate) const FIX_COVERAGE: &str = "把孤立实例接进残差主干，或从 instances 里删掉它";

pub(crate) const ID_DEPTH: &str = "scene.depth_matches_instances";
pub(crate) const TH_DEPTH: &str = "实际最大层号+1 与 timeline.depth.n_layers 的差必须 ≤ 0";
pub(crate) const FIX_DEPTH: &str = "把 timeline.depth.n_layers 改成实际层数，或删掉越界的实例";

// 产物反推层 —— snapshot
pub(crate) const ID_N_BUNDLES: &str = "snapshot.n_bundles_matches_map";
pub(crate) const TH_N_BUNDLES: &str = "n_bundles 声明值与 bundles 实际条目数的差必须 ≤ 0";
pub(crate) const FIX_N_BUNDLES: &str = "把 n_bundles 改成实际条目数";

// 语义 lint 层 —— protocol（NDJSON 的一行）
pub(crate) const ID_PROTO_TOP_KEY: &str = "protocol.line_top_level_key";
pub(crate) const TH_PROTO_TOP_KEY: &str =
    "协议行顶层必须有 ≥ 1 个协议键（op / bundle / done / error / observe）";
pub(crate) const FIX_PROTO_TOP_KEY: &str = "把这一行包进 op / bundle / done / error / observe 之一";

pub(crate) const ID_PROTO_SINGLE_LAYER: &str = "protocol.response_single_layer";
pub(crate) const TH_PROTO_SINGLE_LAYER: &str = "响应行内层同名键的个数必须 ≤ 0";
pub(crate) const FIX_PROTO_SINGLE_LAYER: &str = "把内层多包的一层去掉，直接写成 {\"done\": {...}}";

pub(crate) const ID_PROTO_ERROR_WHERE: &str = "protocol.error_location_key";
pub(crate) const TH_PROTO_ERROR_WHERE: &str =
    "error 行里用了 location 键的个数必须 ≤ 0（线上键名是 where）";
pub(crate) const FIX_PROTO_ERROR_WHERE: &str = "把 location 改名成 where";

// 语义 lint 层 —— backend
pub(crate) const ID_BACKEND_MANIFEST: &str = "backend.manifest_semantic_contract";
pub(crate) const ID_BACKEND_REQUEST: &str = "backend.request_semantic_contract";
pub(crate) const ID_BACKEND_RESULT: &str = "backend.result_semantic_contract";
pub(crate) const ID_BACKEND_SELECTION: &str = "backend.selection_semantic_contract";
pub(crate) const TH_BACKEND_SEMANTICS: &str =
    "跨字段违规数必须 ≤ 0（ok 带值带单位、非 ok 带原因不带值、selection.ok 等于 matches 非空）";
pub(crate) const FIX_BACKEND_SEMANTICS: &str = "按 `atlas backend check` 报出的逐条原因修正产物";

// 语义 lint 层 —— computation
pub(crate) const ID_COMPUTATION: &str = "computation.semantic_contract";
pub(crate) const ID_COMPUTATION_RESULT: &str = "computation.result_semantic_contract";
pub(crate) const ID_COMPUTATION_DISPATCH: &str = "computation.dispatch_semantic_contract";
pub(crate) const TH_COMPUTE_SEMANTICS: &str =
    "跨字段违规数必须 ≤ 0（引用 ground、DAG 无环、输出单位等于端口单位、ok 带值带单位）";
pub(crate) const FIX_COMPUTE_SEMANTICS: &str = "按 `atlas compute check` 报出的逐条原因修正算术";

// 语义 lint 层 —— comparison
pub(crate) const ID_COMPARISON: &str = "comparison.semantic_contract";
pub(crate) const TH_COMPARISON: &str =
    "跨字段违规数必须 ≤ 0（身份不可比不带差值、结论与两侧值复算一致、跨产物同名引用有见证）";
pub(crate) const FIX_COMPARISON: &str =
    "按 `atlas compute compare` 的逐条原因修正比较产物；不可比或事实不足时保留 undetermined";

// 语义 lint 层 —— response（响应批次 / 跨空间对照报告）
pub(crate) const ID_RESPONSE_CONSISTENT: &str = "response.semantic_contract";
pub(crate) const TH_RESPONSE_CONSISTENT: &str =
    "跨字段违规数必须 ≤ 0（引用必须 ground、ready 带完整证据、非 ready 带原因、参数干预必须还原）";
pub(crate) const FIX_RESPONSE_CONSISTENT: &str =
    "按 `atlas check` 报出的逐条原因修正响应批次；缺证据不要补默认值";

pub(crate) const ID_RESPONSE_CONTRAST: &str = "response_contrast.semantic_contract";
pub(crate) const TH_RESPONSE_CONTRAST: &str =
    "跨字段违规数必须 ≤ 0（结论与数据点复算一致、发布读数可复原、不可比保留 undetermined）";
pub(crate) const FIX_RESPONSE_CONTRAST: &str =
    "按 `atlas check` 报出的逐条原因修正对照报告；判定不了的关系不要写成结论";

// 语义 lint 层 —— 嵌入式观测（计划 / 记录）
pub(crate) const ID_OBSERVATION_GRAPH: &str = "observe.plan_semantic_contract";
pub(crate) const ID_OBSERVATION: &str = "observe.record_semantic_contract";
pub(crate) const TH_OBSERVE_SEMANTICS: &str =
    "跨字段违规数必须 ≤ 0（L1 必须有 target、L2 必须离线可复算、primary 需消费方、ok 带值带单位）";
pub(crate) const FIX_OBSERVE_SEMANTICS: &str = "按 `atlas observe check` 报出的逐条原因修正观测计划";

// 语义 lint 层 —— computation 的图级规则
pub(crate) const ID_GRAPH_ORPHAN: &str = "graph.orphan_value";
pub(crate) const TH_GRAPH_ORPHAN: &str = "无出边且未登记为终点的输出端口数必须 ≤ 0（装饰值）";
pub(crate) const FIX_GRAPH_ORPHAN: &str =
    "把该端口接进下游节点，或登记为 outputs；不需要就删掉该节点";

pub(crate) const ID_GRAPH_NO_ACTION: &str = "graph.no_action_semantics";
pub(crate) const TH_GRAPH_NO_ACTION: &str =
    "以训练 / 裁定动作词开头的 op 节点数必须 ≤ 0（Atlas 只做求值）";
pub(crate) const FIX_GRAPH_NO_ACTION: &str =
    "把动作移出算术包，写成 `atlas.computation_dispatch/2` 的 proposal，交外部执行器与用户裁定";

pub(crate) const ID_GRAPH_UNIT: &str = "graph.unit_equality";
pub(crate) const TH_GRAPH_UNIT: &str = "边两端单位不等的条数必须 ≤ 0（不做隐式换算）";
pub(crate) const FIX_GRAPH_UNIT: &str = "让边两端 unit 严格相等，或新增显式的归一化节点";

pub(crate) const ID_GRAPH_REFERENCE: &str = "graph.reference_required";
pub(crate) const TH_GRAPH_REFERENCE: &str =
    "声明 require_reference 的输出需要自己的比较参照";
pub(crate) const FIX_GRAPH_REFERENCE: &str =
    "在需要比较的输出上填写 reference，直接读数可省略 require_reference";

pub(crate) const ID_GRAPH_LEVEL: &str = "graph.level_discipline";
pub(crate) const TH_GRAPH_LEVEL: &str =
    "级别与算术来源不符的节点数必须 ≤ 0（L2 不得访问模型 / 语料 / 硬件，L1 不得是纯内建算术，L3 不得直读 inputs 或 objects）";
pub(crate) const FIX_GRAPH_LEVEL: &str =
    "按节点的实际算术来源改 level：访问模型 / 语料 / 硬件的记 L1，纯内建算术记 L2，跨格点裁定记 L3 并补 reference";

pub(crate) const ID_GRAPH_COMPARABILITY: &str = "graph.comparability";
pub(crate) const TH_GRAPH_COMPARABILITY: &str =
    "跨 tokenizer 的 token 级值未经归一化直接合并的节点数必须 ≤ 0（不做隐式换算）";
pub(crate) const FIX_GRAPH_COMPARABILITY: &str =
    "先插入输出为 nat/char（或其它与 token 无关单位）的归一化节点，或把比较拆成两个条件化结论";

pub(crate) const ID_GRAPH_IDENTITY_COMPARABILITY: &str = "graph.identity_comparability";
pub(crate) const TH_GRAPH_IDENTITY_COMPARABILITY: &str =
    "同一量关系下身份 / 条件 facet 不一致的边数必须 ≤ 0（split / skeleton / alpha / seed 必须匹配或显式条件化）";
pub(crate) const FIX_GRAPH_IDENTITY_COMPARABILITY: &str =
    "让边两端的 operand_identity 一致；条件不同就显式声明条件化，不能静默合并";

pub(crate) const ID_GRAPH_PARAMETER_FRAME: &str = "graph.parameter_frame_comparability";
pub(crate) const TH_GRAPH_PARAMETER_FRAME: &str =
    "参数切片 frame / transforms / shape 不一致却参与相减或比较的条数必须 ≤ 0";
pub(crate) const FIX_GRAPH_PARAMETER_FRAME: &str =
    "统一 frame / transforms / shape，或新增显式的换算 / 对齐节点";

pub(crate) const ID_GRAPH_VECTOR_FRAME: &str = "graph.vector_frame_comparability";
pub(crate) const TH_GRAPH_VECTOR_FRAME: &str =
    "向量切片 frame / transforms / shape 不一致却参与相减或比较的条数必须 ≤ 0";
pub(crate) const FIX_GRAPH_VECTOR_FRAME: &str =
    "统一 frame / transforms / shape，或新增显式的换算 / 对齐节点";

pub(crate) const ID_GRAPH_ARG_PORTS: &str = "graph.arg_ports";
pub(crate) const TH_GRAPH_ARG_PORTS: &str =
    "元数 ≥ 2 的算子未按声明形参名写 args[].port 的条数必须 ≤ 0（不许按位置静默绑定）";
pub(crate) const FIX_GRAPH_ARG_PORTS: &str =
    "把 args[].port 改成签名里的形参名，并让实参按名归位；一元 op 保留 contract 的开放角色名";

pub(crate) const ID_GRAPH_OP_DECLARED: &str = "graph.op_declared";
pub(crate) const TH_GRAPH_OP_DECLARED: &str =
    "声明了级别但 op 未在公式 / 声明库定义，或仅声明的内核算子缺 @effect 的节点数必须 ≤ 0";
pub(crate) const FIX_GRAPH_OP_DECLARED: &str =
    "在 formulas/*.atlas（或文档的 meta.formula_sources）里 declare 该 op 的签名、@level 与 @effect=read|action；或把 level 留空交给 needs_backend";

// 语义 lint 层 —— L0 对象（model / corpus / variable / task / condition）
pub(crate) const ID_OBJECT_MODEL: &str = "object.model_contract";
pub(crate) const ID_OBJECT_CORPUS: &str = "object.corpus_contract";
pub(crate) const ID_OBJECT_VARIABLE: &str = "object.variable_contract";
pub(crate) const ID_OBJECT_TASK: &str = "object.task_contract";
pub(crate) const ID_OBJECT_CONDITION: &str = "object.condition_contract";
pub(crate) const TH_OBJECT_SEMANTICS: &str =
    "跨字段违规数必须 ≤ 0（schema 即种类、id 非空、数量型 facet 的 value/unit 成对）";
pub(crate) const FIX_OBJECT_SEMANTICS: &str =
    "按 `atlas check` 报出的逐条原因修正对象自述；缺 facet 不要补默认值";

// 语义 lint 层 —— query
pub(crate) const ID_QUERY: &str = "query.semantic_contract";
pub(crate) const ID_QUERY_RESULT: &str = "query.result_semantic_contract";
pub(crate) const TH_QUERY_SEMANTICS: &str =
    "跨字段违规数必须 ≤ 0（绑定 ground、target 单位一致、预算 ≥ 1、解类别与计数自洽）";
pub(crate) const FIX_QUERY_SEMANTICS: &str =
    "按 `atlas query check` / `atlas query run` 报出的逐条原因修正查询或结果";

// 语义 lint 层 —— coupling（problem / solution / route / maps）
//
// 规则表要求 id 全局唯一，所以按 kind 各给一个 id；
// 四个 kind 的检查逻辑共用 `check_coupling_semantics`，与 backend / compute 的分派风格一致。
pub(crate) const ID_COUPLING_PROBLEM: &str = "coupling.problem_semantic_contract";
pub(crate) const ID_COUPLING_SOLUTION: &str = "coupling.semantic_contract";
pub(crate) const ID_COUPLING_ROUTE: &str = "coupling.route_semantic_contract";
pub(crate) const ID_COUPLING_MAPS: &str = "coupling.maps_semantic_contract";
pub(crate) const TH_COUPLING: &str =
    "跨字段违规数必须 ≤ 0（problem 复用 validate；solution 的证书/剖面与逐格点读数复算一致；route 证书与主路一致；maps 的算子长度等于 dim_b×dim_g）";
pub(crate) const FIX_COUPLING: &str =
    "按 `atlas check` 报出的逐条原因修正耦合产物；只补测量，不补默认值";

// 产物反推层 —— model_space
pub(crate) const ID_SPACE_GROUNDING: &str = "space.references_grounded";
pub(crate) const TH_SPACE_GROUNDING: &str = "未 ground 的引用条数必须 ≤ 0";
pub(crate) const FIX_SPACE_GROUNDING: &str = "补上被引用的节点 / 实体，或把引用改成已声明 id";

/// 模型空间的引用必须全部 ground；悬空引用是违规，不是可以忽略的缺口。
fn check_space_grounding(artifact: &Value) -> Vec<Violation> {
    let space = match atlas_space::ModelSpace::from_json_value(artifact) {
        Ok(space) => space,
        Err(err) => {
            return vec![violation(
                ID_SPACE_GROUNDING,
                TH_SPACE_GROUNDING,
                FIX_SPACE_GROUNDING,
                &format!("model_space 无法解析：{err}"),
            )]
        }
    };
    let report = atlas_space::diagnose::diagnose(&space);
    report
        .violations
        .into_iter()
        .map(|message| {
            violation(
                ID_SPACE_GROUNDING,
                TH_SPACE_GROUNDING,
                FIX_SPACE_GROUNDING,
                &message,
            )
        })
        .collect()
}

// ---------------------------------------------------------------------------
// 规则注册表
// ---------------------------------------------------------------------------

/// 语义 lint 层规则表。
pub fn lint_rules() -> &'static [Rule] {
    static REGISTRY: OnceLock<Vec<Rule>> = OnceLock::new();
    REGISTRY.get_or_init(lint_registry).as_slice()
}

/// 产物反推层规则表。
pub fn infer_rules() -> &'static [Rule] {
    static REGISTRY: OnceLock<Vec<Rule>> = OnceLock::new();
    REGISTRY.get_or_init(infer_registry).as_slice()
}

/// 全部规则（两层合起来）。
pub fn rules() -> Vec<&'static Rule> {
    lint_rules().iter().chain(infer_rules().iter()).collect()
}

/// 按产物种类过滤规则（`any` 规则对所有种类都适用）。
pub fn rules_for_kind(kind: &str) -> Vec<&'static Rule> {
    rules()
        .into_iter()
        .filter(|rule| rule.kind == kind || rule.kind == KIND_ANY)
        .collect()
}

/// 按 id 取规则。
pub(crate) fn catalog_attestation_entry(
    artifact: &Value,
    context: Option<&crate::CatalogContext>,
) -> crate::CheckEntry {
    recursion_catalog_attestation_entry(artifact, context)
}

/// 按规则 id 在注册表里查静态规则；未知 id 返回 `None`，不构造兜底规则。
pub fn rule_by_id(id: &str) -> Option<&'static Rule> {
    rules().into_iter().find(|rule| rule.id == id)
}
