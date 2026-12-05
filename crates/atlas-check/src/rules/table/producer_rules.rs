//! 语义 lint 层规则行：生产者产物、共享计划、度量基、闭包定点、晶体与消费图。

use super::super::*;

/// 本族规则行（顺序与原表逐条一致，id 只声明一次）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        // Python / 组装层生产者产物：契约层只验形状，下面四条验口径成对关系。
        // 归属语义 lint 层（与 model_manifest 的跨字段一致性同类），不是产物反推。
        Rule {
            id: ID_OPERATION_RESULT.to_string(),
            kind: "operation_result".to_string(),
            threshold: TH_OPERATION_RESULT.to_string(),
            remediation: FIX_OPERATION_RESULT.to_string(),
            check: check_operation_result,
        },
        Rule {
            id: ID_COMPOSITION_RESULT.to_string(),
            kind: "composition_result".to_string(),
            threshold: TH_COMPOSITION_RESULT.to_string(),
            remediation: FIX_COMPOSITION_RESULT.to_string(),
            check: check_composition_result,
        },
        Rule {
            id: ID_CAPTURE_RESULT.to_string(),
            kind: "capture_result".to_string(),
            threshold: TH_CAPTURE_RESULT.to_string(),
            remediation: FIX_CAPTURE_RESULT.to_string(),
            check: check_capture_result,
        },
        Rule {
            id: ID_TRAJ_TRACE.to_string(),
            kind: "traj_trace".to_string(),
            threshold: TH_TRAJ_TRACE.to_string(),
            remediation: FIX_TRAJ_TRACE.to_string(),
            check: check_traj_trace,
        },
        Rule {
            id: ID_CAPABILITY_PLAN_LAW.to_string(),
            kind: "capability_plan".to_string(),
            threshold: TH_CAPABILITY_PLAN_LAW.to_string(),
            remediation: FIX_CAPABILITY_PLAN_LAW.to_string(),
            check: check_capability_plan,
        },
        cooperation::rule(),
        Rule {
            id: ID_CAPABILITY_DISCOVERY_LAW.to_string(),
            kind: "capability_discovery".to_string(),
            threshold: TH_CAPABILITY_DISCOVERY_LAW.to_string(),
            remediation: FIX_CAPABILITY_DISCOVERY_LAW.to_string(),
            check: check_capability_discovery,
        },
        Rule {
            id: ID_SHARED_PLAN_STRUCTURE.to_string(),
            kind: "shared_plan".to_string(),
            threshold: TH_SHARED_PLAN_STRUCTURE.to_string(),
            remediation: FIX_SHARED_PLAN_STRUCTURE.to_string(),
            check: check_shared_plan,
        },
        Rule {
            id: ID_SHARED_PLAN_RESULT_COMPLETE.to_string(),
            kind: "shared_plan_result".to_string(),
            threshold: TH_SHARED_PLAN_RESULT_COMPLETE.to_string(),
            remediation: FIX_SHARED_PLAN_RESULT_COMPLETE.to_string(),
            check: check_shared_plan_result,
        },
        Rule {
            id: ID_CACHE_SUBSUMPTION_SOUND.to_string(),
            kind: "shared_plan_result".to_string(),
            threshold: TH_CACHE_SUBSUMPTION_SOUND.to_string(),
            remediation: FIX_CACHE_SUBSUMPTION_SOUND.to_string(),
            check: check_cache_subsumption,
        },
        Rule {
            id: ID_PLAN_BASIS_COVERAGE.to_string(),
            kind: "measurement_basis".to_string(),
            threshold: TH_PLAN_BASIS_COVERAGE.to_string(),
            remediation: FIX_PLAN_BASIS_COVERAGE.to_string(),
            check: check_plan_basis_coverage,
        },
        Rule {
            id: ID_SEMANTIC_HYPOTHESIS_SOUND.to_string(),
            kind: "semantic_hypothesis".to_string(),
            threshold: TH_SEMANTIC_HYPOTHESIS_SOUND.to_string(),
            remediation: FIX_SEMANTIC_HYPOTHESIS_SOUND.to_string(),
            check: check_semantic_hypothesis_sound,
        },
        Rule {
            id: ID_BASIS_COST_FACE_SOUND.to_string(),
            kind: "basis_cost_face".to_string(),
            threshold: TH_BASIS_COST_FACE_SOUND.to_string(),
            remediation: FIX_BASIS_COST_FACE_SOUND.to_string(),
            check: check_basis_cost_face_sound,
        },
        Rule {
            id: ID_RECEIPT_COLLECTION_SOUND.to_string(),
            kind: "receipt_collection".to_string(),
            threshold: TH_RECEIPT_COLLECTION_SOUND.to_string(),
            remediation: FIX_RECEIPT_COLLECTION_SOUND.to_string(),
            check: check_receipt_collection_sound,
        },
        Rule {
            id: ID_BASIS_COST_SELECTION_SOUND.to_string(),
            kind: "basis_cost_selection".to_string(),
            threshold: TH_BASIS_COST_SELECTION_SOUND.to_string(),
            remediation: FIX_BASIS_COST_SELECTION_SOUND.to_string(),
            check: check_basis_cost_selection_sound,
        },
        Rule {
            id: ID_CLOSURE_FIXPOINT.to_string(),
            kind: "capability_closure".to_string(),
            threshold: TH_CLOSURE_FIXPOINT.to_string(),
            remediation: FIX_CLOSURE_FIXPOINT.to_string(),
            check: check_closure_fixpoint,
        },
        Rule {
            id: ID_CRYSTAL_LINEAGE.to_string(),
            kind: "plan_crystal".to_string(),
            threshold: TH_CRYSTAL_LINEAGE.to_string(),
            remediation: FIX_CRYSTAL_LINEAGE.to_string(),
            check: check_crystal_lineage,
        },
        Rule {
            id: ID_SHARED_PLAN_RECEIPT_SOUND.to_string(),
            kind: "shared_plan_receipt".to_string(),
            threshold: TH_SHARED_PLAN_RECEIPT_SOUND.to_string(),
            remediation: FIX_SHARED_PLAN_RECEIPT_SOUND.to_string(),
            check: check_shared_plan_receipt_sound,
        },
        Rule {
            id: ID_CONSUMPTION_GRAPH_SOUND.to_string(),
            kind: "consumption_graph".to_string(),
            threshold: TH_CONSUMPTION_GRAPH_SOUND.to_string(),
            remediation: FIX_CONSUMPTION_GRAPH_SOUND.to_string(),
            check: check_consumption_graph_sound,
        },
        Rule {
            id: ID_CONSUMPTION_BUNDLE_SOUND.to_string(),
            kind: "consumption_bundle".to_string(),
            threshold: TH_CONSUMPTION_BUNDLE_SOUND.to_string(),
            remediation: FIX_CONSUMPTION_BUNDLE_SOUND.to_string(),
            check: check_consumption_bundle_sound,
        },
        Rule {
            id: ID_BACKEND_ROUTE_SOUND.to_string(),
            kind: "backend_resolution".to_string(),
            threshold: TH_BACKEND_ROUTE_SOUND.to_string(),
            remediation: FIX_BACKEND_ROUTE_SOUND.to_string(),
            check: check_backend_route_sound,
        },
    ]
}
