//! 产物反推层规则行：包围盒、覆盖、深度、束数与落地锚定。

use super::super::*;

/// 本层规则行（顺序与原表逐条一致）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        crate::cooperative_edit::rule(),
        crate::loop_efficiency::rule(),
        crate::cooperative_patch::rule(),
        Rule {
            id: ID_RECURSION_CATALOG_ATTESTATION.to_string(),
            kind: "recursion_report_2".to_string(),
            threshold: TH_RECURSION_CATALOG_ATTESTATION.to_string(),
            remediation: FIX_RECURSION_CATALOG_ATTESTATION.to_string(),
            check: check_recursion_catalog_attestation_offline,
        },
        Rule {
            id: ID_BBOX.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_BBOX.to_string(),
            remediation: FIX_BBOX.to_string(),
            check: infer_scene_bbox_overlap,
        },
        Rule {
            id: ID_COVERAGE.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_COVERAGE.to_string(),
            remediation: FIX_COVERAGE.to_string(),
            check: infer_scene_edge_coverage,
        },
        Rule {
            id: ID_DEPTH.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_DEPTH.to_string(),
            remediation: FIX_DEPTH.to_string(),
            check: infer_scene_depth,
        },
        Rule {
            id: ID_N_BUNDLES.to_string(),
            kind: KIND_SNAPSHOT.to_string(),
            threshold: TH_N_BUNDLES.to_string(),
            remediation: FIX_N_BUNDLES.to_string(),
            check: infer_snapshot_n_bundles,
        },
        Rule {
            id: ID_SPACE_GROUNDING.to_string(),
            kind: "model_space".to_string(),
            threshold: TH_SPACE_GROUNDING.to_string(),
            remediation: FIX_SPACE_GROUNDING.to_string(),
            check: check_space_grounding,
        },
    ]
}
