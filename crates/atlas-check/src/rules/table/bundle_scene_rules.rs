//! 契约层规则行：数据束（axis/base64/bytes/Inf/caliber/script）、训练清单漂移与场景尺寸。

use super::super::*;

/// 本族规则行（顺序与原表逐条一致，id 只声明一次）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        Rule {
            id: ID_AXIS_LABELS.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_AXIS_LABELS.to_string(),
            remediation: FIX_AXIS_LABELS.to_string(),
            check: check_bundle_axis_labels,
        },
        Rule {
            id: ID_VALUE_BASE64.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_VALUE_BASE64.to_string(),
            remediation: FIX_VALUE_BASE64.to_string(),
            check: check_bundle_value_base64,
        },
        Rule {
            id: ID_VALUE_BYTES.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_VALUE_BYTES.to_string(),
            remediation: FIX_VALUE_BYTES.to_string(),
            check: check_bundle_value_bytes,
        },
        Rule {
            id: ID_NO_INF.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_NO_INF.to_string(),
            remediation: FIX_NO_INF.to_string(),
            check: check_bundle_no_infinite,
        },
        Rule {
            id: ID_CALIBER_N.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_CALIBER_N.to_string(),
            remediation: FIX_CALIBER_N.to_string(),
            check: check_bundle_caliber_n,
        },
        Rule {
            id: ID_SCRIPT.to_string(),
            kind: KIND_BUNDLE.to_string(),
            threshold: TH_SCRIPT.to_string(),
            remediation: FIX_SCRIPT.to_string(),
            check: check_bundle_script,
        },
        Rule {
            id: ID_MANIFEST_CONSISTENCY.to_string(),
            kind: KIND_MODEL_MANIFEST.to_string(),
            threshold: TH_MANIFEST_CONSISTENCY.to_string(),
            remediation: FIX_MANIFEST_CONSISTENCY.to_string(),
            check: check_model_manifest,
        },
        Rule {
            id: ID_FITNESS_DRIFT.to_string(),
            kind: "fitness".to_string(),
            threshold: TH_FITNESS_DRIFT.to_string(),
            remediation: FIX_FITNESS_DRIFT.to_string(),
            check: check_fitness_train_requires_hidden_drift,
        },
        Rule {
            id: ID_INSTANCE_SCALE.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_INSTANCE_SCALE.to_string(),
            remediation: FIX_INSTANCE_SCALE.to_string(),
            check: check_scene_instance_scale,
        },
        Rule {
            id: ID_FIELD_LAYER_IDS.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_FIELD_LAYER_IDS.to_string(),
            remediation: FIX_FIELD_LAYER_IDS.to_string(),
            check: check_scene_field_layer_ids,
        },
        Rule {
            id: ID_EDGE_ENDPOINT.to_string(),
            kind: KIND_SCENE.to_string(),
            threshold: TH_EDGE_ENDPOINT.to_string(),
            remediation: FIX_EDGE_ENDPOINT.to_string(),
            check: check_scene_edge_endpoints,
        },
    ]
}
