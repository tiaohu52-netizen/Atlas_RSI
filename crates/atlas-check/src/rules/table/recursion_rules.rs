//! 递归规则族：权重编辑、递归轮次/链/转移、仪器面与失效、内核改进与闸证据。

use super::super::*;

/// 本族规则行（顺序与原表逐条一致，id 只声明一次）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        Rule {
            id: ID_WEIGHTS_EDIT_SOUND.to_string(),
            kind: "weight_edit_result".to_string(),
            threshold: TH_WEIGHTS_EDIT_SOUND.to_string(),
            remediation: FIX_WEIGHTS_EDIT_SOUND.to_string(),
            check: check_weights_edit_sound,
        },
        Rule {
            id: ID_WEIGHTS_ADDRESS_SOUND.to_string(),
            kind: "weight_address_book".to_string(),
            threshold: TH_WEIGHTS_ADDRESS_SOUND.to_string(),
            remediation: FIX_WEIGHTS_ADDRESS_SOUND.to_string(),
            check: check_weights_address_sound,
        },
        Rule {
            id: ID_RECURSION_ROUND_SOUND.to_string(),
            kind: "recursion_report".to_string(),
            threshold: TH_RECURSION_ROUND_SOUND.to_string(),
            remediation: FIX_RECURSION_ROUND_SOUND.to_string(),
            check: check_recursion_round_sound,
        },
        Rule {
            id: ID_RECURSION_CHAIN_SOUND.to_string(),
            kind: "foundry_chain".to_string(),
            threshold: TH_RECURSION_CHAIN_SOUND.to_string(),
            remediation: FIX_RECURSION_CHAIN_SOUND.to_string(),
            check: check_recursion_chain_sound,
        },
        Rule {
            id: ID_RECURSION_TRANSITION_SOUND.to_string(),
            kind: "state_transition".to_string(),
            threshold: TH_RECURSION_TRANSITION_SOUND.to_string(),
            remediation: FIX_RECURSION_TRANSITION_SOUND.to_string(),
            check: check_recursion_transition_sound,
        },
        Rule {
            id: ID_RECURSION_TRANSITION_SOUND_2.to_string(),
            kind: "state_transition_2".to_string(),
            threshold: TH_RECURSION_TRANSITION_SOUND_2.to_string(),
            remediation: FIX_RECURSION_TRANSITION_SOUND_2.to_string(),
            check: check_recursion_transition_sound_2,
        },
        Rule {
            id: ID_RECURSION_CHAIN_SOUND_2.to_string(),
            kind: "foundry_chain_2".to_string(),
            threshold: TH_RECURSION_CHAIN_SOUND_2.to_string(),
            remediation: FIX_RECURSION_CHAIN_SOUND_2.to_string(),
            check: check_recursion_chain_sound_2,
        },
        Rule {
            id: ID_RECURSION_REGISTRY_SOUND.to_string(),
            kind: "action_registry".to_string(),
            threshold: TH_RECURSION_REGISTRY_SOUND.to_string(),
            remediation: FIX_RECURSION_REGISTRY_SOUND.to_string(),
            check: check_recursion_registry_sound,
        },
        Rule {
            id: ID_INSTRUMENT_STATE_SOUND.to_string(),
            kind: "instrument_state".to_string(),
            threshold: TH_INSTRUMENT_STATE_SOUND.to_string(),
            remediation: FIX_INSTRUMENT_STATE_SOUND.to_string(),
            check: check_instrument_state_sound,
        },
        Rule {
            id: ID_INSTRUMENT_FACES_SOUND.to_string(),
            kind: "instrument_faces".to_string(),
            threshold: TH_INSTRUMENT_FACES_SOUND.to_string(),
            remediation: FIX_INSTRUMENT_FACES_SOUND.to_string(),
            check: check_instrument_faces_sound,
        },
        Rule {
            id: ID_INSTRUMENT_INVALIDATION_SOUND.to_string(),
            kind: "instrument_invalidation".to_string(),
            threshold: TH_INSTRUMENT_INVALIDATION_SOUND.to_string(),
            remediation: FIX_INSTRUMENT_INVALIDATION_SOUND.to_string(),
            check: check_instrument_invalidation_sound,
        },
        Rule {
            id: ID_KERNEL_IMPROVEMENT_PLAN_SOUND.to_string(),
            kind: "kernel_improvement_plan".to_string(),
            threshold: TH_KERNEL_IMPROVEMENT_PLAN_SOUND.to_string(),
            remediation: FIX_KERNEL_IMPROVEMENT_PLAN_SOUND.to_string(),
            check: check_kernel_improvement_plan_sound,
        },
        Rule {
            id: ID_GATE_EVIDENCE_COLLECTION_SOUND.to_string(),
            kind: "gate_evidence_collection".to_string(),
            threshold: TH_GATE_EVIDENCE_COLLECTION_SOUND.to_string(),
            remediation: FIX_GATE_EVIDENCE_COLLECTION_SOUND.to_string(),
            check: check_gate_evidence_collection_sound,
        },
        Rule {
            id: ID_RECURSION_ROUND_SOUND_2.to_string(),
            kind: "recursion_report_2".to_string(),
            threshold: TH_RECURSION_ROUND_SOUND_2.to_string(),
            remediation: FIX_RECURSION_ROUND_SOUND_2.to_string(),
            check: check_recursion_round_sound_2,
        },
    ]
}
