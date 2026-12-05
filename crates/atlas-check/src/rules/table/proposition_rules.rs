//! 命题器官规则族：改进提案与裁决、命题/反例、法与迁移、参考证据与算子报告。

use super::super::*;

/// 本族规则行（顺序与原表逐条一致，id 只声明一次）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        Rule {
            id: ID_IMPROVEMENT_PROPOSAL_SOUND.to_string(),
            kind: "improvement_proposal".to_string(),
            threshold: TH_IMPROVEMENT_PROPOSAL_SOUND.to_string(),
            remediation: FIX_IMPROVEMENT_PROPOSAL_SOUND.to_string(),
            check: check_improvement_proposal_sound,
        },
        Rule {
            id: ID_IMPROVEMENT_VERDICT_SOUND.to_string(),
            kind: "improvement_verdict".to_string(),
            threshold: TH_IMPROVEMENT_VERDICT_SOUND.to_string(),
            remediation: FIX_IMPROVEMENT_VERDICT_SOUND.to_string(),
            check: check_improvement_verdict_sound,
        },
        Rule {
            id: ID_PROPOSITION_SOUND.to_string(),
            kind: "proposition".to_string(),
            threshold: TH_PROPOSITION_SOUND.to_string(),
            remediation: FIX_PROPOSITION_SOUND.to_string(),
            check: check_proposition_sound,
        },
        Rule {
            id: ID_COUNTEREXAMPLE_SOUND.to_string(),
            kind: "counterexample".to_string(),
            threshold: TH_COUNTEREXAMPLE_SOUND.to_string(),
            remediation: FIX_COUNTEREXAMPLE_SOUND.to_string(),
            check: check_counterexample_sound,
        },
        Rule {
            id: ID_LAW_SOUND.to_string(),
            kind: "law".to_string(),
            threshold: TH_LAW_SOUND.to_string(),
            remediation: FIX_LAW_SOUND.to_string(),
            check: check_law_sound,
        },
        Rule {
            id: ID_LAW_REFERENCE_SOUND.to_string(),
            kind: "law_reference".to_string(),
            threshold: TH_LAW_REFERENCE_SOUND.to_string(),
            remediation: FIX_LAW_REFERENCE_SOUND.to_string(),
            check: check_law_reference_sound,
        },
        Rule {
            id: ID_TRANSFER_SOUND.to_string(),
            kind: "transfer".to_string(),
            threshold: TH_TRANSFER_SOUND.to_string(),
            remediation: FIX_TRANSFER_SOUND.to_string(),
            check: check_transfer_sound,
        },
        Rule {
            id: ID_REFERENCE_ACCEPTANCE_SOUND.to_string(),
            kind: "reference_acceptance".to_string(),
            threshold: TH_REFERENCE_ACCEPTANCE_SOUND.to_string(),
            remediation: FIX_REFERENCE_ACCEPTANCE_SOUND.to_string(),
            check: check_reference_acceptance_sound,
        },
        Rule {
            id: ID_LAW_REVISION_SOUND.to_string(),
            kind: "law_revision".to_string(),
            threshold: TH_LAW_REVISION_SOUND.to_string(),
            remediation: FIX_LAW_REVISION_SOUND.to_string(),
            check: check_law_revision_sound,
        },
        Rule {
            id: ID_LAW_QUALITY_ORDER_SOUND.to_string(),
            kind: "law_quality_order".to_string(),
            threshold: TH_LAW_QUALITY_ORDER_SOUND.to_string(),
            remediation: FIX_LAW_QUALITY_ORDER_SOUND.to_string(),
            check: check_law_quality_order_sound,
        },
        Rule {
            id: ID_REFERENCE_EVIDENCE_SOUND.to_string(),
            kind: "reference_evidence".to_string(),
            threshold: TH_REFERENCE_EVIDENCE_SOUND.to_string(),
            remediation: FIX_REFERENCE_EVIDENCE_SOUND.to_string(),
            check: check_reference_evidence_sound,
        },
        Rule {
            id: ID_CONTINUOUS_EQUIVALENCE_SOUND.to_string(),
            kind: "continuous_equivalence_report".to_string(),
            threshold: TH_CONTINUOUS_EQUIVALENCE_SOUND.to_string(),
            remediation: FIX_CONTINUOUS_EQUIVALENCE_SOUND.to_string(),
            check: check_continuous_equivalence_sound,
        },
        Rule {
            id: ID_PAPER_REPORT_SOUND.to_string(),
            kind: "specimen_operator_report".to_string(),
            threshold: TH_PAPER_REPORT_SOUND.to_string(),
            remediation: FIX_PAPER_REPORT_SOUND.to_string(),
            check: check_paper_report_sound,
        },
        Rule {
            id: ID_HYBRID_REPORT_SOUND.to_string(),
            kind: "specimen_operator_report".to_string(),
            threshold: TH_HYBRID_REPORT_SOUND.to_string(),
            remediation: FIX_HYBRID_REPORT_SOUND.to_string(),
            check: check_hybrid_report_sound,
        },
    ]
}
