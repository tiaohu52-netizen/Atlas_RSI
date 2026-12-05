//! 铸造厂规则族：报告、模糊测试、可辨识性、轴孪生、声明/涌现校验与杀伤率。

use super::super::*;

/// 本族规则行（顺序与原表逐条一致，id 只声明一次）。
pub(super) fn entries() -> Vec<Rule> {
    vec![
        Rule {
            id: ID_FOUNDRY_TRUTH_RECOVERY.to_string(),
            kind: "foundry_report".to_string(),
            threshold: TH_FOUNDRY_TRUTH_RECOVERY.to_string(),
            remediation: FIX_FOUNDRY_TRUTH_RECOVERY.to_string(),
            check: check_foundry_truth_recovery,
        },
        Rule {
            id: ID_FOUNDRY_FUZZ_CLASSIFICATION.to_string(),
            kind: "fuzz_report".to_string(),
            threshold: TH_FOUNDRY_FUZZ_CLASSIFICATION.to_string(),
            remediation: FIX_FOUNDRY_FUZZ_CLASSIFICATION.to_string(),
            check: check_foundry_fuzz_classification,
        },
        Rule {
            id: ID_FOUNDRY_IDENTIFIABILITY_SOUND.to_string(),
            kind: "identifiability".to_string(),
            threshold: TH_FOUNDRY_IDENTIFIABILITY_SOUND.to_string(),
            remediation: FIX_FOUNDRY_IDENTIFIABILITY_SOUND.to_string(),
            check: check_foundry_identifiability,
        },
        Rule {
            id: ID_FOUNDRY_AXIS_REALIZED.to_string(),
            kind: "axis_twins".to_string(),
            threshold: TH_FOUNDRY_AXIS_REALIZED.to_string(),
            remediation: FIX_FOUNDRY_AXIS_REALIZED.to_string(),
            check: check_foundry_axis_realized,
        },
        Rule {
            id: ID_FOUNDRY_MATH_VALIDATION.to_string(),
            kind: "math_validation".to_string(),
            threshold: TH_FOUNDRY_MATH_VALIDATION.to_string(),
            remediation: FIX_FOUNDRY_MATH_VALIDATION.to_string(),
            check: check_foundry_math_validation,
        },
        Rule {
            id: ID_FOUNDRY_DECLARE_VALIDATION.to_string(),
            kind: "declare_validation".to_string(),
            threshold: TH_FOUNDRY_DECLARE_VALIDATION.to_string(),
            remediation: FIX_FOUNDRY_DECLARE_VALIDATION.to_string(),
            check: check_foundry_declare_validation,
        },
        Rule {
            id: ID_FOUNDRY_EMERGENT_VALIDATION.to_string(),
            kind: "emergent_validation".to_string(),
            threshold: TH_FOUNDRY_EMERGENT_VALIDATION.to_string(),
            remediation: FIX_FOUNDRY_EMERGENT_VALIDATION.to_string(),
            check: check_foundry_emergent_validation,
        },
        Rule {
            id: ID_FOUNDRY_CAST_REPORT.to_string(),
            kind: "cast_report".to_string(),
            threshold: TH_FOUNDRY_CAST_REPORT.to_string(),
            remediation: FIX_FOUNDRY_CAST_REPORT.to_string(),
            check: check_foundry_cast_report,
        },
        Rule {
            id: ID_FOUNDRY_KILLRATE_SOUND.to_string(),
            kind: "killrate".to_string(),
            threshold: TH_FOUNDRY_KILLRATE_SOUND.to_string(),
            remediation: FIX_FOUNDRY_KILLRATE_SOUND.to_string(),
            check: check_foundry_killrate_sound,
        },
        Rule {
            id: ID_FOUNDRY_KILLRATE_SUMMARY_SOUND.to_string(),
            kind: "killrate_summary".to_string(),
            threshold: TH_FOUNDRY_KILLRATE_SUMMARY_SOUND.to_string(),
            remediation: FIX_FOUNDRY_KILLRATE_SUMMARY_SOUND.to_string(),
            check: check_foundry_killrate_summary_sound,
        },
        Rule {
            id: ID_FOUNDRY_JUDGE_CALIBRATION_SOUND.to_string(),
            kind: "judge_calibration".to_string(),
            threshold: TH_FOUNDRY_JUDGE_CALIBRATION_SOUND.to_string(),
            remediation: FIX_FOUNDRY_JUDGE_CALIBRATION_SOUND.to_string(),
            check: check_foundry_judge_calibration_sound,
        },
        Rule {
            id: ID_FOUNDRY_SUBSTITUTION_SOUND.to_string(),
            kind: "substitution_certificate".to_string(),
            threshold: TH_FOUNDRY_SUBSTITUTION_SOUND.to_string(),
            remediation: FIX_FOUNDRY_SUBSTITUTION_SOUND.to_string(),
            check: check_foundry_substitution_sound,
        },
    ]
}
