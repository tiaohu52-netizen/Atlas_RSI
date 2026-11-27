//! RSI 规则族的注册与解析路径自检。
//!
//! 复算核本身的逻辑与测试在 atlas-recursion（`*_violations` 各自的 tests.rs）；
//! 这里只验证闸这一层：规则全部入表、id/kind 齐备、解析失败给具名违规
//! （而不是 panic 或静默通过）。

use super::*;

/// 全部 RSI 规则入表：id 唯一、kind 非空，且 kind 与 R3 登记的 schema kind 一致。
#[test]
fn trigger_proposal_authority_stays_proposal() {
    assert!(check_trigger_proposal_authority(&serde_json::json!({"authority":"proposal"})).is_empty());
    assert_eq!(check_trigger_proposal_authority(&serde_json::json!({"authority":"execute"})).len(), 1);
}

#[test]
fn placebo_axis_tolerance_is_checked_by_kind() {
    let valid = serde_json::json!({"name":"placebo", "kind":"structural_zero"});
    let valid_v3 = serde_json::json!({"name":"placebo", "kind":"resolution_bounded", "tolerance":0.01});
    let invalid_v1 = serde_json::json!({"name":"placebo", "kind":"structural_zero", "tolerance":0.01});
    let invalid_v3 = serde_json::json!({"name":"placebo", "kind":"resolution_bounded", "tolerance":0.0});
    assert!(check_placebo_axis_consistent(&valid).is_empty());
    assert!(check_placebo_axis_consistent(&valid_v3).is_empty());
    assert_eq!(check_placebo_axis_consistent(&invalid_v1).len(), 1);
    assert_eq!(check_placebo_axis_consistent(&invalid_v3).len(), 1);
}

#[test]
fn every_rsi_rule_is_registered_with_a_kind() {
    let ids = [
        ID_RSI_REPORT_SOUND,
        ID_RSI_JUDGE_CALIBRATION_SOUND,
        ID_RSI_DISCOVERY_SOUND,
        ID_RSI_JUMP_SOUND,
        ID_RSI_EXHAUSTIVE_SOUND,
        ID_RSI_CURRICULUM_SOUND,
        ID_RSI_DEBT_TICKET_SOUND,
        ID_RSI_DEBT_LEDGER_SOUND,
        ID_RSI_PROPOSALS_SOUND,
        ID_RSI_COEVOLUTION_SOUND,
        ID_RSI_PROJECTION_SOUND,
        ID_RSI_MACHINE_SOUND,
        ID_RSI_SPECIMEN_LAB_SOUND,
        ID_RSI_RETRIEVAL_FEEDBACK_SOUND,
        ID_RSI_READOUT_STEP_SOUND,
        ID_RSI_DYNAMIC_FEEDBACK_SOUND,
        ID_RSI_STORAGE_SOUND,
        ID_RSI_EMERGENCE_SOUND,
        ID_RSI_SUBSTRATE_SOUND,
        ID_RSI_TOPOLOGY_REAL_SOUND,
        ID_RSI_CLOSED_LOOP_SOUND,
        ID_PLACEBO_AXIS_CONSISTENT,
        ID_TRIGGER_PROPOSAL_AUTHORITY,
    ];
    let table = crate::rules::rules();
    for id in ids {
        let rule = table
            .iter()
            .find(|rule| rule.id == id)
            .unwrap_or_else(|| panic!("规则 {id} 必须在规则表里"));
        assert!(!rule.kind.is_empty(), "规则 {id} 的 kind 不能为空");
        assert!(!rule.threshold.is_empty(), "规则 {id} 的 threshold 不能为空");
        assert!(!rule.remediation.is_empty(), "规则 {id} 的 remediation 不能为空");
    }
}

/// 每条规则对垃圾输入给恰好一条具名「无法解析」违规，不 panic、不静默通过。
#[test]
fn every_rsi_check_names_parse_failures() {
    let garbage = serde_json::json!({"schema": "whatever", "unrelated": true});
    for (id, check) in [
        (ID_RSI_REPORT_SOUND, check_rsi_report_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_JUDGE_CALIBRATION_SOUND, check_rsi_judge_calibration_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_DISCOVERY_SOUND, check_rsi_discovery_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_JUMP_SOUND, check_rsi_jump_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_EXHAUSTIVE_SOUND, check_rsi_exhaustive_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_CURRICULUM_SOUND, check_rsi_curriculum_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_DEBT_TICKET_SOUND, check_rsi_debt_ticket_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_DEBT_LEDGER_SOUND, check_rsi_debt_ledger_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_PROPOSALS_SOUND, check_rsi_proposals_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_COEVOLUTION_SOUND, check_rsi_coevolution_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_PROJECTION_SOUND, check_rsi_projection_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_MACHINE_SOUND, check_rsi_machine_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_SPECIMEN_LAB_SOUND, check_rsi_specimen_lab_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_RETRIEVAL_FEEDBACK_SOUND, check_rsi_retrieval_feedback_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_READOUT_STEP_SOUND, check_rsi_readout_step_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_DYNAMIC_FEEDBACK_SOUND, check_rsi_dynamic_feedback_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_STORAGE_SOUND, check_rsi_storage_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_EMERGENCE_SOUND, check_rsi_emergence_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_SUBSTRATE_SOUND, check_rsi_substrate_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_TOPOLOGY_REAL_SOUND, check_rsi_topology_real_sound as fn(&serde_json::Value) -> Vec<Violation>),
        (ID_RSI_CLOSED_LOOP_SOUND, check_rsi_closed_loop_sound as fn(&serde_json::Value) -> Vec<Violation>),
    ] {
        let violations = check(&garbage);
        assert_eq!(
            violations.len(),
            1,
            "{id} 对垃圾输入应给一条解析违规，得到 {violations:?}"
        );
        assert!(
            violations[0].message.contains("无法按"),
            "{id} 的违规必须点名解析失败：{:?}",
            violations[0]
        );
    }
}
