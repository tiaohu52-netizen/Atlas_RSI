//! 评分判据职责的测试：信息增益、债务杠杆与代理盲点。

use super::super::*;
use super::support::*;

#[test]
fn information_gain_is_zero_for_identical_and_positive_for_divergent() {
    let identical = mk_identical_probe("a", "gap");
    let identical_gain = information_gain(&identical, &policy()).expect("identical gain");
    assert_eq!(identical_gain.value, 0.0);
    assert_eq!(identical_gain.status.as_str(), "identical_outcomes");

    let divergent = mk_probe("b", "gap");
    let divergent_gain = information_gain(&divergent, &policy()).expect("divergent gain");
    assert!(
        divergent_gain.value > 0.0,
        "分歧结果必须有正信息增益，得到 {}",
        divergent_gain.value
    );
    assert_eq!(divergent_gain.status.as_str(), STATUS_MEASURED);
}

#[test]
fn cross_object_and_definitional_gain_is_zero() {
    let cross = mk_measurement_probe("cross", ["rank1", "rank2"], [1.0, 0.5]);
    let cross_gain = information_gain(&cross, &policy()).expect("cross gain");
    assert_eq!(cross_gain.value, 0.0);
    assert_eq!(
        cross_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );

    let definitional =
        mk_measurement_probe("definitional", ["median_lower", "median_upper"], [3.0, 5.0]);
    let definitional_gain = information_gain(&definitional, &policy()).expect("definitional gain");
    assert_eq!(definitional_gain.value, 0.0);
    assert_eq!(
        definitional_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );

    let same_hypothesis = mk_measurement_probe("same", ["law:x", "law:x"], [1.0, 2.0]);
    let same_gain = information_gain(&same_hypothesis, &policy()).expect("same gain");
    assert_eq!(same_gain.value, 0.0);
    assert_eq!(
        same_gain.status.as_str(),
        "insufficient_competing_hypotheses"
    );
}

#[test]
fn debt_leverage_cost_changes_ordering() {
    let ledger = ledger_with_tickets(&["t:consumer"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:consumer",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            2,
        )],
        ledger.clone(),
    );

    let cheap_a = mk_probe_with_cost("a", "gap_a", 1.0);
    let expensive_b = mk_probe_with_cost("b", "gap_b", 4.0);
    let (a_leverage, _) = debt_leverage(&cheap_a, &ledger, &proposals).expect("cheap a leverage");
    let (b_leverage, _) =
        debt_leverage(&expensive_b, &ledger, &proposals).expect("expensive b leverage");
    assert!(a_leverage > b_leverage, "低成本因子应得到更高杠杆");

    let expensive_a = mk_probe_with_cost("a", "gap_a", 4.0);
    let cheap_b = mk_probe_with_cost("b", "gap_b", 1.0);
    let (a_leverage, _) =
        debt_leverage(&expensive_a, &ledger, &proposals).expect("expensive a leverage");
    let (b_leverage, _) = debt_leverage(&cheap_b, &ledger, &proposals).expect("cheap b leverage");
    assert!(b_leverage > a_leverage, "成本互换后排序必须反转");
}

#[test]
fn debt_leverage_uses_downstream_depth_and_correct_direction() {
    let ledger = ledger_with_tickets(&["t:root", "t:mid", "t:leaf", "t:prereq"]);
    let proposals = proposals_with(
        vec![
            cap_prop(1, "t:root", SCHEMA_STORAGE_REPORT, Vec::new(), 0),
            cap_prop(
                2,
                "t:mid",
                "schema_mid",
                vec![SCHEMA_STORAGE_REPORT.into()],
                1,
            ),
            cap_prop(3, "t:leaf", "schema_leaf", vec!["schema_mid".into()], 2),
            cap_prop(4, "t:prereq", SCHEMA_STORAGE_REQUEST, Vec::new(), 5),
        ],
        ledger.clone(),
    );

    let mut root = mk_probe("root", "schema_root");
    root.produced_schemas = vec![SCHEMA_STORAGE_REPORT.into()];
    let (root_leverage, root_evidence) =
        debt_leverage(&root, &ledger, &proposals).expect("root leverage");
    assert!(root_leverage > 0.0);
    assert!(root_evidence.contains("深度="));

    let mut unrelated = mk_probe("unrelated", "schema_other");
    unrelated.produced_schemas.clear();
    let (unrelated_leverage, _) =
        debt_leverage(&unrelated, &ledger, &proposals).expect("unrelated leverage");
    assert_eq!(unrelated_leverage, 0.0);

    // 反向对照：probe 的 prerequisite 不是提案的 missing_input，不能算作满足。
    let mut wrong_direction = mk_probe("wrong", "schema_x");
    wrong_direction.produced_schemas.clear();
    wrong_direction
        .prerequisite_schemas
        .push("schema_probe_prereq".into());
    let (wrong_leverage, _) =
        debt_leverage(&wrong_direction, &ledger, &proposals).expect("wrong leverage");
    assert_eq!(wrong_leverage, 0.0);

    // 正确方向：提案产出 probe 的 prerequisite，probe 作为消费者随之解锁。
    let mut consumer = mk_probe("consumer", "schema_consumer");
    consumer.produced_schemas.clear();
    consumer
        .prerequisite_schemas
        .push(SCHEMA_STORAGE_REQUEST.into());
    let (consumer_leverage, _) =
        debt_leverage(&consumer, &ledger, &proposals).expect("consumer leverage");
    assert!(consumer_leverage > 0.0);
}

#[test]
fn produced_schemas_matches_proposal_missing_inputs() {
    let ledger = ledger_with_tickets(&["t:consumer"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:consumer",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            2,
        )],
        ledger.clone(),
    );
    let mut probe = mk_probe_with_cost("producer", "unrelated_gap_name", 2.0);
    probe.produced_schemas = vec![SCHEMA_STORAGE_REPORT.into()];
    let (leverage, evidence) =
        debt_leverage(&probe, &ledger, &proposals).expect("produced schema leverage");
    assert!(leverage > 0.0);
    assert!(evidence.contains("探针生产"));
}

#[test]
fn unknown_ticket_id_returns_error() {
    let ledger = ledger_with_tickets(&["t:known"]);
    let proposals = proposals_with(
        vec![cap_prop(
            1,
            "t:unknown",
            "schema.consumer",
            vec![SCHEMA_STORAGE_REPORT.into()],
            1,
        )],
        ledger.clone(),
    );
    let probe = mk_probe("producer", "gap");
    let error = debt_leverage(&probe, &ledger, &proposals).expect_err("未知工单必须失败");
    assert!(error.reason().contains("不在台账"));
}

#[test]
fn blind_spot_detects_delta_and_argmax_mismatch() {
    let current = mk_identical_probe("a", "gap");

    let delta_history = vec![audit_record(
        "a",
        Some(0.5),
        Some(-0.01),
        Some("bf16"),
        Some("bf16"),
        BLIND_DETECTED,
    )];
    let delta = blind_spot_analysis(&current, &delta_history).expect("delta analysis");
    assert!(delta.detected);
    assert_eq!(delta.status, BLIND_DETECTED);
    assert!(delta.penalty > 0.0);

    let argmax_history = vec![audit_record(
        "a",
        Some(0.0),
        Some(0.0),
        Some("bf16"),
        Some("svd1"),
        BLIND_NONE,
    )];
    let argmax = blind_spot_analysis(&current, &argmax_history).expect("argmax analysis");
    assert!(argmax.detected);
    assert!(argmax.evidence.contains("argmax_proxy"));

    let clean_history = vec![audit_record(
        "a",
        Some(0.0),
        Some(0.0),
        Some("svd1"),
        Some("svd1"),
        BLIND_NONE,
    )];
    let clean = blind_spot_analysis(&current, &clean_history).expect("clean analysis");
    assert!(!clean.detected);
    assert_eq!(clean.status.as_str(), BLIND_NONE);
}
