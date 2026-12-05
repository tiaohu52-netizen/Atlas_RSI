//! 研究轮次选择职责的测试：非法输入拒绝、平局排序、近因排他与可复算性。

use super::super::*;
use super::support::*;

#[test]
fn invalid_or_non_finite_inputs_are_rejected() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);

    let mut nan_cost = mk_carrier("a", 1.0, 0.8);
    nan_cost.cost = f64::NAN;
    assert!(matches!(
        select_research_round(&[nan_cost], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut inf_outcome = mk_carrier("a", 1.0, 0.8);
    inf_outcome.outcomes[1].sealed = Some(f64::INFINITY);
    assert!(matches!(
        select_research_round(&[inf_outcome], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut inf_proxy = mk_carrier("a", 1.0, 0.8);
    inf_proxy.proxy_score = Some(f64::INFINITY);
    assert!(matches!(
        select_research_round(&[inf_proxy], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut bad_comparator = mk_carrier("a", 1.0, 0.8);
    bad_comparator.comparator = "approx".into();
    assert!(matches!(
        select_research_round(&[bad_comparator], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let mut empty_metric = mk_carrier("a", 1.0, 0.8);
    empty_metric.metric.clear();
    assert!(matches!(
        select_research_round(&[empty_metric], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));

    let duplicate = vec![mk_carrier("a", 1.0, 0.8), mk_carrier("a", 1.0, 0.4)];
    assert!(matches!(
        select_research_round(&duplicate, &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));
}

#[test]
fn tie_break_and_audit_order_are_stable() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    let probes = vec![
        mk_carrier("carrier.b", 1.0, 0.8),
        mk_carrier("carrier.a", 1.0, 0.8),
    ];

    let selection = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("tie select");
    assert_eq!(selection.carrier.factor_id, "carrier.a");

    let order: Vec<&str> = selection
        .summary
        .audit_trail
        .iter()
        .map(|record| record.factor_id.as_str())
        .collect();
    assert_eq!(order, vec!["carrier.a", "carrier.b"]);

    let reversed = vec![
        mk_carrier("carrier.a", 1.0, 0.8),
        mk_carrier("carrier.b", 1.0, 0.8),
    ];
    let selection_reversed =
        select_research_round(&reversed, &ledger, &base, &policy(), &[], &model, 1)
            .expect("reversed tie select");
    assert_eq!(selection_reversed.carrier.factor_id, "carrier.a");
    assert_eq!(
        selection.summary.audit_trail,
        selection_reversed.summary.audit_trail
    );
}

#[test]
fn recency_exclusion_moves_research_frontier() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    // A 的封存分歧更大，原始信息增益更高；B 效应很小。
    let probes = vec![
        mk_carrier("carrier.a", 1.0, 0.0),
        mk_carrier("carrier.b", 1.0, 0.95),
    ];

    let mut previous = audit_record(
        "carrier.a",
        Some(0.0),
        Some(0.0),
        Some("baseline"),
        Some("baseline"),
        BLIND_NONE,
    );
    previous.round = 9;
    previous.selected_as = Some(ROLE_CHALLENGE_CARRIER.into());
    let history = vec![previous];

    // 窗口 = 载体候选数 2；第 10 轮距第 9 轮只有 1 轮，A 被排除。
    let near = select_research_round(&probes, &ledger, &base, &policy(), &history, &model, 10)
        .expect("near selection");
    assert_eq!(near.carrier.factor_id, "carrier.b");
    let near_record = near
        .summary
        .audit_trail
        .iter()
        .find(|record| record.factor_id == "carrier.b")
        .expect("carrier.b record");
    assert_eq!(
        near_record.selected_as.as_deref(),
        Some(ROLE_CHALLENGE_CARRIER)
    );
    assert_eq!(near_record.round, 10);

    // 第 12 轮距第 9 轮为 3，超出窗口，A 重新可选且原始增益更高。
    let far = select_research_round(&probes, &ledger, &base, &policy(), &history, &model, 12)
        .expect("far selection");
    assert_eq!(far.carrier.factor_id, "carrier.a");
}

#[test]
fn two_calls_are_field_equal() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    let probes = vec![
        mk_carrier("carrier.a", 1.0, 0.6),
        mk_probe("context.b", "gap"),
    ];

    let first = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("first selection");
    let second = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("second selection");
    assert_eq!(first, second);
}
