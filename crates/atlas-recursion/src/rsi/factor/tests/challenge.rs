//! 挑战派生职责的测试：阈值来源、方向敏感与等值拒绝。

use super::super::*;
use super::support::*;

#[test]
fn challenge_threshold_comes_from_selected_measured_baseline() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);
    // 基线 1.0，编辑后 0.8：lt，阈值 = 1.0 + 0.5 × (0.8 − 1.0) = 0.9。
    let probes = vec![mk_carrier("carrier.a", 1.0, 0.8)];

    let selection = select_research_round(&probes, &ledger, &base, &policy(), &[], &model, 1)
        .expect("challenge select");
    assert_eq!(selection.challenge.threshold, 0.9);
    assert_eq!(selection.challenge.comparator.as_str(), "lt");
    assert_eq!(
        selection.summary.challenge_scope.as_str(),
        INTERVENTION_DECLARATION_EDIT
    );
    assert!(selection.challenge.falsifier.contains("一半"));
    assert!(selection
        .summary
        .challenge_evidence
        .contains("baseline=1.000000"));
}

#[test]
fn carrier_threshold_is_direction_aware() {
    let base = empty_proposals();
    let ledger = base.ledger.clone();
    let model = VirtualModelSpec::standard(7);

    let down = mk_carrier("carrier.down", 1.0, 0.8);
    let down_selection =
        select_research_round(&[down.clone()], &ledger, &base, &policy(), &[], &model, 1)
            .expect("down selection");
    assert_eq!(down_selection.challenge.comparator, "lt");
    assert!((down_selection.challenge.threshold - 0.9).abs() < 1e-12);

    let up = mk_carrier("carrier.up", 0.2, 0.6);
    let up_selection = select_research_round(&[up], &ledger, &base, &policy(), &[], &model, 1)
        .expect("up selection");
    assert_eq!(up_selection.challenge.comparator, "gt");
    assert!((up_selection.challenge.threshold - 0.4).abs() < 1e-12);

    let equal = mk_carrier("carrier.equal", 1.0, 1.0);
    assert!(!carrier_challengeable(&equal));
    assert!(matches!(
        select_research_round(&[equal], &ledger, &base, &policy(), &[], &model, 1),
        Err(RsiError::Invalid(_))
    ));
}
