use super::*;

fn scheme(p: u32) -> NumericScheme {
    NumericScheme {
        schema: crate::SCHEMA_NUMERIC_SCHEME.into(),
        significand_bits: p,
        rounding: "nearest_even".into(),
        fma_contraction: "off".into(),
        overflow_observed: None,
        underflow_ftz: None,
    }
}

#[test]
fn unit_roundoff_is_two_to_minus_p() {
    assert_eq!(unit_roundoff(24), 2.0f64.powi(-24));
    assert_eq!(unit_roundoff(53), 2.0f64.powi(-53));
    assert_eq!(unit_roundoff(11), 2.0f64.powi(-11));
}

#[test]
fn gamma_two_f32_hand_value() {
    let u = unit_roundoff(24);
    let expected = (2.0 * u) / (1.0 - 2.0 * u);
    assert_eq!(gamma(2, u).unwrap(), expected);
    assert!((expected - 1.19209304e-7).abs() < 1e-13);
}

#[test]
fn gamma_f16_domain_boundary() {
    let u = unit_roundoff(11);
    assert!(matches!(
        gamma(4095, u),
        Err(NumericError::Undetermined(_))
    ));
    let g = gamma(2047, u).unwrap();
    assert!(g > 2000.0 && g < 2100.0);
}

#[test]
fn depth_accounting_hand_values() {
    assert_eq!(sequential_depth(5).unwrap(), 4);
    assert_eq!(pairwise_depth(1).unwrap(), 0);
    assert_eq!(pairwise_depth(8).unwrap(), 3);
    assert_eq!(pairwise_depth(9).unwrap(), 4);
    assert_eq!(blocked_depth(1024, 32).unwrap(), 62);
    assert_eq!(lane_depth(1024, 8).unwrap(), 130);
    assert!(sequential_depth(0).is_err());
}

#[test]
fn condition_number_hand_values() {
    // [2^24, 1, -2^24]: Σ|x| = 2^25+1, |Σx| = 1 ⇒ κ = 2^25+1
    let kappa = condition_number_from_sums(33554433.0, 1.0).unwrap();
    assert_eq!(kappa, 33554433.0);
    assert!(matches!(
        condition_number_from_sums(2.0, 0.0),
        Err(NumericError::Undetermined(_))
    ));
}

#[test]
fn associativity_bound_combines_gammas() {
    let u = unit_roundoff(24);
    let bad = associativity_bound(2, 2, u, 33554433.0).unwrap();
    assert!(bad > 8.0 && bad < 8.000002);
    assert!(matches!(
        associativity_bound(4095, 12, unit_roundoff(11), 1.0),
        Err(NumericError::Undetermined(_))
    ));
}

#[test]
fn certificate_conjunction_semantics() {
    let holds = |id: &str| Condition {
        id: id.into(),
        state: ConditionState::Holds,
    };
    let all: Vec<Condition> = ["C1", "C2", "C3", "C4", "C5"]
        .iter()
        .map(|s| holds(s))
        .collect();
    let certified = certificate_verdict(&all);
    assert_eq!(certified.verdict, "certified");
    assert!(certified.reasons.is_empty());

    let mut with_unknown = all.clone();
    with_unknown[3].state = ConditionState::Unknown;
    let und = certificate_verdict(&with_unknown);
    assert_eq!(und.verdict, "undetermined");
    assert_eq!(und.reasons, vec!["C4".to_string()]);

    let mut with_violation = all.clone();
    with_violation[4].state = ConditionState::Violated;
    let not = certificate_verdict(&with_violation);
    assert_eq!(not.verdict, "not_certified");
    assert_eq!(not.reasons, vec!["C5".to_string()]);

    assert_eq!(certificate_verdict(&[]).verdict, "undetermined");
}

#[test]
fn bound_ready_carries_depth_and_gamma() {
    let request = NumericRequest {
        scheme: scheme(24),
        topology: TopologyDeclaration {
            n: 16,
            kind: TopologyKind::Serial,
            leaf_order_digest: None,
        },
        sum_abs: 100.0,
        abs_sum: Some(80.0),
        second_topology: Some(TopologyDeclaration {
            n: 16,
            kind: TopologyKind::Pairwise,
            leaf_order_digest: None,
        }),
        measured_abs_error: Some(0.5),
        conditions: Vec::new(),
    };
    let bound = evaluate_numeric(&request).unwrap();
    assert_eq!(bound.topology.depth_k, 15);
    assert!(bound.gamma_k.is_some());
    assert!(bound.abs_bound.is_some());
    assert_eq!(bound.condition_number.unwrap(), 1.25);
    assert!(bound.bad_bound.is_some());
    assert!(bound.measured_ratio.is_some());
    assert_eq!(bound.certificate.verdict, "undetermined");
}

#[test]
fn ku_out_of_domain_is_undetermined_but_keeps_depth() {
    // f16, n=4096 serial: k=4095, ku≈2.0 ⇒ 界语言失效
    let request = NumericRequest {
        scheme: scheme(11),
        topology: TopologyDeclaration {
            n: 4096,
            kind: TopologyKind::Serial,
            leaf_order_digest: None,
        },
        sum_abs: 1024.0 * 128.0,
        abs_sum: None,
        second_topology: None,
        measured_abs_error: None,
        conditions: Vec::new(),
    };
    let bound = evaluate_numeric(&request).unwrap();
    assert_eq!(bound.status, "undetermined");
    assert!(bound.reason.as_ref().unwrap().contains("ku_ge_1"));
    assert!(bound.gamma_k.is_none());
    assert!(bound.abs_bound.is_none());
    // 深度记账保留
    assert_eq!(bound.topology.depth_k, 4095);
}
