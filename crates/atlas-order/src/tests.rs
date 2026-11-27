//! M6 接入测试：闭式参照全部手算（Sperner / Dilworth / Mirsky / 量化刻度），
//! 独立于被测实现。

use crate::order::*;
use crate::SCHEMA_ORDER_REQUEST;

fn axis(id: &str, direction: &str, quantum: f64) -> AxisDecl {
    AxisDecl {
        id: id.into(),
        direction: direction.into(),
        quantum,
        unit: None,
    }
}

fn candidate(id: &str, readings: &[(&str, f64)]) -> CandidateDecl {
    CandidateDecl {
        id: id.into(),
        readings: readings
            .iter()
            .map(|(axis, value)| ReadingDecl {
                axis: axis.to_string(),
                value: *value,
                caliber: Some("caliber-1".into()),
            })
            .collect(),
    }
}

fn candidate_with_caliber(id: &str, readings: &[(&str, f64, &str)]) -> CandidateDecl {
    CandidateDecl {
        id: id.into(),
        readings: readings
            .iter()
            .map(|(axis, value, caliber)| ReadingDecl {
                axis: axis.to_string(),
                value: *value,
                caliber: Some(caliber.to_string()),
            })
            .collect(),
    }
}

fn request(
    axes: Vec<AxisDecl>,
    candidates: Vec<CandidateDecl>,
    max_slices: Option<u32>,
    check_budget: Option<u32>,
) -> OrderRequest {
    OrderRequest {
        schema: Some(SCHEMA_ORDER_REQUEST.into()),
        id: Some("order-test".into()),
        axes,
        candidates,
        max_slices,
        check_budget,
        reference: None,
    }
}

#[test]
fn boolean_lattice_b3_matches_sperner_and_dilworth() {
    // 8 元素布尔格 B3：宽度 = 最大反链 = 最小链分解 = C(3,1) = 3，高度 = 4，
    // 分层规模 1,3,3,1，唯一极大元 s7。
    let axes = vec![
        axis("a", "max", 1.0),
        axis("b", "max", 1.0),
        axis("c", "max", 1.0),
    ];
    let mut candidates = Vec::new();
    for mask in 0..8u32 {
        candidates.push(candidate(
            &format!("s{mask}"),
            &[
                ("a", (mask & 1) as f64),
                ("b", ((mask >> 1) & 1) as f64),
                ("c", ((mask >> 2) & 1) as f64),
            ],
        ));
    }
    let report = evaluate_order(
        &request(axes, candidates, Some(64), Some(1000)),
        VIEW_STRUCTURE,
    )
    .unwrap();
    assert_eq!(report.status, "ready", "{report:#?}");
    assert_eq!(report.width_known_only, Some(3));
    assert_eq!(report.width_including_isolated, Some(3));
    assert_eq!(report.antichain.len(), 3);
    assert_eq!(report.chains.len(), 3);
    assert_eq!(report.height, Some(4));
    assert_eq!(
        report.layers.iter().map(|l| l.len()).collect::<Vec<_>>(),
        vec![1, 3, 3, 1]
    );
    assert_eq!(report.front, vec!["s7".to_string()]);
    assert_eq!(report.front_certain, vec!["s7".to_string()]);
    assert!(report.global_partial_order.unwrap_or(true));
}

#[test]
fn chain_of_five_has_width_one_and_height_five() {
    let axes = vec![axis("a", "max", 1.0)];
    let candidates: Vec<CandidateDecl> = (0..5)
        .map(|i| candidate(&format!("x{i}"), &[("a", i as f64)]))
        .collect();
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_STRUCTURE,
    )
    .unwrap();
    assert_eq!(report.status, "ready");
    assert_eq!(report.width_known_only, Some(1));
    assert_eq!(report.chains.len(), 1);
    assert_eq!(report.chains[0].len(), 5);
    assert_eq!(report.height, Some(5));
    assert_eq!(report.front, vec!["x4".to_string()]);
}

#[test]
fn three_way_tradeoff_is_an_antichain_of_width_three() {
    let axes = vec![axis("a", "max", 1.0), axis("b", "max", 1.0)];
    let candidates = vec![
        candidate("x", &[("a", 3.0), ("b", 0.0)]),
        candidate("y", &[("a", 0.0), ("b", 3.0)]),
        candidate("z", &[("a", 1.0), ("b", 1.0)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_ANTICHAIN,
    )
    .unwrap();
    assert_eq!(report.status, "ready");
    assert_eq!(report.width_known_only, Some(3));
    assert_eq!(report.antichain.len(), 3);
    assert_eq!(report.chains.len(), 3);
}

#[test]
fn tradeoff_pair_is_reported_as_tradeoff_not_undetermined() {
    let axes = vec![axis("a", "max", 1.0), axis("b", "max", 1.0)];
    let candidates = vec![
        candidate("x", &[("a", 2.0), ("b", 1.0)]),
        candidate("y", &[("a", 1.0), ("b", 2.0)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_DOMINANCE,
    )
    .unwrap();
    assert_eq!(report.status, "ready");
    assert_eq!(report.pairwise.len(), 1);
    assert_eq!(report.pairwise[0].relation, "tradeoff");
    assert_eq!(report.pairwise[0].left_better, vec!["a".to_string()]);
    assert_eq!(report.pairwise[0].right_better, vec!["b".to_string()]);
    assert!(!report.pairwise[0].conditional);
    assert_eq!(report.front.len(), 2);
}

#[test]
fn caliber_mismatch_is_a_named_conditional_gap() {
    let axes = vec![axis("a", "max", 1.0)];
    let candidates = vec![
        candidate_with_caliber("x", &[("a", 2.0, "c1")]),
        candidate_with_caliber("y", &[("a", 1.0, "c2")]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_DOMINANCE,
    )
    .unwrap();
    assert_eq!(report.pairwise[0].relation, "undetermined");
    assert!(report.pairwise[0].conditional);
    assert!(report.pairwise[0].gaps[0].contains("口径不等"));
    assert_eq!(report.status, "undetermined");
}

#[test]
fn non_finite_reading_is_named_not_zeroed() {
    let axes = vec![axis("a", "max", 1.0)];
    let candidates = vec![
        CandidateDecl {
            id: "x".into(),
            readings: vec![ReadingDecl {
                axis: "a".into(),
                value: f64::NAN,
                caliber: Some("c".into()),
            }],
        },
        candidate("y", &[("a", 1.0)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_DOMINANCE,
    )
    .unwrap();
    assert_eq!(report.pairwise[0].relation, "undetermined");
    assert!(report.pairwise[0].gaps[0].contains("非有限"));
}

#[test]
fn empty_candidate_set_is_undetermined() {
    let axes = vec![axis("a", "max", 1.0)];
    match evaluate_order(&request(axes, Vec::new(), Some(8), Some(1000)), VIEW_STRUCTURE) {
        Err(OrderError::Undetermined(reason)) => {
            assert!(reason.contains("candidates_empty"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn single_candidate_frontier_is_itself() {
    let axes = vec![axis("a", "max", 1.0)];
    let candidates = vec![candidate("x", &[("a", 1.0)])];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_FRONTIER,
    )
    .unwrap();
    assert_eq!(report.status, "ready");
    assert_eq!(report.front, vec!["x".to_string()]);
    assert_eq!(report.width_known_only, Some(1));
    assert_eq!(report.width_including_isolated, Some(1));
    assert_eq!(report.candidate_count, 1);
}

#[test]
fn cross_mode_cycle_withdraws_global_partial_order() {
    // x{a,b}、y{b,d}、z{d,a} 构造 x≺y≺z≺x（跨模式环）。
    let axes = vec![
        axis("a", "max", 1.0),
        axis("b", "max", 1.0),
        axis("d", "max", 1.0),
    ];
    let candidates = vec![
        candidate("x", &[("a", 1.0), ("b", 0.0)]),
        candidate("y", &[("b", 1.0), ("d", 0.0)]),
        candidate("z", &[("d", 1.0), ("a", 0.0)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(64), Some(1000)),
        VIEW_STRUCTURE,
    )
    .unwrap();
    assert!(report.transitivity_checked);
    assert_eq!(report.global_partial_order, Some(false));
    let witness = report.transitivity_witness.expect("必须给出 witness");
    assert_eq!(witness.len(), 3);
    let mut sorted = witness.clone();
    sorted.sort();
    assert_eq!(sorted, vec!["x".to_string(), "y".to_string(), "z".to_string()]);
    assert_eq!(report.status, "partial");
}

#[test]
fn slice_budget_is_reported_not_silently_truncated() {
    let axes = vec![
        axis("a", "max", 1.0),
        axis("b", "max", 1.0),
        axis("c", "max", 1.0),
    ];
    let mut candidates = Vec::new();
    for mask in 0..8u32 {
        candidates.push(candidate(
            &format!("s{mask}"),
            &[
                ("a", (mask & 1) as f64),
                ("b", ((mask >> 1) & 1) as f64),
                ("c", ((mask >> 2) & 1) as f64),
            ],
        ));
    }
    let report = evaluate_order(
        &request(axes, candidates, Some(2), Some(1000)),
        VIEW_STRUCTURE,
    )
    .unwrap();
    assert!(report.skipped_slices.unwrap_or(0) > 0);
    assert_eq!(report.status, "partial");
    assert!(report.reason.unwrap_or_default().contains("未枚举"));
}

#[test]
fn quantization_is_transitive_where_additive_tolerance_is_not() {
    // 设计卷的 r_y >= r_x - tol 在 tol=1 时会让 0 ≼ 0.9 ≼ 1.8 但不让 0 ≼ 1.8。
    // 量化刻度下三者分别落格 0, 1, 2，传递性由整数序保证。
    let axes = vec![axis("a", "max", 1.0)];
    let candidates = vec![
        candidate("lo", &[("a", 0.0)]),
        candidate("mid", &[("a", 0.9)]),
        candidate("hi", &[("a", 1.8)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_STRUCTURE,
    )
    .unwrap();
    assert_eq!(report.width_known_only, Some(1));
    assert_eq!(report.height, Some(3));
    assert_eq!(report.front, vec!["hi".to_string()]);
    assert!(report.global_partial_order.unwrap_or(false));
}

#[test]
fn min_direction_is_respected() {
    let axes = vec![axis("loss", "min", 1.0)];
    let candidates = vec![
        candidate("x", &[("loss", 1.0)]),
        candidate("y", &[("loss", 2.0)]),
    ];
    let report = evaluate_order(
        &request(axes, candidates, Some(8), Some(1000)),
        VIEW_DOMINANCE,
    )
    .unwrap();
    assert_eq!(report.pairwise[0].relation, "dominates");
    assert_eq!(report.pairwise[0].left_better, vec!["loss".to_string()]);
}
