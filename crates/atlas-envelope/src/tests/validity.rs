//! 证据能力：更新有效性一族（相交 / 有界复用 / 反例界）。

use super::*;


#[test]
fn validity_distinguishes_unaffected_bounded_and_remeasure() {
    let unaffected = assess_validity(&revalidation_request(conclusion(vec![corpus_facet()], true), None, vec![corpus_facet()]))
        .expect("变更与结论不相关是判定结果");
    assert_eq!(unaffected.status, ValidityStatus::Unaffected);
    assert!(unaffected.overlap.is_empty());
    assert_eq!(unaffected.conclusion, "conclusion.nll-drop");

    let bounded = assess_validity(&revalidation(Some(0.4), vec![model_facet()])).expect("有界复用是判定结果");
    assert_eq!(bounded.status, ValidityStatus::Bounded);
    assert_eq!(bounded.overlap, vec!["model:m".to_string()]);
    assert_eq!((bounded.bound.as_ref().unwrap().value, bounded.margin.as_ref().unwrap().value), (0.4, 0.5));

    let unbounded = assess_validity(&revalidation(None, vec![model_facet()])).expect("缺界必须重测");
    assert_eq!(unbounded.status, ValidityStatus::MustRemeasure);
    assert!(unbounded.bound.is_none());
    assert!(unbounded.reasons[0].contains("没有同时声明 bound 与 margin"));

    let exceeded = assess_validity(&revalidation(Some(0.6), vec![model_facet()])).expect("界超过 margin 必须重测");
    assert_eq!(exceeded.status, ValidityStatus::MustRemeasure);
    assert!(exceeded.reasons[0].contains("旧结论不能沿用"));

    let incomplete = assess_validity(&revalidation_request(conclusion(vec![model_facet()], false), Some(0.1), vec![model_facet()]))
        .expect("依赖不完整必须重测");
    assert_eq!(incomplete.status, ValidityStatus::MustRemeasure);
    assert!(incomplete.reasons[0].contains("dependencies_complete=false"));
    for report in [&unaffected, &bounded, &unbounded, &exceeded, &incomplete] {
        assert!(!report.reasons.is_empty(), "每条判定都要能读出为什么");
        assert_eq!(report.schema, "atlas.update_assessment/1");
    }
}

#[test]
fn negative_change_bound_cannot_prove_validity() {
    let report = assess_validity(&revalidation(Some(-1.0), vec![model_facet()])).expect("负界是判定结果");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("必须非负"));
    assert_eq!(report.overlap, vec!["model:m".to_string()]);
    assert_eq!(report.bound.unwrap().value, -1.0);

    let negative_margin = assess_validity(&revalidation_request(
        ConclusionRecord { margin: Some(number(-0.5, Some("ratio"))), ..conclusion(vec![model_facet()], true) },
        Some(0.1),
        vec![model_facet()],
    ))
    .expect("负 margin 也是判定结果");
    assert_eq!(negative_margin.status, ValidityStatus::Undetermined);
    assert_eq!(negative_margin.margin.unwrap().value, -0.5);
}

#[test]
fn model_content_change_intersects_even_without_facet() {
    let omitted = assess_validity(&revalidation(None, Vec::new())).expect("漏写 facet 也必须给出判定");
    assert_eq!(omitted.status, ValidityStatus::MustRemeasure);
    assert_eq!(omitted.overlap, vec!["model:m".to_string()]);
    assert!(omitted.reasons[0].contains("相交"));

    let unknown_content = revalidation_request(
        conclusion(vec![DependencyFacet { kind: "model".into(), id: "m".into(), content: None }], true),
        None,
        vec![model_facet()],
    );
    let report = assess_validity(&unknown_content).expect("依赖内容未知也要给出判定");
    assert_eq!(report.overlap, vec!["model:m".to_string()]);
    assert_eq!(report.status, ValidityStatus::MustRemeasure);
}

#[test]
fn undetermined_when_change_is_self_contradictory() {
    let incomparable = assess_validity(&revalidation_request(
        ConclusionRecord { margin: Some(number(0.5, Some("count"))), ..conclusion(vec![model_facet()], true) },
        Some(0.4),
        vec![model_facet()],
    ))
    .expect("单位不可比是判定结果");
    assert_eq!(incomparable.status, ValidityStatus::Undetermined);
    assert!(incomparable.reasons[0].contains("单位不可比"));
    assert_eq!(incomparable.overlap, vec!["model:m".to_string()]);

    let non_finite = assess_validity(&revalidation(Some(f64::NAN), vec![model_facet()])).expect("非有限值是判定结果");
    assert_eq!(non_finite.status, ValidityStatus::Undetermined);
    assert!(non_finite.reasons[0].contains("非有限值"));

    let unknown_identity = RevalidationRequest {
        change: ModelChange { from: content("weights_sha256", ContentRef::UNKNOWN), ..model_change(None, vec![model_facet()]) },
        ..revalidation_request(conclusion(vec![model_facet()], true), None, vec![model_facet()])
    };
    let report = assess_validity(&unknown_identity).expect("内容未知是判定结果");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("unknown"));

    let nothing_changed = RevalidationRequest {
        change: ModelChange { to: content("weights_sha256", FROM), ..model_change(None, Vec::new()) },
        ..revalidation_request(conclusion(vec![model_facet()], true), None, Vec::new())
    };
    let report = assess_validity(&nothing_changed).expect("没有变更时也要如实说不能判定");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("没有变更可判定"));
}

