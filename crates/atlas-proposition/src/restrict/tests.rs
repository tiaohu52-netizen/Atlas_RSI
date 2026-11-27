use crate::*;
use std::collections::BTreeMap;

fn values(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| item.to_string()).collect()
}

fn domain(axes: &[(&str, &[&str])]) -> Domain {
    let mut map = BTreeMap::new();
    for (axis, items) in axes {
        map.insert(axis.to_string(), values(items));
    }
    Domain { family: "toy".into(), axes: map }
}

fn provenance() -> Provenance {
    Provenance { session: "s1".into(), operation: "proposition.restrict_domain".into() }
}

fn proposition(dom: Domain) -> Proposition {
    define_proposition(DefineRequest {
        id: "p1".into(),
        statement: "depth=4 处失效的近似".into(),
        formula: "gap = f(depth)".into(),
        domain: dom,
        falsifier: Falsifier {
            measurement: "gap".into(),
            threshold: 0.1,
            direction: "abs_gt".into(),
        },
    })
    .unwrap()
}

fn attack(
    p: &Proposition,
    value: f64,
    uncertainty: Option<f64>,
    expected: f64,
    artifact: &str,
    axes: &[(&str, &str)],
) -> Counterexample {
    attack_proposition(AttackRequest {
        proposition: p.clone(),
        artifact: artifact.into(),
        artifact_digest: format!("sha256:{artifact}"),
        measurement: Measurement { quantity: "gap".into(), value, uncertainty },
        expected,
        object_axes: axes.iter().map(|(axis, v)| (axis.to_string(), v.to_string())).collect(),
        provenance: Provenance { session: "s1".into(), operation: "proposition.attack".into() },
    })
    .unwrap()
}

fn depth_domain() -> Domain {
    domain(&[("depth", &["1", "2", "3", "4", "5"])])
}

fn support_set(p: &Proposition) -> Vec<Counterexample> {
    ["1", "2", "3", "5"]
        .iter()
        .enumerate()
        .map(|(i, depth)| {
            attack(p, 1.05, Some(0.02), 1.0, &format!("a{i}"), &[("depth", depth)])
        })
        .collect()
}

#[test]
fn restrict_removes_the_refuted_point_and_keeps_the_original_counterexample() {
    let p = proposition(depth_domain());
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    assert_eq!(refuted.verdict, VERDICT_REFUTED);

    let out = restrict_domain(RestrictDomainRequest {
        proposition: p.clone(),
        counterexample: refuted.clone(),
        support: support_set(&p),
        provenance: provenance(),
    })
    .unwrap();

    assert_eq!(out.restricted_domain.axes["depth"], values(&["1", "2", "3", "5"]));
    assert_eq!(out.excluded["depth"], values(&["4"]));
    assert_eq!(out.law.status, STATUS_DOMAIN_RESTRICTED);
    assert_eq!(out.law.authority, AUTHORITY_PROPOSAL);
    assert_eq!(out.law.support.len(), 4);
    assert_eq!(out.law.counterexamples.len(), 1);
    assert_eq!(out.counterexample.artifact, "a4", "原始反例必须原样保留");
    assert!(domain_covers(&out.original_domain, &out.restricted_domain));
    assert!(
        !domain_covers(&out.restricted_domain, &domain(&[("depth", &["4"])])),
        "被证伪的点不得留在收窄后的域内"
    );
    // 修正消费边：缩域后的规律不再覆盖原命题域，不应被当作「被同一反例推翻」。
    assert!(!law_implicated(&out.law, &p));
    assert!(law_violations(&out.law).is_empty());
}

#[test]
fn restrict_rejects_same_id_with_a_different_formula() {
    let p = proposition(depth_domain());
    let mut refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    refuted.proposition_formula = "gap = g(depth)".into();
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p.clone(),
        counterexample: refuted,
        support: support_set(&p),
        provenance: provenance(),
    })
    .unwrap_err();
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("公式")),
        "{err:?}"
    );
}

#[test]
fn restrict_rejects_support_with_a_different_formula() {
    let p = proposition(depth_domain());
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    let mut support = support_set(&p);
    support[0].proposition_formula = "gap = g(depth)".into();
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support,
        provenance: provenance(),
    })
    .unwrap_err();
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("公式")),
        "{err:?}"
    );
}

#[test]
fn restrict_without_object_axes_stays_undetermined() {
    let p = proposition(depth_domain());
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[]);
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support: Vec::new(),
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
    assert!(
        matches!(&err, PropositionError::Undetermined(message) if message.contains("object_axes_absent")),
        "{err:?}"
    );
}

#[test]
fn restrict_refuses_when_the_axis_is_unbounded() {
    let p = proposition(domain(&[]));
    let mut refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[]);
    refuted.object_axes.insert("depth".into(), "4".into());
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support: Vec::new(),
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
    assert!(
        matches!(&err, PropositionError::Undetermined(message) if message.contains("axis_unbounded")),
        "{err:?}"
    );
}

#[test]
fn restrict_rejects_support_outside_the_new_domain() {
    let p = proposition(depth_domain());
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    // 支撑仍落在被剔除的 depth=4：不得为收窄后的规律作证。
    let stale = attack(&p, 1.05, Some(0.02), 1.0, "a4b", &[("depth", "4")]);
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p.clone(),
        counterexample: refuted.clone(),
        support: vec![stale],
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("support_outside_restricted_domain")),
        "{err:?}"
    );

    // 支撑缺轴取值：无法确认它在收窄域内，保持待定。
    let mut anonymous = attack(&p, 1.05, Some(0.02), 1.0, "a1", &[("depth", "1")]);
    anonymous.object_axes.clear();
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support: vec![anonymous],
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "undetermined");
    assert!(
        matches!(&err, PropositionError::Undetermined(message) if message.contains("support_axis_absent")),
        "{err:?}"
    );
}

/// 多轴同时剔值是保守子集：会连带剔除其它轴上的同值组合，绝不把已证伪点放回。
#[test]
fn restrict_across_two_axes_is_conservative() {
    let dom = domain(&[("depth", &["1", "2", "3", "4"]), ("width", &["16", "32"])]);
    let p = proposition(dom);
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4"), ("width", "16")]);
    let support = attack(&p, 1.05, Some(0.02), 1.0, "a1", &[("depth", "1"), ("width", "32")]);

    let out = restrict_domain(RestrictDomainRequest {
        proposition: p.clone(),
        counterexample: refuted.clone(),
        support: vec![support],
        provenance: provenance(),
    })
    .unwrap();
    assert_eq!(out.restricted_domain.axes["depth"], values(&["1", "2", "3"]));
    assert_eq!(out.restricted_domain.axes["width"], values(&["32"]));

    // (depth=1, width=16) 没有被直接测量，却因按轴剔值被排除：这是显式的保守让步。
    let cross = attack(&p, 1.05, Some(0.02), 1.0, "a1w16", &[("depth", "1"), ("width", "16")]);
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support: vec![cross],
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
}

#[test]
fn restrict_rejects_a_counterexample_with_a_borrowed_falsifier() {
    let p = proposition(depth_domain());
    let mut foreign = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    // 换一套判据仍能自洽地判 refuted，但它不是这条命题的判据：缩域不得借用。
    foreign.falsifier.threshold = 0.4;
    foreign.measurement.value = 2.0;
    foreign.measurement.uncertainty = Some(0.01);
    assert_eq!(
        recompute_verdict(&foreign.falsifier, &foreign.measurement, foreign.expected),
        VERDICT_REFUTED
    );
    let err = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: foreign,
        support: Vec::new(),
        provenance: provenance(),
    })
    .unwrap_err();
    assert_eq!(err.code(), "invalid_input");
    assert!(
        matches!(&err, PropositionError::Invalid(message) if message.contains("falsifier")),
        "{err:?}"
    );
}

#[test]
fn restrict_never_mints_authority_or_reference() {
    let p = proposition(depth_domain());
    let refuted = attack(&p, 1.5, Some(0.05), 1.0, "a4", &[("depth", "4")]);
    let support = support_set(&p);
    let out = restrict_domain(RestrictDomainRequest {
        proposition: p,
        counterexample: refuted,
        support,
        provenance: provenance(),
    })
    .unwrap();
    assert_eq!(out.authority, AUTHORITY_PROPOSAL);
    // 没有用户批准、没有带界迁移：参照必须保持待定。
    let err = law_reference(ReferenceRequest { law: out.law, ratification: None, provenance: provenance() }).unwrap_err();
    assert_eq!(err.code(), "undetermined");
}
