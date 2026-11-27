//! LP3 接入测试：层级开放、层级 → 可答性 / 面名、implies 强度关系、四态诚实协议。

use serde_json::json;

use crate::access_level::*;

fn level(level: &str, surface: &str, status: &str, schemas: &[&str]) -> AccessLevelDecl {
    AccessLevelDecl {
        level: level.into(),
        surface: surface.into(),
        status: status.into(),
        producible_schemas: schemas.iter().map(|s| s.to_string()).collect(),
        evidence_grades: vec!["synthetic_only".into()],
        implies: Vec::new(),
        origin: Some("contract_author".into()),
        cost: Default::default(),
    }
}

fn request() -> AccessLevelRequest {
    let mut request = AccessLevelRequest::new("demo_access");
    request.levels = vec![
        level("L0", "declaration", "available", &["atlas.arithmetic/1"]),
        level("L1", "weights", "available", &["atlas.weight_readout/1"]),
        level("L2", "activations", "unavailable", &["atlas.activation_readout/1"]),
        level("L3", "io_generation", "undetermined", &["atlas.io_witness/1"]),
        level("L4", "gradients", "available", &["atlas.gradient_readout/1"]),
    ];
    request.targets = vec![
        AccessLevelTarget {
            quantity: "weight_norm".into(),
            required_level: "L1".into(),
            required_schemas: vec!["atlas.weight_readout/1".into()],
            requires_model_access: Some(true),
            identifiability: Some("identifiable".into()),
        },
        AccessLevelTarget {
            quantity: "activation_norm".into(),
            required_level: "L2".into(),
            required_schemas: vec!["atlas.activation_readout/1".into()],
            requires_model_access: Some(true),
            identifiability: None,
        },
        AccessLevelTarget {
            quantity: "mystery".into(),
            required_level: "L9".into(),
            required_schemas: vec!["atlas.mystery/1".into()],
            requires_model_access: Some(true),
            identifiability: None,
        },
        AccessLevelTarget {
            quantity: "training_data_membership".into(),
            required_level: "L4".into(),
            required_schemas: vec!["atlas.membership/1".into()],
            requires_model_access: Some(true),
            identifiability: Some("unidentifiable".into()),
        },
    ];
    request
}

#[test]
fn usable_level_produces_declared_schemas() {
    let report = evaluate_access_levels(&request());
    let l1 = report
        .levels
        .iter()
        .find(|l| l.level == "L1")
        .expect("L1 verdict");
    assert!(l1.usable, "available ⇒ usable");
    assert_eq!(l1.status, "ready", "available 归一化为 ready");
    assert_eq!(l1.producible_schemas, vec!["atlas.weight_readout/1".to_string()]);
    assert!(l1.blocked_schemas.is_empty());
    assert!(l1.gaps.is_empty());
    // 层级 → capability 面名。
    assert_eq!(l1.surface, "weights");
}

#[test]
fn unusable_level_blocks_declared_schemas() {
    let report = evaluate_access_levels(&request());
    let l2 = report.levels.iter().find(|l| l.level == "L2").unwrap();
    assert!(!l2.usable, "unavailable ⇒ 不可用");
    assert_eq!(l2.status, "unavailable");
    assert!(l2.producible_schemas.is_empty(), "不可用 ⇒ 无产");
    assert_eq!(
        l2.blocked_schemas,
        vec!["atlas.activation_readout/1".to_string()],
        "声明了但阻塞的 schema 要点名"
    );
    assert_eq!(l2.gaps[0].kind, "missing_surface");
    let l3 = report.levels.iter().find(|l| l.level == "L3").unwrap();
    assert!(!l3.usable, "undetermined ⇒ 不可用");
    assert_eq!(l3.status, "undetermined");
}

#[test]
fn target_answerable_when_level_usable_and_schemas_producible() {
    let report = evaluate_access_levels(&request());
    let target = report
        .targets
        .iter()
        .find(|t| t.quantity == "weight_norm")
        .unwrap();
    assert_eq!(target.status, "answerable");
    assert_eq!(target.producible_schemas, vec!["atlas.weight_readout/1".to_string()]);
    assert_eq!(target.evidence_ceiling, "synthetic_only");
    assert!(target.gaps.is_empty());
}

#[test]
fn target_undeclared_level_is_undetermined() {
    let report = evaluate_access_levels(&request());
    let target = report
        .targets
        .iter()
        .find(|t| t.quantity == "mystery")
        .unwrap();
    assert_eq!(target.status, "undetermined", "未声明层级 ⇒ undetermined");
    assert_eq!(target.gaps[0].kind, "undeclared_level");
}

#[test]
fn target_unavailable_level_is_undetermined() {
    let report = evaluate_access_levels(&request());
    let target = report
        .targets
        .iter()
        .find(|t| t.quantity == "activation_norm")
        .unwrap();
    assert_eq!(target.status, "undetermined", "层级不可用 ⇒ undetermined");
    assert_eq!(target.gaps[0].kind, "missing_surface");
}

#[test]
fn target_missing_schema_is_partial_or_undetermined() {
    let mut request = request();
    request.targets = vec![AccessLevelTarget {
        quantity: "mixed".into(),
        required_level: "L1".into(),
        required_schemas: vec![
            "atlas.weight_readout/1".into(),
            "atlas.activation_readout/1".into(),
        ],
        requires_model_access: Some(true),
        identifiability: None,
    }];
    let report = evaluate_access_levels(&request);
    let target = &report.targets[0];
    assert_eq!(target.status, "partial", "部分 schema 可产 ⇒ partial");
    assert_eq!(target.producible_schemas, vec!["atlas.weight_readout/1".to_string()]);
    assert_eq!(target.gaps[0].kind, "schema_not_producible");

    // 全都不可产 ⇒ undetermined。
    request.targets[0].required_schemas = vec!["atlas.activation_readout/1".into()];
    let report = evaluate_access_levels(&request);
    assert_eq!(report.targets[0].status, "undetermined");
}

#[test]
fn stronger_level_satisfies_lower_required_level_via_declared_implies() {
    let mut request = request();
    // L4 隐含 L2：L2 不可用时，L4 可用仍能满足 L2 需求。
    request.levels[4].implies = vec!["L2".into()];
    request.targets = vec![AccessLevelTarget {
        quantity: "activation_norm".into(),
        required_level: "L2".into(),
        required_schemas: vec!["atlas.activation_readout/1".into()],
        requires_model_access: Some(true),
        identifiability: None,
    }];
    // L4 只声明了 gradient_readout，不产 activation_readout ⇒ 层级满足但 schema 缺。
    let report = evaluate_access_levels(&request);
    let target = &report.targets[0];
    assert_eq!(target.status, "undetermined", "层级满足但 schema 不可产");
    assert_eq!(target.gaps[0].kind, "schema_not_producible");
    // 让 L4 也产 activation_readout ⇒ answerable。
    request.levels[4].producible_schemas = vec![
        "atlas.gradient_readout/1".into(),
        "atlas.activation_readout/1".into(),
    ];
    let report = evaluate_access_levels(&request);
    assert_eq!(report.targets[0].status, "answerable");
}

#[test]
fn unidentifiable_target_stays_undetermined_even_with_backend() {
    let report = evaluate_access_levels(&request());
    let target = report
        .targets
        .iter()
        .find(|t| t.quantity == "training_data_membership")
        .unwrap();
    assert_eq!(target.status, "undetermined");
    assert_eq!(target.gaps[0].kind, "unidentifiable");
    assert_eq!(target.evidence_ceiling, "none");
}

#[test]
fn report_emits_capability_request_fragment_with_normalized_status() {
    let report = evaluate_access_levels(&request());
    let fragment = &report.capability_request;
    assert_eq!(fragment.schema, "atlas.capability_request/1");
    let l0 = fragment.surfaces.iter().find(|s| s.surface == "declaration").unwrap();
    assert_eq!(l0.status, "ready", "available ⇒ ready");
    let l2 = fragment.surfaces.iter().find(|s| s.surface == "activations").unwrap();
    assert_eq!(l2.status, "unavailable");
    assert_eq!(fragment.targets.len(), 4);
}

#[test]
fn level_names_are_open_not_a_closed_enum() {
    let mut request = request();
    // 任意声明值都接受。
    request.levels.push(level("custom_level", "custom_surface", "ok", &["atlas.custom/1"]));
    request.targets.push(AccessLevelTarget {
        quantity: "custom".into(),
        required_level: "custom_level".into(),
        required_schemas: vec!["atlas.custom/1".into()],
        requires_model_access: Some(true),
        identifiability: None,
    });
    let report = evaluate_access_levels(&request);
    let target = report
        .targets
        .iter()
        .find(|t| t.quantity == "custom")
        .unwrap();
    assert_eq!(target.status, "answerable", "开放层级名必须被接受");
}

#[test]
fn request_round_trips_through_serde() {
    let request = request();
    let value = serde_json::to_value(&request).expect("serialize");
    assert_eq!(value["schema"], "atlas.access_level_contract/1");
    let back: AccessLevelRequest = serde_json::from_value(value).expect("deserialize");
    assert_eq!(back, request);
}

#[test]
fn error_enum_carries_reason() {
    assert!(matches!(
        AccessLevelError::missing("no levels"),
        AccessLevelError::Missing(_)
    ));
    assert!(matches!(
        AccessLevelError::undetermined("no status"),
        AccessLevelError::Undetermined(_)
    ));
    assert!(matches!(
        AccessLevelError::needs_backend("no adapter"),
        AccessLevelError::NeedsBackend(_)
    ));
}

#[test]
fn report_serde_contains_open_levels() {
    let report = evaluate_access_levels(&request());
    let value = serde_json::to_value(&report).expect("serialize");
    assert_eq!(value["schema"], "atlas.access_level_report/1");
    // 层级名以字符串原样出现，不是枚举。
    let levels = value["levels"].as_array().expect("levels array");
    assert!(levels.iter().any(|l| l["level"] == json!("L0")));
    assert!(levels.iter().any(|l| l["level"] == json!("L4")));
}
