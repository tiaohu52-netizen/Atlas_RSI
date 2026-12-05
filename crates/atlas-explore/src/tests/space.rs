//! 假设空间与原语：因子唯一性、笛卡尔上限、取值翻译与请求序列化。

use serde_json::{json, Value as JsonValue};

use crate::{
    Budget, ExploreError, Factor, FactorRole, FactorValue, HypothesisSpace, InterventionRequest,
    Primitive, PrimitiveSet, Scheduler, SchedulerConfig,
};

use super::fixtures::{base_request, sample_space, text};

// -----------------------------------------------------------------------
// 假设空间与原语
// -----------------------------------------------------------------------

#[test]
fn space_rejects_duplicate_factor_names() {
    let result = HypothesisSpace::new(vec![
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none")],
            role: FactorRole::Adapter,
        },
    ]);
    assert!(matches!(result, Err(ExploreError::InvalidSpace { .. })));
}

#[test]
fn full_cartesian_refuses_large_space() {
    let space = sample_space();
    assert_eq!(space.full_cartesian(16).expect("小空间应可展开").len(), 4);
    assert!(matches!(
        space.full_cartesian(2),
        Err(ExploreError::SpaceTooLarge { .. })
    ));
}

#[test]
fn factor_values_translate_to_primitives() {
    let space = sample_space();
    let scheduler = Scheduler::new(
        space.clone(),
        1,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let mut point = space.baseline();
    point.set("adapter", text("lora.s2000"));
    point.set("base_bits", FactorValue::Int(4));
    let primitives = scheduler
        .primitives_for(&point)
        .expect("取值应能翻译成原语");
    assert_eq!(primitives.len(), 2);
    assert!(primitives.contains(&Primitive::mount("lora.s2000")));
    assert!(primitives.contains(&Primitive::Quantize {
        bits: 4,
        scheme: None
    }));
}

#[test]
fn baseline_point_produces_only_the_quantize_primitive() {
    let space = sample_space();
    let scheduler = Scheduler::new(
        space.clone(),
        1,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let primitives = scheduler
        .primitives_for(&space.baseline())
        .expect("基线应能翻译");
    // 基线是 adapter=none（不挂）、base_bits=8（8 位底座本身是一项干预）。
    assert_eq!(primitives.len(), 1);
    assert_eq!(
        primitives[0],
        Primitive::Quantize {
            bits: 8,
            scheme: None
        }
    );
}

#[test]
fn request_carries_primitives_and_follows_protocol_shape() {
    let request = InterventionRequest {
        model: "bonsai2:2000".to_string(),
        probe: None,
        adapter: Some("lora.s2000".to_string()),
        rows: Some(vec!["row-1".to_string()]),
        cut: Some(256),
        rowset: Some("pool_compliant".to_string()),
        primitives: vec![Primitive::mount("lora.s2000")],
    };
    let line = request.to_protocol_line().expect("应能序列化");
    let value: JsonValue = serde_json::from_str(&line).expect("应是合法 JSON");
    assert_eq!(value["op"], json!("intervene"));
    assert_eq!(value["model"], json!("bonsai2:2000"));
    assert_eq!(value["adapter"], json!("lora.s2000"));
    assert_eq!(value["rowset"], json!("pool_compliant"));
    assert_eq!(value["cut"], json!(256));
    assert_eq!(value["primitives"][0]["primitive"], json!("mount"));
}

#[test]
fn conflicting_mount_adapters_are_refused() {
    let request = InterventionRequest {
        model: "bonsai2:2000".to_string(),
        probe: None,
        adapter: Some("lora.s2000".to_string()),
        rows: None,
        cut: None,
        rowset: None,
        primitives: Vec::new(),
    };
    let set = PrimitiveSet(vec![Primitive::mount("lora.s3100")]);
    assert!(matches!(
        set.fold_into(&request),
        Err(ExploreError::ConflictingPrimitives { .. })
    ));
}

