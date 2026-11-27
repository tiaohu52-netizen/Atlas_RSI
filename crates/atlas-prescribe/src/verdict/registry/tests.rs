use super::*;
use serde_json::json;

fn file(operators: serde_json::Value) -> OperatorRegistryFile {
    serde_json::from_value(json!({
        "schema": SCHEMA_OPERATOR_REGISTRY,
        "operators": operators
    }))
    .expect("注册表文件必须可反序列化")
}

fn entry(id: &str, kind: &str) -> serde_json::Value {
    json!({
        "id": id,
        "kind": kind,
        "target_roles": ["attention-like"],
        "measured_rank": 8,
        "evidence": ["atlas.fitness_test/1:test"]
    })
}

#[test]
fn builtin_registry_is_stable_and_resolvable() {
    let registry = OperatorRegistry::builtin();
    assert_eq!(registry.ids().len(), 6);
    let mut seen = BTreeSet::new();
    for id in registry.ids() {
        assert!(seen.insert(id), "重复内建 id {id}");
        let spec = registry.get(id).expect("内建 id 必须可解析");
        assert_eq!(spec.origin, OperatorOrigin::Builtin);
    }
    let vector = registry.get("vector.inject").expect("vector.inject");
    assert_eq!(vector.kind, OperatorKind::Tangent);
    assert_eq!(vector.measured_rank, Some(1));
    assert_eq!(
        vector.target_roles,
        vec!["attention-like".to_string(), "mlp-like".to_string()]
    );
    let ternary = registry.get("ternary.edit").expect("ternary.edit");
    assert_eq!(ternary.kind, OperatorKind::Support);
    assert_eq!(ternary.measured_rank, None);
    assert_eq!(
        ternary.target_roles,
        vec!["attention-like".to_string(), "mlp-like".to_string()]
    );
}

#[test]
fn builtin_aliases_resolve_arms() {
    let registry = OperatorRegistry::builtin();
    let single = registry.resolve_arm("lora").expect("别名应解析");
    assert_eq!(single.operator, "lora.attn_mlp");
    assert!(single.components.is_empty());
    let underscore = registry.resolve_arm("lora_embed").expect("历史臂名应解析");
    assert_eq!(underscore.operator, "lora.attn_mlp+embed.adapter");
    assert_eq!(
        underscore.components,
        vec!["lora".to_string(), "embed".to_string()]
    );
    let plus = registry.resolve_arm("lora+ssm").expect("加号组合应解析");
    assert_eq!(plus.operator, "lora.attn_mlp+ssm.adapter");
    assert_eq!(plus.components, vec!["lora".to_string(), "ssm".to_string()]);
    let err = registry
        .resolve_arm("lora_null")
        .expect_err("控制臂不是算子");
    assert!(err.contains("未知臂"), "{err}");
}

#[test]
fn external_alias_resolves_and_participates_in_composites() {
    let mut item = entry("delta.adapter", "tangent");
    item["aliases"] = json!(["delta"]);
    let registry = OperatorRegistry::with_external(&file(json!([item]))).expect("合法条目");
    let single = registry.resolve_arm("delta").expect("外部别名应解析");
    assert_eq!(single.operator, "delta.adapter");
    let composite = registry
        .resolve_arm("lora_delta")
        .expect("外部别名可参与组合");
    assert_eq!(composite.operator, "lora.attn_mlp+delta.adapter");
    assert_eq!(
        composite.components,
        vec!["lora".to_string(), "delta".to_string()]
    );
}

#[test]
fn alias_collision_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["aliases"] = json!(["lora"]);
    let err = OperatorRegistry::with_external(&file(json!([item])))
        .expect_err("别名撞内建别名必须失败");
    assert!(err.contains("重复"), "{err}");
}

#[test]
fn alias_with_separator_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["aliases"] = json!(["custom+attn"]);
    let err =
        OperatorRegistry::with_external(&file(json!([item]))).expect_err("别名分隔符必须失败");
    assert!(err.contains("不能含空白、逗号或加号"), "{err}");
}

#[test]
fn external_entry_is_merged_and_marked() {
    let registry =
        OperatorRegistry::with_external(&file(json!([entry("embed.lora", "tangent")])))
            .expect("合法外部条目应通过");
    let spec = registry.get("embed.lora").expect("外部条目必须可解析");
    assert_eq!(spec.origin, OperatorOrigin::External);
    assert_eq!(spec.kind, OperatorKind::Tangent);
    assert_eq!(spec.measured_rank, Some(8));
    assert_eq!(spec.evidence, vec!["atlas.fitness_test/1:test".to_string()]);
    assert_eq!(registry.all().len(), 7);
}

#[test]
fn builtin_override_is_rejected() {
    let err =
        OperatorRegistry::with_external(&file(json!([entry("lora.attn_mlp", "tangent")])))
            .expect_err("覆盖内建 id 必须失败");
    assert!(err.contains("覆盖了内建 id"), "{err}");
}

#[test]
fn duplicate_external_id_is_rejected() {
    let err = OperatorRegistry::with_external(&file(json!([
        entry("custom.attn", "tangent"),
        entry("custom.attn", "tangent")
    ])))
    .expect_err("重复外部 id 必须失败");
    assert!(err.contains("重复"), "{err}");
}

#[test]
fn empty_registry_is_rejected() {
    let err = OperatorRegistry::with_external(&file(json!([]))).expect_err("空注册表必须失败");
    assert!(err.contains("不能为空"), "{err}");
}

#[test]
fn wrong_schema_is_rejected() {
    let mut registry_file = file(json!([entry("custom.attn", "tangent")]));
    registry_file.schema = "atlas.operator_registry/0".to_string();
    let err = OperatorRegistry::with_external(&registry_file).expect_err("错 schema 必须失败");
    assert!(err.contains(SCHEMA_OPERATOR_REGISTRY), "{err}");
}

#[test]
fn missing_evidence_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["evidence"] = json!([]);
    let err =
        OperatorRegistry::with_external(&file(json!([item]))).expect_err("空证据必须失败");
    assert!(err.contains("没有证据"), "{err}");
}

#[test]
fn blank_evidence_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["evidence"] = json!(["  "]);
    let err =
        OperatorRegistry::with_external(&file(json!([item]))).expect_err("空白证据必须失败");
    assert!(err.contains("空证据条目"), "{err}");
}

#[test]
fn open_role_is_accepted() {
    let mut item = entry("custom.attn", "tangent");
    item["target_roles"] = json!(["moe-expert"]);
    OperatorRegistry::with_external(&file(json!([item])))
        .expect("未知角色属于开放词表，不应被拒绝或强行归类");
}

#[test]
fn head_role_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["target_roles"] = json!(["lm_head"]);
    let err = OperatorRegistry::with_external(&file(json!([item]))).expect_err("head 必须失败");
    assert!(err.contains("不可训练桶"), "{err}");
}

#[test]
fn zero_rank_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["measured_rank"] = json!(0);
    let err = OperatorRegistry::with_external(&file(json!([item]))).expect_err("零秩必须失败");
    assert!(err.contains("正整数"), "{err}");
}

#[test]
fn tangent_without_roles_is_rejected() {
    let mut item = entry("custom.attn", "tangent");
    item["target_roles"] = json!([]);
    let err =
        OperatorRegistry::with_external(&file(json!([item]))).expect_err("切空间必须声明角色");
    assert!(err.contains("至少一个 target_role"), "{err}");
}

#[test]
fn support_without_roles_is_allowed() {
    let mut item = entry("custom.table", "support");
    item["target_roles"] = json!([]);
    item["measured_rank"] = json!(null);
    let registry =
        OperatorRegistry::with_external(&file(json!([item]))).expect("支撑算子可以不声明角色");
    assert_eq!(
        registry.get("custom.table").map(|spec| spec.kind),
        Some(OperatorKind::Support)
    );
}

#[test]
fn id_with_separator_is_rejected() {
    for id in ["custom,attn", "custom+attn", "custom attn"] {
        let err = OperatorRegistry::with_external(&file(json!([entry(id, "tangent")])))
            .expect_err("含分隔符的 id 必须失败");
        assert!(err.contains("不能含空白、逗号或加号"), "{err}");
    }
}
