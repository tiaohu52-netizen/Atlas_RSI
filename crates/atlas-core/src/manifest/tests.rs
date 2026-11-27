use super::*;
use serde_json::json;

fn manifest() -> ModelManifest {
    serde_json::from_value(json!({
        "schema": SCHEMA_MODEL_MANIFEST,
        "name": "SmolLM2-135M",
        "class": "LlamaForCausalLM",
        "n_params": 125_000_000,
        "n_trainable": 125_000_000,
        "n_modules": 300,
        "n_layers": 5,
        "roles": {"attn": ["layers.0.self_attn.q_proj.weight"], "mlp": ["layers.0.mlp.gate_proj.weight"]},
        "role_params": {"attn": 50_000_000, "mlp": 60_000_000},
        "capabilities": {"is_moe": false, "vocab_size": 49152},
        "structure": {"layers": [{"index": 0, "params": 1_000,
                                   "blocks": {"attn": {"role": "attn", "params": 600, "n_tensors": 4}}}]},
        "weight_hash": "80521b40281d6ce7"
    }))
    .expect("一份合法清单")
}

#[test]
fn a_complete_manifest_has_no_violations() {
    assert_eq!(manifest().violations("manifest"), Vec::<String>::new());
}

#[test]
fn roles_and_role_params_must_agree() {
    let mut broken = manifest();
    broken.role_params.remove("mlp");
    let messages = broken.violations("manifest");
    assert!(messages.iter().any(|item| item.contains("role_params 没有对应条目")),
            "{messages:?}");
}

#[test]
fn unmapped_count_must_match_the_list_and_layers_must_not_repeat() {
    let mut broken = manifest();
    broken.structure.unmapped = vec!["a".to_string(), "b".to_string()];
    broken.structure.n_unmapped = 7;
    assert!(broken.violations("m").iter().any(|item| item.contains("unmapped 列了 2 条")));
    let mut duplicated = manifest();
    duplicated.structure.layers.push(duplicated.structure.layers[0].clone());
    assert!(duplicated.violations("m").iter().any(|item| item.contains("重复层号 0")));
}

#[test]
fn the_contract_names_its_required_fields() {
    let schema = serde_json::to_value(schemars::schema_for!(ModelManifest)).unwrap();
    let required = schema["required"].as_array().unwrap();
    for name in ["name", "class", "n_params", "n_modules", "n_layers", "roles", "role_params"] {
        assert!(required.iter().any(|item| item.as_str() == Some(name)),
                "{name} 应当是必填：{required:?}");
    }
    // `class` 在 wire 上保持旧名，Rust 侧才不需要改名重排历史产物。
    assert!(schema["properties"]["class"].is_object());
    assert!(schema["properties"].get("model_class").is_none());
}

#[test]
fn optional_family_details_never_block_a_sparse_manifest() {
    let thin: ModelManifest = serde_json::from_value(json!({
        "name": "synthetic", "class": "Tiny", "n_params": 0,
        "n_modules": 0, "n_layers": 0, "roles": {}, "role_params": {}
    }))
    .expect("缺省字段按空处理");
    assert_eq!(thin.schema, SCHEMA_MODEL_MANIFEST);
    assert_eq!(thin.violations("thin"), Vec::<String>::new());
}
