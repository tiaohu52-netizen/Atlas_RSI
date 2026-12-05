//! 权重与可选组件面：名称匹配器路由、形状候选发现、禁用组件是 missing 不是 unknown。

use super::*;

#[test]
fn weights_structure_routes_the_datafied_name_matcher() {
    // llama 家族合成索引（索引级事实，无载荷）：期望层类型分布与 FIXTURE_SPECS 一致。
    let mut tensors = serde_json::Map::new();
    tensors.insert("token_embd.weight".into(), json!([512, 128]));
    tensors.insert("output_norm.weight".into(), json!([512]));
    tensors.insert("output.weight".into(), json!([512, 128]));
    for i in 0..12 {
        let pre = format!("blk.{i}.");
        for (name, dims) in [
            ("attn_norm.weight", json!([512])),
            ("post_attention_norm.weight", json!([512])),
            ("attn_q.weight", json!([512, 512])),
            ("attn_k.weight", json!([512, 128])),
            ("attn_v.weight", json!([512, 128])),
            ("attn_output.weight", json!([512, 512])),
            ("ffn_gate.weight", json!([512, 128])),
            ("ffn_up.weight", json!([512, 128])),
            ("ffn_down.weight", json!([128, 512])),
        ] {
            tensors.insert(format!("{pre}{name}"), dims);
        }
    }
    let inputs = BTreeMap::from([(
        "index".into(),
        direct(
            atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
            json!({
                "schema": "atlas.weight_index/1",
                "origin": "fixture:dense_llama",
                "kind": "gguf",
                "metadata": {
                    "general.architecture": "llama",
                    "llama.block_count": 12,
                    "llama.embedding_length": 512,
                    "llama.attention.head_count": 4,
                    "llama.attention.head_count_kv": 1,
                    "llama.context_length": 256,
                    "tokenizer.ggml.tokens.length": 128
                },
                "tensors": tensors
            }),
        ),
    )]);
    let result = Catalog::discover().invoke("weights.structure", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{:#?}", result);
    let value = result.output.unwrap().value;
    assert_eq!(value["architecture"], "llama");
    assert_eq!(value["n_layers"], 12);
    assert_eq!(value["n_unmapped"], 0);
    assert_eq!(
        value["layer_kinds"],
        json!({"attention-like+mlp-like+norm-like": 12})
    );
    assert_eq!(value["width"], 512);
    assert_eq!(value["vocab_size"], 128);
}

#[test]
fn weights_discover_returns_shape_candidates_without_family_registration() {
    let mut tensors = serde_json::Map::new();
    for layer in 0..3 {
        for expert in 0..4 {
            let prefix = format!("opaque.{layer}.{expert}");
            tensors.insert(format!("{prefix}.a"), json!([8, 16]));
            tensors.insert(format!("{prefix}.b"), json!([16, 8]));
        }
    }
    let inputs = BTreeMap::from([(
        "index".into(),
        direct(
            atlas_weights::schema::SCHEMA_WEIGHT_INDEX,
            json!({
                "schema": "atlas.weight_index/1",
                "origin": "fixture:anonymous-shapes",
                "kind": "safetensors",
                "metadata": {},
                "tensors": tensors
            }),
        ),
    )]);
    let result = Catalog::discover().invoke("weights.discover", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(
        output.schema,
        atlas_weights::schema::SCHEMA_WEIGHT_DISCOVERY
    );
    assert_eq!(output.value["tensor_count"], 24);
    assert!(output.value["numeric_slot_bundles"]
        .as_array()
        .unwrap()
        .iter()
        .any(|bundle| {
            bundle["coordinate_rank"] == 2
                && bundle["instances"] == 12
                && bundle["shape_consistent"] == true
        }));
}

#[test]
fn disabled_optional_components_are_missing_not_unknown() {
    let mut catalog = Catalog::new();
    struct Unavailable;
    impl ComponentAdapter for Unavailable {
        fn component(&self) -> Component {
            Component {
                id: "unavailable".into(),
                version: "1".into(),
                operations: vec![operation(
                    "unavailable",
                    "compute",
                    &[],
                    ("result", "atlas.value.json/1", "declared output"),
                    false,
                    Some("enable its backend"),
                )],
                non_authorities: vec!["model execution".into()],
            }
        }
        fn invoke(&self, _: &Operation, _: &BTreeMap<String, TypedValue>) -> OperationResult {
            panic!("an unavailable operation must not be invoked")
        }
    }
    catalog.register(Unavailable);
    let result = catalog.invoke("unavailable.compute", &BTreeMap::new());
    assert_eq!(result.status, ResultStatus::NeedsComponent);
    assert_eq!(result.issues[0].code, "unavailable");
}

