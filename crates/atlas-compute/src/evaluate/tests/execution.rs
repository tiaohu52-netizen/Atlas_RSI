//! 执行面类测试：绑定面对象、语料事实流式读取、表达式复用与张量通道。

use super::*;

#[test]
fn input_object_puts_objects_inside_the_binding_surface() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b"]}),
    );
    let mut input = inline_input("bound_model", Value::Null, Unit::Count);
    input.value = None;
    input.unit = None;
    input.object = Some("m".to_string());
    let mut params = Map::new();
    params.insert("facet".to_string(), json!("modules"));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "bound".to_string(),
        inputs: vec![input],
        objects: vec![model],
        nodes: vec![node(
            "n0",
            "atlas.object.facet",
            vec![arg_input("model", "bound_model")],
            params,
            Unit::from_name("module"),
            "modules",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "modules",
            "model.modules",
            Unit::from_name("module"),
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    assert!(
        computation.violations().is_empty(),
        "{:?}",
        computation.violations()
    );
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(["a", "b"])));
}

#[test]
fn corpus_text_facts_are_streamed_not_guessed() {
    let uri = temp_corpus("chars", "你好\nab\n你好\n".as_bytes());
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "text".to_string(),
        inputs: vec![corpus_input("c0", &uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "chars",
                "corpus.utf8_chars",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "chars",
            ),
            node(
                "distinct",
                "corpus.distinct_lines",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "lines",
            ),
        ],
        outputs: vec![
            output("o0", "chars", "chars", "corpus.utf8_chars", Unit::Count),
            output(
                "o1",
                "distinct",
                "lines",
                "corpus.distinct_lines",
                Unit::Count,
            ),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(9)));
    assert_eq!(result.outputs[1].value, Some(json!(2)));
}

#[test]
fn identical_expressions_are_evaluated_once() {
    let model = object(
        "m",
        crate::identity::ObjectKind::Model,
        crate::identity::Visibility::White,
        json!({"modules": ["a", "b"], "n_params": {"value": 2, "unit": "count"}}),
    );
    let mut computation = structural_computation(vec![model]);
    let mut duplicate = computation.nodes[0].clone();
    duplicate.id = "n0b".to_string();
    computation.nodes.push(duplicate);
    computation.outputs.push(output(
        "o2",
        "n0b",
        "modules",
        "model.modules.again",
        Unit::from_name("module"),
    ));
    let evaluation = evaluate_with_values(&computation).unwrap();
    assert_eq!(evaluation.result.status, ComputeStatus::Ok);
    assert_eq!(evaluation.result.provenance.meta["cache_hits"], 1);
    assert_eq!(evaluation.result.outputs[2].value, Some(json!(["a", "b"])));
}

/// R11 张量通道：capture 落进 atlas-store 的载荷，经 `tensor` 引用（store+digest）
/// 能被内建求值器真读并求值——`formula_eval_on_captured_tensor` 闭合。
/// 已知构造：2×2 单位阵的 f32 字节 → effective_rank 恒等式 = 2（等奇异值 ⇒ 秩）。
#[test]
fn tensor_ref_store_payload_is_read_and_evaluated() {
    use atlas_store::Store;

    let root = std::path::Path::new("target")
        .join("atlas-test-tensor-channel-store")
        .display()
        .to_string();
    let store = Store::open(&root).expect("测试 store 必须能建");
    let values: [f32; 4] = [1.0, 0.0, 0.0, 1.0];
    let bytes: Vec<u8> = values.iter().flat_map(|value| value.to_le_bytes()).collect();
    let digest = store.put_bytes(&bytes).expect("放测试载荷");

    let input = ComputationInput {
        id: "m".to_string(),
        role: "artifact".to_string(),
        object: None,
        uri: None,
        format: None,
        fingerprint: None,
        unit: Some(Unit::Scalar),
        value: None,
        tensor: Some(atlas_core::tensor::TensorRef {
            source: root.clone(),
            key: "o0".to_string(),
            // store 寻址用裸 64 位 hex（atlas-store 的对象路径与校验都以裸 hex 为准）。
            digest: digest.0.clone(),
            dtype: "f32".to_string(),
            shape: vec![2, 2],
            frame: "output".to_string(),
            unit: None,
            // 声明 source 是 atlas-store 根（不是容器内部）；按 digest 直接寻址。
            meta: {
                let mut meta = Map::new();
                meta.insert("store_layout".to_string(), json!(true));
                meta
            },
        }),
        uncertainty: None,
        meta: Map::new(),
    };
    let mut params = Map::new();
    params.insert("floor".to_string(), json!(1e-12));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "captured-tensor-spectral".to_string(),
        inputs: vec![input],
        objects: Vec::new(),
        nodes: vec![node(
            "eff",
            "atlas.effective_rank",
            vec![arg_input("x", "m")],
            params,
            Unit::Count,
            "value",
        )],
        outputs: vec![output("o0", "eff", "value", "captured_effective_rank", Unit::Count)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(),
        local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).expect("捕获张量必须能被真读并求值");
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    let value = result.outputs[0].value.as_ref().and_then(|value| value.as_f64());
    let Some(rank) = value else {
        panic!("effective_rank 应返回数值，得到 {:?}", result.outputs[0]);
    };
    assert!(
        (rank - 2.0).abs() < 1e-12,
        "2×2 等奇异值 ⇒ 有效秩 2，得到 {rank}"
    );
    std::fs::remove_dir_all(&root).ok();
}

