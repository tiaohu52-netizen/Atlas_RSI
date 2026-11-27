use super::*;
use serde_json::json;

#[test]
fn minimal_space_round_trips() {
    let space = ModelSpace {
        schema: SCHEMA_MODEL_SPACE.to_string(),
        model: ModelIdentity {
            id: "any-model".to_string(),
            family: "unknown-family".to_string(),
            architecture: "unknown-architecture".to_string(),
            n_parameters: None,
            dtype: Some(DType::from_name("f8_e4m3")),
            declared_by: "test".to_string(),
            meta: Map::new(),
        },
        nodes: vec![SpaceNode {
            id: "m.layers.0.block".to_string(),
            kind: OpenName::new("any-block"),
            role: None,
            layer: Some(0),
            module: None,
            shape: vec![4, 8],
            dtype: Some(DType::Bf16),
            meta: Map::new(),
        }],
        edges: vec![],
        parameters: vec![],
        vectors: vec![],
        variables: vec![],
        conditions: vec![],
        ideals: vec![],
        trajectories: vec![],
        projections: vec![],
        backends: vec![],
        capabilities: vec![],
        units: vec![],
        meta: Map::new(),
    };
    let text = serde_json::to_string(&space).unwrap();
    let back: ModelSpace = serde_json::from_str(&text).unwrap();
    assert_eq!(back, space);
    assert_eq!(back.model.dtype.unwrap().as_str(), "f8_e4m3");
    assert_eq!(back.nodes[0].kind.as_str(), "any-block");
}

#[test]
fn unknown_fields_do_not_break_reading() {
    let value = json!({
        "schema": SCHEMA_MODEL_SPACE,
        "model": {"id": "m", "future_field": {"x": 1}},
        "nodes": [{"id": "n0", "kind": "custom", "layer": -1}],
        "future_section": [1, 2, 3]
    });
    let space = ModelSpace::from_json_value(&value).unwrap();
    assert_eq!(space.nodes[0].layer, Some(-1));
}

/// 一条只带切片声明的输入（`meta.slice`）——`parameter.*` / `vector.*` 的操作数形状。
fn input_with_slice(declaration: Value) -> atlas_compute::ComputationInput {
    serde_json::from_value(json!({
        "id": "p.a",
        "role": "artifact",
        "unit": "param_norm",
        "meta": { "slice": declaration },
    }))
    .unwrap()
}

/// 切片声明里的 `frame` / `transforms` 必须是 `atlas-compute` 读者能读回的同一组字段名。
///
/// 依赖方向是 `atlas-space → atlas-compute`，字段名的权威只能由这边反向锁住：
/// 序列化出来的切片塞进计算包的一条输入，再交给读者 `declare`。任何一侧改名都会在这里
/// 失败，而不是等到求值时把「已声明」静默降级成「未声明」。
#[test]
fn slice_declaration_fields_reach_the_reader() {
    let slice = ParameterSlice {
        id: "model.layers.0.attn.q_proj.weight".to_string(),
        node: Some("n0".to_string()),
        shape: vec![2, 3],
        dtype: Some(DType::F64),
        n: Some(6),
        trainable: None,
        frame: Some("ckpt_probe/raw".to_string()),
        transforms: Some(vec!["dequant".to_string(), "rotate_half".to_string()]),
        value: None,
        digest: None,
        store: None,
        meta: Map::new(),
    };
    let mut declaration = serde_json::to_value(&slice).unwrap();
    declaration
        .as_object_mut()
        .unwrap()
        .insert("value".to_string(), json!([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]));
    let input = input_with_slice(declaration);
    let declared =
        atlas_compute::slice_address::declare(&input, atlas_compute::slice_address::SliceFamily::Parameter)
            .expect("ParameterSlice 声明应能被切片读者读回");
    assert_eq!(declared.frame.as_deref(), Some("ckpt_probe/raw"));
    assert_eq!(
        declared.transforms,
        Some(vec!["dequant".to_string(), "rotate_half".to_string()]),
        "有序变换链必须按声明顺序读回"
    );

    let vector = VectorSlice {
        id: "act.layers.14.token:5".to_string(),
        node: Some("n0".to_string()),
        basis: "hidden".to_string(),
        shape: vec![2],
        dtype: Some(DType::F32),
        axes: BTreeMap::new(),
        frame: Some("sha256:abc/run_001/l14/t5".to_string()),
        transforms: Some(vec!["layer_norm".to_string()]),
        value: None,
        digest: None,
        store: None,
        meta: Map::new(),
    };
    let mut declaration = serde_json::to_value(&vector).unwrap();
    declaration
        .as_object_mut()
        .unwrap()
        .insert("value".to_string(), json!([3.0, 4.0]));
    let input = input_with_slice(declaration);
    let declared =
        atlas_compute::slice_address::declare(&input, atlas_compute::slice_address::SliceFamily::Vector)
            .expect("VectorSlice 声明应能被切片读者读回");
    assert_eq!(declared.frame.as_deref(), Some("sha256:abc/run_001/l14/t5"));
    assert_eq!(declared.transforms, Some(vec!["layer_norm".to_string()]));
}

/// 两个字段的三态：缺键 = 没声明；`frame: ""` 按 §2.3 也是没声明；`transforms: []` 是
/// 「声明了没有变换」，与缺键不同。同时确认字段是纯增的：都没声明时不写出键名。
#[test]
fn slice_identity_facets_keep_three_states() {
    let bare = ParameterSlice {
        id: "w".to_string(),
        node: None,
        shape: vec![1],
        dtype: Some(DType::F64),
        n: Some(1),
        trainable: None,
        frame: None,
        transforms: None,
        value: None,
        digest: Some("sha256:0".to_string()),
        store: Some("safetensors://blob".to_string()),
        meta: Map::new(),
    };
    let written = serde_json::to_value(&bare).unwrap();
    let object = written.as_object().unwrap();
    assert!(!object.contains_key("frame"), "未声明 frame 不该写出键名");
    assert!(
        !object.contains_key("transforms"),
        "未声明 transforms 不该写出键名"
    );
    let declared = atlas_compute::slice_address::declare(
        &input_with_slice(written),
        atlas_compute::slice_address::SliceFamily::Parameter,
    )
    .unwrap();
    assert_eq!(declared.frame, None, "缺键 = 没声明");
    assert_eq!(declared.transforms, None, "缺键 = 没声明");

    let empty_frame = ParameterSlice {
        frame: Some(String::new()),
        ..bare.clone()
    };
    let declared = atlas_compute::slice_address::declare(
        &input_with_slice(serde_json::to_value(&empty_frame).unwrap()),
        atlas_compute::slice_address::SliceFamily::Parameter,
    )
    .unwrap();
    assert_eq!(
        declared.frame, None,
        "空字符串 frame 按 §2.3 视为未声明：Atlas 不猜两个空 frame 是否同系"
    );

    let no_transforms = ParameterSlice {
        transforms: Some(Vec::new()),
        ..bare.clone()
    };
    let written = serde_json::to_value(&no_transforms).unwrap();
    assert_eq!(written["transforms"], json!([]), "`[]` 必须写出来");
    let declared = atlas_compute::slice_address::declare(
        &input_with_slice(written),
        atlas_compute::slice_address::SliceFamily::Parameter,
    )
    .unwrap();
    assert_eq!(
        declared.transforms,
        Some(Vec::new()),
        "`[]` 是「声明了没有变换」，与缺键不同"
    );
}
