//! 切片寻址算子族（`parameter.*` / `vector.*`）的行为锁。
//!
//! 覆盖 DESIGN_INTERNAL_SPACE_20261025 §2.2 / §2.4 / §3.2 / §3.3 的阶段一子集：
//!
//! - **载荷去向**：内联值算得出数；只有 `digest` / `store` 或 dtype 不认识时是**延迟状态**，
//!   理由点名缺的是哪条边；既没值也没地址时是 `missing`。三者都不许编数字。
//! - **可比性闸**：`frame`、**有序** `transforms`、`shape` 任一侧不一致就 `incomparable`，
//!   缺声明是 `undetermined`（既不通过也不谎报不同），整包在闸门处被拒绝求值。
//! - **单位**：返回单位按 `atlas-formula` 的**类型实例化**读出并核对，测试里不维护名单；
//!   端口声明与实例化不一致时由求值器拒绝。

use atlas_backend::BackendStatus;
use atlas_compute::identity::Level;
use atlas_compute::op_meta::{same_quantity, slice_operator};
use atlas_compute::slice_address::{declare, Payload, SliceFamily};
use atlas_compute::{evaluate, Computation, ComputeStatus, RULE_PARAMETER_FRAME, RULE_VECTOR_FRAME};
use atlas_core::Unit;
use serde_json::{json, Map, Value};

// ---------------------------------------------------------------------------
// 计算包骨架（与 scripts/build_*_computation.py 产出的 atlas.computation/2 同形）
// ---------------------------------------------------------------------------

/// 一条把切片声明嵌在 `meta.slice` 里的输入（载荷住在声明里）。
fn input_with_slice(id: &str, unit: &str, slice: Value) -> Value {
    json!({ "id": id, "role": "artifact", "unit": unit, "meta": { "slice": slice } })
}

/// 一个切片寻址节点：按顺序引用输入，输出端口带声明单位。
fn slice_node(id: &str, op: &str, args: &[(&str, &str)], unit: &str) -> Value {
    let bindings: Vec<Value> = args
        .iter()
        .map(|(port, input)| json!({ "port": port, "input": input }))
        .collect();
    json!({
        "id": id,
        "op": op,
        "level": "l1",
        "args": bindings,
        "outputs": [{ "name": "v", "identity": { "unit": unit, "estimator": "atlas.formula" } }],
    })
}

/// 把节点端口登记成一条测量输出。
fn register(id: &str, node: &str, quantity: &str, unit: &str) -> Value {
    json!({
        "id": id, "node": node, "port": "v", "quantity": quantity,
        "unit": unit, "estimator": "atlas.formula",
    })
}

fn computation(id: &str, inputs: Vec<Value>, nodes: Vec<Value>, outputs: Vec<Value>) -> Computation {
    let value = json!({
        "schema": "atlas.computation/2",
        "id": id,
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs,
    });
    serde_json::from_value(value).expect("计算包应能按 atlas.computation/2 解析")
            }

/// 一条内联参数 / 向量切片声明；`frame` / `transforms` 传 `None` 表示**不写这个键**。
fn declared_slice(
    id: &str,
    values: Value,
    frame: Option<&str>,
    transforms: Option<Vec<&str>>,
) -> Value {
    let mut fields = Map::new();
    fields.insert("id".to_string(), json!(id));
    let flat = flatten_len(&values);
    fields.insert("shape".to_string(), json!([flat]));
    fields.insert("dtype".to_string(), json!("f64"));
    fields.insert("n".to_string(), json!(flat));
    if let Some(frame) = frame {
        fields.insert("frame".to_string(), json!(frame));
    }
    if let Some(transforms) = transforms {
        fields.insert("transforms".to_string(), json!(transforms));
    }
    fields.insert("value".to_string(), values);
    Value::Object(fields)
}

/// 一维 / 二维载荷的元素数（声明 shape 用）。
fn flatten_len(values: &Value) -> usize {
    match values.as_array() {
        Some(items) if items.first().is_some_and(Value::is_array) => {
            items.iter().map(|row| flatten_len(row)).sum()
        }
        Some(items) => items.len(),
        None => 1,
    }
}

/// 某个可比性闸在某条规则下的违规文本。
fn rule_messages(computation: &Computation, rule: &str) -> Vec<String> {
    computation
        .graph_violations()
        .into_iter()
        .filter(|violation| violation.rule == rule)
        .map(|violation| violation.message)
        .collect()
}

// ---------------------------------------------------------------------------
// 内联载荷：算得出数，而且等于独立算出的值
// ---------------------------------------------------------------------------

#[test]
fn inline_parameter_norm_equals_the_independently_computed_frobenius_norm() {
    // 同一份 2×3 数组的 Frobenius 范数独立算出：sqrt(1+4+9+16+25+36) = sqrt(91)
    // = 9.539392014169456（与 Python `math.sqrt(91)` 逐位相同）。
    // 数学本身在公式 `slice_norm` 里，这里只核对端到端的结果与单位。
    let computation = computation(
        "probe.parameter_norm.inline",
        vec![input_with_slice(
            "p.a",
            "param_norm",
            json!({
                "id": "model.layers.0.attn.q_proj.weight",
                "shape": [2, 3],
                "dtype": "f64",
                "n": 6,
                "frame": "ckpt_probe/raw",
                "transforms": [],
                "value": [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]],
            }),
        )],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "param_norm")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "param_norm")],
    );
    assert!(
        computation.violations().is_empty(),
        "内联切片包不该有违规：{:?}",
        computation.violations()
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(9.539392014169456)));
    assert_eq!(
        result.outputs[0].unit,
        Some(Unit::from_name("param_norm")),
        "`parameter.norm` 的返回单位是公式在这一组实参下的实例化结果"
    );
}

#[test]
fn parameter_row_and_col_norms_match_independent_matrix_reductions() {
    let input = input_with_slice(
        "p.matrix",
        "param_norm",
        json!({
            "id": "model.layers.0.mlp.down_proj.weight",
            "shape": [2, 3],
            "dtype": "f64",
            "n": 6,
            "frame": "ckpt_probe/raw",
            "transforms": [],
            "value": [[3.0, 4.0, 0.0], [0.0, 5.0, 12.0]],
        }),
    );
    let computation = computation(
        "probe.parameter_axis_norms",
        vec![input],
        vec![
            slice_node("p.rows", "parameter.row_norm", &[("x", "p.matrix")], "param_norm"),
            slice_node("p.cols", "parameter.col_norm", &[("x", "p.matrix")], "param_norm"),
        ],
        vec![
            register("o.rows", "p.rows", "probe.parameter_row_norm", "param_norm"),
            register("o.cols", "p.cols", "probe.parameter_col_norm", "param_norm"),
        ],
    );
    assert!(computation.violations().is_empty(), "{:#?}", computation.violations());
    let result = evaluate(&computation).expect("axis norms should be executable");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!([5.0, 13.0])));
    assert_eq!(result.outputs[1].value, Some(json!([3.0, 41.0_f64.sqrt(), 12.0])));
    assert_eq!(result.outputs[0].unit, Some(Unit::from_name("param_norm")));
    assert_eq!(result.outputs[1].unit, Some(Unit::from_name("param_norm")));
}

#[test]
fn vector_cos_and_vector_distance_use_the_declared_pair() {
    // a=(3,4)、b=(4,3)：cos = 24/25 = 0.96；‖a−b‖₂ = sqrt(2) = 1.4142135623730951。
    let left = declared_slice("act.layers.14.token:5", json!([3.0, 4.0]), Some("sha256:aaa/run_001/l14/t5"), Some(vec![]));
    let right = declared_slice("act.layers.14.token:6", json!([4.0, 3.0]), Some("sha256:aaa/run_001/l14/t5"), Some(vec![]));
    let computation = computation(
        "probe.vector_geometry",
        vec![
            input_with_slice("v.a", "vector_norm", left),
            input_with_slice("v.b", "vector_norm", right),
        ],
        vec![
            slice_node("v.cos", "vector.cos", &[("x", "v.a"), ("y", "v.b")], "cosine"),
            slice_node("v.dist", "vector.distance", &[("x", "v.a"), ("y", "v.b")], "vector_norm"),
        ],
        vec![
            register("o.cos", "v.cos", "probe.vector_cos", "cosine"),
            register("o.dist", "v.dist", "probe.vector_distance", "vector_norm"),
        ],
    );
    assert!(
        computation.violations().is_empty(),
        "{:?}",
        computation.violations()
    );
    let result = evaluate(&computation).expect("求值不应整包失败");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(0.96)));
    assert_eq!(result.outputs[0].unit, Some(Unit::Cosine));
    assert_eq!(result.outputs[1].value, Some(json!(1.4142135623730951)));
    assert_eq!(
        result.outputs[1].unit,
        Some(Unit::from_name("vector_norm")),
        "L2 距离把操作数单位带出去（`slice_distance<u> -> u`），不折算成 ratio"
    );
}

// ---------------------------------------------------------------------------
// 可比性闸：incomparable / undetermined，都不静默换算
// ---------------------------------------------------------------------------

fn diff_over(left: Value, right: Value, op: &str, unit: &str) -> Computation {
    computation(
        "probe.comparability",
        vec![
            input_with_slice("p.a", "param_norm", left),
            input_with_slice("p.b", "param_norm", right),
        ],
        vec![slice_node("n", op, &[("x", "p.a"), ("y", "p.b")], unit)],
        vec![register("o", "n", "probe.quantity", unit)],
    )
            }

#[test]
fn different_declared_frames_are_incomparable_and_the_reason_names_the_facet() {
    let left = declared_slice("w.q", json!([1.0, 2.0, 3.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let right = declared_slice(
        "w.k",
        json!([1.0, 2.0, 3.0]),
        Some("ckpt_probe/dequant_fp32"),
        Some(vec![]),
    );
    // 相减与求夹角都要求同 frame：两个节点各报一条，规则 id 是参数族那条。
    let computation = computation(
        "probe.frame_mismatch",
        vec![
            input_with_slice("p.a", "param_norm", left),
            input_with_slice("p.b", "param_norm", right),
        ],
        vec![
            slice_node("p.diff", "parameter.diff", &[("x", "p.a"), ("y", "p.b")], "param_norm"),
            slice_node("p.cos", "parameter.cosine", &[("x", "p.a"), ("y", "p.b")], "cosine"),
        ],
        vec![
            register("o.diff", "p.diff", "probe.parameter_diff", "param_norm"),
            register("o.cos", "p.cos", "probe.parameter_cosine", "cosine"),
        ],
    );
    let messages = rule_messages(&computation, RULE_PARAMETER_FRAME);
    assert_eq!(messages.len(), 2, "{messages:#?}");
    for message in &messages {
        assert!(message.starts_with("incomparable"), "{message}");
        assert!(
            message.contains("frame `ckpt_probe/raw` 对 `ckpt_probe/dequant_fp32`"),
            "理由必须点名是哪一条维度、两侧各是什么：{message}"
        );
    }
    assert_eq!(computation.graph_violations().len(), 2);
    assert!(
        evaluate(&computation).is_err(),
        "不可比的包必须在闸门处被拒绝，而不是算出一个数"
    );
}

#[test]
fn transform_chains_with_different_order_are_incomparable() {
    let left = declared_slice(
        "w.q",
        json!([1.0, 2.0]),
        Some("ckpt_probe/raw"),
        Some(vec!["dequant", "rotate_half"]),
    );
    let right = declared_slice(
        "w.k",
        json!([1.0, 2.0]),
        Some("ckpt_probe/raw"),
        Some(vec!["rotate_half", "dequant"]),
    );
    let messages = rule_messages(
        &diff_over(left, right, "parameter.diff", "param_norm"),
        RULE_PARAMETER_FRAME,
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].starts_with("incomparable"), "{}", messages[0]);
    assert!(
        messages[0].contains("transforms `dequant→rotate_half` 对 `rotate_half→dequant`"),
        "变换顺序是切片身份的一部分：{}",
        messages[0]
    );
}

#[test]
fn different_shapes_are_incomparable_without_implicit_broadcast() {
    let mut left = declared_slice("w.q", json!([1.0, 2.0, 3.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let mut right = declared_slice("w.k", json!([1.0, 2.0]), Some("ckpt_probe/raw"), Some(vec![]));
    left["shape"] = json!([3]);
    right["shape"] = json!([2]);
    let messages = rule_messages(
        &diff_over(left, right, "parameter.cosine", "cosine"),
        RULE_PARAMETER_FRAME,
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(
        messages[0].contains("shape `3` 对 `2`"),
        "形状差异必须点名：{}",
        messages[0]
    );
}

#[test]
fn vector_family_uses_its_own_comparability_rule() {
    let left = declared_slice("act.a", json!([1.0, 2.0]), Some("sha256:aaa/run/l14/t5"), Some(vec![]));
    let right = declared_slice("act.b", json!([1.0, 2.0]), Some("sha256:bbb/run/l14/t5"), Some(vec![]));
    // 两侧切片的单位是 `param_norm`，`slice_proj` 对单位多态 ⇒ 输出单位必须是同一个；
    // 这里用一致的单位，让这条用例只考察可比性规则本身（单位不成立另有用例把关）。
    let computation = diff_over(left, right, "vector.proj", "param_norm");
    let violations = computation.graph_violations();
    assert_eq!(violations.len(), 1, "{violations:#?}");
    assert_eq!(violations[0].rule, RULE_VECTOR_FRAME);
    assert!(
        violations[0].message.starts_with("incomparable"),
        "{}",
        violations[0]
    );
    // `vector.proj` 不要求两侧是同一个量，但 frame 身份仍然必须一致。
    assert!(!same_quantity("vector.proj", atlas_formula::library()));
}

#[test]
fn undeclared_frame_is_undetermined_and_not_silently_equal() {
    // 两侧都不写 frame：设计 §2.3 / §3.3 规定空 / 缺 = 未声明，Atlas 不猜两个未声明的切片同系。
    let left = declared_slice("w.q", json!([1.0, 2.0]), None, Some(vec![]));
    let right = declared_slice("w.k", json!([1.0, 2.0]), None, Some(vec![]));
    let messages = rule_messages(
        &diff_over(left, right, "parameter.distance", "param_norm"),
        RULE_PARAMETER_FRAME,
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].starts_with("undetermined"), "{}", messages[0]);
    assert!(messages[0].contains("`frame` 没有双方声明"), "{}", messages[0]);
}

#[test]
fn empty_transforms_list_is_a_declaration_and_differs_from_an_absent_key() {
    // 左侧 `transforms: []` = 声明了没有变换；右侧缺键 = 没声明。两者不同一，因此无法断言。
    let left = declared_slice("w.q", json!([1.0, 2.0]), Some("ckpt_probe/raw"), Some(vec![]));
    let right = declared_slice("w.k", json!([1.0, 2.0]), Some("ckpt_probe/raw"), None);
    let messages = rule_messages(
        &diff_over(left, right, "parameter.diff", "param_norm"),
        RULE_PARAMETER_FRAME,
    );
    assert_eq!(messages.len(), 1, "{messages:#?}");
    assert!(messages[0].starts_with("undetermined"), "{}", messages[0]);
    assert!(
        messages[0].contains("`transforms` 没有双方声明"),
        "缺声明的一侧必须被点名：{}",
        messages[0]
    );
    assert!(
        messages[0].contains("第 1 个操作数 `p.b`"),
        "缺声明的是右侧：{}",
        messages[0]
    );

    // 两侧都声明 `[]`：变换链一致，不该产生可比性违规。
    let both = diff_over(
        declared_slice("w.q", json!([1.0, 2.0]), Some("ckpt_probe/raw"), Some(vec![])),
        declared_slice("w.k", json!([1.0, 2.0]), Some("ckpt_probe/raw"), Some(vec![])),
        "parameter.diff",
        "param_norm",
    );
    assert!(
        rule_messages(&both, RULE_PARAMETER_FRAME).is_empty(),
        "{:#?}",
        both.graph_violations()
    );
}

#[test]
fn an_undeclared_frame_still_allows_self_comparison_of_the_same_slice() {
    // §3.3：未声明 frame 的切片只允许同 id 自比较。两侧引用同一条输入即同一份声明。
    let computation = computation(
        "probe.self_compare",
        vec![input_with_slice(
            "p.a",
            "param_norm",
            declared_slice("w.q", json!([1.0, 2.0, 3.0]), None, None),
        )],
        vec![slice_node(
            "n",
            "parameter.diff",
            &[("x", "p.a"), ("y", "p.a")],
            "param_norm",
        )],
        vec![register("o", "n", "probe.parameter_diff", "param_norm")],
    );
    assert!(
        rule_messages(&computation, RULE_PARAMETER_FRAME).is_empty(),
        "{:#?}",
        computation.graph_violations()
    );
    let result = evaluate(&computation).expect("同 id 自比较应可求值");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!([0.0, 0.0, 0.0])));
}

// ---------------------------------------------------------------------------
// 声明本身写错：报错，不挑一个
// ---------------------------------------------------------------------------

#[test]
fn a_declared_count_that_disagrees_with_the_shape_is_rejected() {
    let mut slice = declared_slice("w.q", json!([1.0, 2.0, 3.0]), Some("ckpt/raw"), Some(vec![]));
    slice["n"] = json!(7);
    let input: atlas_compute::ComputationInput = serde_json::from_value(input_with_slice(
        "p.a",
        "param_norm",
        slice,
    ))
    .unwrap();
    let error = declare(&input, SliceFamily::Parameter)
        .err()
        .expect("n 与 shape 不一致是误写，必须报错");
    assert!(error.contains("n=7"), "{error}");
    assert!(error.contains("shape=3"), "{error}");
}

#[test]
fn the_reader_resolves_an_inline_declaration_to_numbers() {
    let input: atlas_compute::ComputationInput = serde_json::from_value(input_with_slice(
        "p.a",
        "param_norm",
        declared_slice("w.q", json!([3.0, 4.0]), Some("ckpt/raw"), Some(vec![])),
    ))
    .unwrap();
    let operand = declare(&input, SliceFamily::Parameter).expect("声明应可读");
    assert_eq!(operand.n, Some(2));
    assert_eq!(operand.shape, Some(vec![2]));
    assert_eq!(operand.frame.as_deref(), Some("ckpt/raw"));
    assert_eq!(operand.transforms, Some(Vec::new()));
    match &operand.payload {
        Payload::Inline(values) => assert_eq!(values, &vec![3.0, 4.0]),
        other => panic!("内联声明应解成数字，收到 {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 单位与层级：读公式的类型实例化，不读名单
// ---------------------------------------------------------------------------

/// 公式在给定实参（单位 + 数组性）下的返回单位，即类型实例化结果。
fn instantiated_unit(formula: &str, args: &[(&str, bool)]) -> Unit {
    let arg_types: Vec<atlas_formula::ArgType> = args
        .iter()
        .map(|(unit, array)| atlas_formula::ArgType {
            unit: Unit::from_name(unit),
            array: *array,
        })
        .collect();
    atlas_formula::library()
        .return_unit(formula, &arg_types)
        .unwrap_or_else(|| panic!("工程公式库里应有 `{formula}`"))
        .unwrap_or_else(|error| panic!("公式 `{formula}` 的类型实例化失败：{error}"))
}

#[test]
fn norm_and_diff_instantiations_preserve_the_operand_unit() {
    // `slice_norm<u>(x: u[]) -> u` / `slice_diff<u>(x: u[], y: u[]) -> u[]`：
    // 参数范数带它自己的 `param_norm`，差保持两侧的单位（Preserve）。
    assert_eq!(
        instantiated_unit("slice_norm", &[("param_norm", true)]),
        Unit::from_name("param_norm")
    );
    assert_eq!(
        instantiated_unit("slice_diff", &[("param_norm", true), ("param_norm", true)]),
        Unit::from_name("param_norm")
    );
    // 换一个声明单位，实例化跟着换：单位来自公式，不是逐算子写死的常数。
    assert_eq!(
        instantiated_unit("slice_norm", &[("vector_norm", true)]),
        Unit::from_name("vector_norm")
    );
    assert_eq!(
        instantiated_unit("slice_distance", &[("param_norm", true), ("param_norm", true)]),
        Unit::from_name("param_norm"),
        "`slice_distance<u> -> u`：L2 距离保持操作数单位（设计表把它写成 Ratio，公式没这么声明）"
    );
    assert_eq!(
        instantiated_unit("slice_dot", &[("param_norm", true), ("param_norm", true)]),
        Unit::from_name("param_norm^2"),
        "`slice_dot<u,v> -> u*v`：点积是单位的乘积（设计表把它写成 Scalar，公式没这么声明）"
    );
}

#[test]
fn cosine_instantiations_are_independent_of_the_operand_unit() {
    for operand in ["param_norm", "vector_norm", "nat"] {
        assert_eq!(
            instantiated_unit("slice_cos", &[(operand, true), (operand, true)]),
            Unit::Cosine,
            "`slice_cos<u> -> cosine`：夹角与实参单位无关"
        );
    }
}

#[test]
fn same_quantity_and_level_come_from_the_formula_declaration() {
    // 切片算子的元数据现在从 IR 声明读出（不再是 Rust 表）。遍历声明表里 family 落在
    // 切片族的算子，逐个确认：元数与同量都等于**被引用公式自己的声明**，层级恒为 L1。
    let library = atlas_formula::library();
    let slice_ops: Vec<&str> = library
        .ops()
        .filter(|decl| matches!(decl.family.as_deref(), Some("parameter") | Some("vector")))
        .map(|decl| decl.op.as_str())
        .collect();
    assert!(
        slice_ops.iter().any(|op| *op == "parameter.norm") && slice_ops.iter().any(|op| *op == "vector.residual"),
        "声明表必须覆盖全部切片算子"
    );
    for op in slice_ops {
        let meta = slice_operator(op, library).expect("切片算子必须能从声明读出");
        let compiled = library
            .get(&meta.formula)
            .unwrap_or_else(|| panic!("`{op}` 声明的公式 `{}` 应在工程公式库里", meta.formula));
        assert_eq!(
            compiled.signature.params.len(),
            meta.arity,
            "`{op}` 的元数与公式签名不一致"
        );
        assert_eq!(
            same_quantity(op, library),
            compiled.signature.same_quantity,
            "`{op}` 的同量判断应等于公式 `{}` 自己的声明",
            meta.formula
        );
        assert_eq!(
            atlas_compute::op_meta::level(op, library),
            Level::L1,
            "切片寻址算子读产物里的真实载荷（设计 §2.2 的 L1）"
        );
    }
    assert!(same_quantity("parameter.diff", library));
    assert!(same_quantity("parameter.cosine", library));
    assert!(!same_quantity("parameter.norm", library));
    assert_eq!(
        slice_operator("parameter.norm", library).unwrap().family,
        SliceFamily::Parameter
    );
}

#[test]
fn a_port_unit_that_disagrees_with_the_instantiation_is_rejected() {
    // 端口单位只能等于实例化结果：这里把 `parameter.norm` 的输出谎报成 `ratio`。
    let computation = computation(
        "probe.wrong_port_unit",
        vec![input_with_slice(
            "p.a",
            "param_norm",
            declared_slice("w.q", json!([3.0, 4.0]), Some("ckpt/raw"), Some(vec![])),
        )],
        vec![slice_node("p.norm", "parameter.norm", &[("x", "p.a")], "ratio")],
        vec![register("o.norm", "p.norm", "probe.parameter_norm", "ratio")],
    );
    // 单位谎报现在由图闸在求值前拒收（graph.unit_equality）——比"跑一遍再把节点标错"
    // 更强：这条边根本建不起来，因此不可能有读数被顺带产出（ATLAS.md §4：拒绝建边是正确输出）。
    let refusal = evaluate(&computation).expect_err("端口单位与实例化结果不符时必须拒收");
    assert!(refusal.contains("graph.unit_equality"), "{refusal}");
    assert!(
        refusal.contains("param_norm") && refusal.contains("ratio"),
        "拒收理由必须点名两侧单位：{refusal}"
    );
}
