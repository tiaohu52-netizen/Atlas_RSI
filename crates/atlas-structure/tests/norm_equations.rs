//! 方程即 IR：两种归一化都命中同一个模式，但**渲染出的句子必须不同**（设计 §2.6）。
//!
//! 今天 Python 的 `declaration.py::_equations_for` 按角色返回字符串，把 `nn.LayerNorm` 与
//! RMSNorm 都写成 `h ← rmsnorm(h) ⊙ γ`——对 LayerNorm 是错误陈述。这里的文字只从图上
//! 这条流自己声明的事实渲染，模式只负责「是不是归一化类」，不负责它内部做了什么。

mod common;

use atlas_structure::{
    compute, equation::render_equation, r#match::MatchKind, PatternRequest, SCHEMA_MODEL_GRAPH,
};
use common::{annotation_of, missing_text, node, role_objects};
use serde_json::{json, Value};

/// 形状：归一化沿 `d` 轴，长度 8（前端导得出才写）。
fn shape() -> Value {
    json!([
        { "axis": "batch", "length": 2 },
        { "axis": "seq", "length": 4 },
        { "axis": "d", "length": 8 }
    ])
}

fn centered_graph() -> Value {
    json!([
        node("n0", "constant", &[]),
        node("n1", "parameter", &[]),
        node("n2", "parameter", &[]),
        { "id": "n3", "kind": "normalize", "inputs": ["n0", "n2"],
          "attrs": {"op": "mean_center", "eps": 1e-5, "shift": true},
          "shape": shape() },
        { "id": "n4", "kind": "element_wise", "inputs": ["n3", "n1"],
          "attrs": {"op": "scale_by"}, "shape": shape() },
    ])
}

fn root_mean_graph() -> Value {
    json!([
        node("m0", "constant", &[]),
        node("m1", "parameter", &[]),
        { "id": "m2", "kind": "normalize", "inputs": ["m0"],
          "attrs": {"op": "root_mean_square", "eps": 1e-6, "shift": false},
          "shape": shape() },
        { "id": "m3", "kind": "element_wise", "inputs": ["m2", "m1"],
          "attrs": {"op": "scale_by"}, "shape": shape() },
    ])
}

fn annotate(nodes: Value) -> atlas_structure::RoleAnnotationDocument {
    let input: PatternRequest = serde_json::from_value(json!({
        "graph": {
            "schema": SCHEMA_MODEL_GRAPH,
            "model_digest": "sha256:fixture",
            "nodes": nodes,
        },
        "shipped": ["norm_like"],
    }))
    .unwrap();
    compute(&input).expect("两种归一化都该算得出标注")
}

#[test]
fn both_normalizations_are_the_same_role_because_the_shape_is_the_same() {
    let centered = annotate(centered_graph());
    let root = annotate(root_mean_graph());
    assert_eq!(role_objects(&centered, "norm_like"), vec!["n3".to_string()]);
    assert_eq!(role_objects(&root, "norm_like"), vec!["m2".to_string()]);
    assert_eq!(annotation_of(&centered, "n3").confidence, MatchKind::Exact);
    assert_eq!(annotation_of(&root, "m2").confidence, MatchKind::Exact);
    assert_eq!(annotation_of(&centered, "n3").pattern_id.as_deref(), Some("norm_like"));
}

#[test]
fn the_rendered_equations_differ_because_they_are_rendered_from_the_graph() {
    let centered = annotate(centered_graph());
    let root = annotate(root_mean_graph());
    let centered_text = render_equation(
        &serde_json::from_value(json!({
            "schema": SCHEMA_MODEL_GRAPH, "model_digest": "sha256:fixture", "nodes": centered_graph()
        }))
        .unwrap(),
        annotation_of(&centered, "n3"),
    );
    let root_text = render_equation(
        &serde_json::from_value(json!({
            "schema": SCHEMA_MODEL_GRAPH, "model_digest": "sha256:fixture", "nodes": root_mean_graph()
        }))
        .unwrap(),
        annotation_of(&root, "m2"),
    );
    // 角色相同、句子不同：文字来自这条流声明的属性，不是从角色套模板。
    assert_ne!(centered_text, root_text);
    assert!(centered_text.contains("mean_center"), "{centered_text}");
    assert!(centered_text.contains("shift"), "{centered_text}");
    assert!(!centered_text.contains("root_mean_square"), "把均方根写成减均值就是 §2.6 的错误陈述");
    assert!(root_text.contains("root_mean_square"), "{root_text}");
    assert!(!root_text.contains("mean_center"), "{root_text}");
    // 每个符号都可追溯到图上声明的事实：形状与 eps 都在文本里。
    assert!(centered_text.contains("d=8"), "{centered_text}");
    assert!(centered_text.contains("n4"), "合成缩放的那一步也属于该对象");
}

#[test]
fn missing_shape_is_reported_as_missing_not_as_a_failed_run() {
    // 同一个归一化，但前端导不出形状：模式要求形状事实，缺了就写 missing。
    let nodes = json!([
        node("p0", "constant", &[]),
        node("p1", "parameter", &[]),
        { "id": "p2", "kind": "normalize", "inputs": ["p0", "p1"], "attrs": {"op": "mean_center"}, "shape": [] },
    ]);
    let document = annotate(nodes);
    assert!(
        role_objects(&document, "norm_like").is_empty(),
        "缺判据时不默认给角色"
    );
    let text = missing_text(&document);
    assert!(text.contains("形状未声明"), "{text}");
    assert!(text.contains("p2"), "missing 要指名是哪个节点导不出：{text}");
    // 但图里每个节点仍然处处可寻址。
    for id in ["p0", "p1", "p2"] {
        assert!(document
            .annotations
            .iter()
            .any(|item| item.members.iter().any(|member| member == id)));
    }
}

#[test]
fn a_unit_requirement_reports_absent_unit_instead_of_guessing_one() {
    // 用户自带的模式要求声明单位；图里没有 ⇒ missing，不是错误、也不是别的角色。
    let nodes = json!([
        node("q0", "constant", &[]),
        node("q1", "reduce", &["q0"]),
    ]);
    let input: PatternRequest = serde_json::from_value(json!({
        "graph": {"schema": SCHEMA_MODEL_GRAPH, "model_digest": "d", "nodes": nodes},
        "patterns": [{
            "id": "unit_check",
            "role": "unit_bound_reduce",
            "nodes": [{ "var": "fold", "kinds": ["reduce"], "needs_unit": true }],
            "edges": []
        }]
    }))
    .unwrap();
    let document = compute(&input).unwrap();
    assert!(role_objects(&document, "unit_bound_reduce").is_empty());
    let text = missing_text(&document);
    assert!(text.contains("单位未声明"), "{text}");
    assert_eq!(
        document
            .annotations
            .iter()
            .filter(|item| item.role == atlas_structure::ROLE_UNANNOTATED)
            .count(),
        2
    );
}
