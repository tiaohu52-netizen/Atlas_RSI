//! 数值与单位口径类测试：行数统计、逐元素加减与除零拒绝。

use super::*;

#[test]
fn counts_lines_and_combines_with_inline_values() {
    let uri = temp_corpus("lines", b"alpha\nbeta\ngamma\n");
    let mut params = Map::new();
    params.insert("value".to_string(), json!(3));
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "lines".to_string(),
        inputs: vec![corpus_input("c0", &uri)],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n0",
                "corpus.line_count",
                vec![arg_input("corpus", "c0")],
                Map::new(),
                Unit::Count,
                "count",
            ),
            node("n1", "atlas.const", vec![], params, Unit::Count, "value"),
            node(
                "n2",
                "atlas.ratio",
                vec![arg_node("x", "n0", "count"), arg_node("y", "n1", "value")],
                Map::new(),
                Unit::Ratio,
                "ratio",
            ),
        ],
        outputs: vec![
            output("o0", "n0", "count", "corpus.line_count", Unit::Count),
            output("o1", "n2", "ratio", "corpus.lines_per_block", Unit::Ratio),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Ok, "{:?}", result.outputs);
    assert_eq!(result.outputs[0].value, Some(json!(3)));
    // 3 / 3 = 1.0：真实语料行数除以常量 3
    assert_eq!(result.outputs[1].value, Some(json!(1.0)));
    assert!(result.violations_against(&computation).is_empty());
    assert_eq!(result.provenance.nodes_evaluated, 3);
    assert!(result.provenance.needs_backend.is_empty());
}

#[test]
fn add_and_sub_are_elementwise_and_keep_units() {
    let mut computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "arith".to_string(),
        inputs: vec![
            inline_input("a", json!([1.0, 2.0, 3.0]), Unit::Count),
            inline_input("b", json!([0.5, 1.0, 1.5]), Unit::Count),
        ],
        objects: Vec::new(),
        nodes: vec![],
        outputs: vec![],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    computation.nodes = vec![
        node(
            "sum",
            "atlas.add",
            vec![arg_input("x", "a"), arg_input("y", "b")],
            Map::new(),
            Unit::Count,
            "y",
        ),
        node(
            "diff",
            "atlas.sub",
            vec![arg_node("x", "sum", "y"), arg_input("y", "b")],
            Map::new(),
            Unit::Count,
            "y",
        ),
    ];
    computation.outputs = vec![
        output("o0", "sum", "y", "sum", Unit::Count),
        output("o1", "diff", "y", "diff", Unit::Count),
    ];
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.outputs[0].value, Some(json!([1.5, 3.0, 4.5])));
    assert_eq!(result.outputs[1].value, Some(json!([1.0, 2.0, 3.0])));
}

#[test]
fn division_by_zero_is_an_error_not_a_value() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "div0".to_string(),
        inputs: vec![
            inline_input("a", json!(2.0), Unit::Count),
            inline_input("b", json!(0.0), Unit::Count),
        ],
        objects: Vec::new(),
        nodes: vec![node(
            "n0",
            "atlas.ratio",
            vec![arg_input("x", "a"), arg_input("y", "b")],
            Map::new(),
            Unit::Ratio,
            "ratio",
        )],
        outputs: vec![output("o0", "n0", "ratio", "ratio", Unit::Ratio)],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Error);
    assert!(result.outputs[0].value.is_none());
    assert!(result.outputs[0]
        .reason
        .as_deref()
        .unwrap()
        .contains("分母为 0"));
}

