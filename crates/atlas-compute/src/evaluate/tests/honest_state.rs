//! 诚实状态类测试：未知算子、下游缺失、部分可用与非法计算拒绝。

use super::*;

#[test]
fn unknown_op_is_packaged_as_needs_backend() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "unknown".to_string(),
        inputs: vec![corpus_input("c0", "/tmp/whatever.txt")],
        objects: Vec::new(),
        nodes: vec![node(
            "n0",
            "model.attention_entropy",
            vec![arg_input("model", "c0")],
            Map::new(),
            Unit::Nat,
            "entropy",
        )],
        outputs: vec![output(
            "o0",
            "n0",
            "entropy",
            "model.attention_entropy",
            Unit::Nat,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert_eq!(result.outputs[0].status, BackendStatus::NeedsBackend);
    assert_eq!(result.provenance.needs_backend.len(), 1);
    assert_eq!(
        result.provenance.needs_backend[0].op,
        "model.attention_entropy"
    );
    assert_eq!(result.provenance.needs_backend[0].ports, vec!["entropy"]);
}

#[test]
fn downstream_of_unknown_op_is_missing_not_ok() {
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "downstream".to_string(),
        inputs: vec![],
        objects: Vec::new(),
        nodes: vec![
            node(
                "n0",
                "model.attention_entropy",
                vec![],
                Map::new(),
                Unit::Nat,
                "entropy",
            ),
            node(
                "n1",
                "atlas.add",
                vec![arg_node("x", "n0", "entropy")],
                Map::new(),
                Unit::Nat,
                "sum",
            ),
        ],
        outputs: vec![output(
            "o0",
            "n1",
            "sum",
            "model.attention_entropy",
            Unit::Nat,
        )],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    // 上游需要后端 ⇒ 下游同样需要后端，不能自己补一个值。
    assert_eq!(result.status, ComputeStatus::NeedsBackend);
    assert_eq!(result.provenance.nodes_evaluated, 0);
    let reason = result.outputs[0].reason.as_deref().unwrap_or("");
    assert!(reason.contains("依赖节点 `n0`"), "实际原因：{reason}");
}

#[test]
fn partial_when_one_output_is_ok_and_another_needs_backend() {
    let uri = temp_corpus("partial", b"one\ntwo");
    let computation = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "partial".to_string(),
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
            node(
                "n1",
                "model.hidden_norm",
                vec![],
                Map::new(),
                Unit::Norm,
                "norm",
            ),
        ],
        outputs: vec![
            output("o0", "n0", "count", "corpus.line_count", Unit::Count),
            output("o1", "n1", "norm", "model.hidden_norm", Unit::Norm),
        ],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    let result = evaluate(&computation).unwrap();
    assert_eq!(result.status, ComputeStatus::Partial);
    assert_eq!(result.outputs[0].value, Some(json!(2)));
    assert_eq!(result.outputs[1].status, BackendStatus::NeedsBackend);
    assert_eq!(result.provenance.nodes_evaluated, 1);
}

#[test]
fn invalid_computation_is_refused() {
    let mut broken = Computation {
        schema: crate::SCHEMA_COMPUTATION.to_string(),
        id: "broken".to_string(),
        inputs: vec![],
        objects: Vec::new(),
        nodes: vec![],
        outputs: vec![],
        provenance: ComputationProvenance::default(),
        meta: Map::new(), local_formulas: Vec::new(),
    };
    broken.id.clear();
    assert!(evaluate(&broken).is_err());
    // 算子登记不再是 Rust 数组：全部经 IR 声明读出（设计 §2.2）。
    let library = atlas_formula::library();
    assert!(library.ops().count() > 0, "算子声明表不能为空");
    // `atlas.add` 现在是**带 @fold 的真公式**（二元公式 + 折叠声明），
    // 不再是一张 declare-only 的结构表：它的身份（same_quantity）必须仍从声明读出。
    assert!(
        library.op_decl("atlas.add").is_some(),
        "atlas.add 必须由 IR 声明登记，而不是 Rust 里的算子名分支"
    );
    assert!(
        !crate::op_meta::is_primitive("atlas.add", library),
        "atlas.add 已有公式体，不该再被当作 declare-only 结构算子"
    );
    assert!(
        crate::op_meta::same_quantity("atlas.add", library),
        "加法两侧必须同量：这条身份要能从 IR 声明读出来"
    );
    assert!(
        crate::op_meta::is_primitive("corpus.line_count", library),
        "corpus.line_count 这类结构原语应作为 declare-only 声明被读出"
    );
}

