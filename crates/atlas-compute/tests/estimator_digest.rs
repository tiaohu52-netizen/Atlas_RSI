//! 结果里带「用的是哪一份数学」：节点 `op` 解析到分发库里的定义时，输出 `meta` 盖一条
//! 定义**内容摘要**（设计 §2.3 / `crates/atlas-core/src/definition.rs`）。
//!
//! 守两件事：
//! 1. **同一份数学 ⇒ 同一个摘要，不同的数学 ⇒ 不同的摘要**。名字相等不构成可比，
//!    所以摘要必须由定义体来定：同一个文档跑两次必须给同一个值（可复算），
//!    两条不同公式必须给不同的值（否则摘要就成了装饰）。
//! 2. **说不出摘要就不写**。算子背后没有分发定义（外部后端的称呼、文档自造的估计器）时，
//!    缺键即 `name_only`，比较结论最多 `undetermined`；在这里编一个摘要冒充身份，
//!    就是把 §2.3 要防的「假身份」重新欠一遍。

use atlas_compute::{evaluate, Computation, ComputeStatus};
use atlas_core::{estimator_admission, Caliber, DefinitionIdentity};
use serde_json::{json, Value};

fn computation(node: Value, output: Value) -> Computation {
    serde_json::from_value(json!({
        "schema": "atlas.computation/2",
        "id": "estimator-digest",
        "inputs": [
            { "id": "x", "role": "artifact", "unit": "scalar", "value": [1.0, 2.0] },
            { "id": "y", "role": "artifact", "unit": "scalar", "value": [3.0, 4.0] }
        ],
        "nodes": [node],
        "outputs": [output]
    }))
    .unwrap()
}

/// 一条真跑通的折叠：`atlas.slice_dot(x, y)`，端口身份按公式声明。
fn folded() -> Computation {
    computation(
        json!({
            "id": "dot", "op": "atlas.slice_dot", "level": "l2",
            "args": [{ "port": "x", "input": "x" }, { "port": "y", "input": "y" }],
            "outputs": [{ "name": "value", "identity": { "unit": "scalar", "estimator": "example.dot" } }]
        }),
        json!({ "id": "result", "node": "dot", "port": "value", "quantity": "example.dot" }),
    )
}

fn stamped(digest: &str) -> Caliber {
    serde_json::from_value(json!({
        "estimator": "example.dot",
        "rowset": "fixture",
        "n": 1,
        "aggregation": "none",
        "scope": "n/a",
        "extra": { "estimator_digest": digest }
    }))
    .expect("caliber fixture")
}

#[test]
fn a_formula_backed_fold_stamps_the_definition_digest() {
    let result = evaluate(&folded()).expect("well-formed fold");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    let digest = result.outputs[0].meta["estimator_digest"].as_str().unwrap_or_default();
    assert!(
        digest.starts_with("sha256:") && digest.len() == 71,
        "摘要应当是 `sha256:` 加 64 位十六进制，实得 {digest:?}"
    );
}

#[test]
fn the_stamp_is_the_definition_not_the_name() {
    // 同一条数学 ⇒ 同一个摘要（跑两次）；不同的数学 ⇒ 不同的摘要（换一条公式）。
    let first = evaluate(&folded()).unwrap();
    let second = evaluate(&folded()).unwrap();
    let left = first.outputs[0].meta["estimator_digest"].clone();
    let right = second.outputs[0].meta["estimator_digest"].clone();
    assert_eq!(left, right, "同一份定义两次求值给出不同摘要 ⇒ 不可复算");

    let other = computation(
        json!({
            "id": "norm", "op": "atlas.slice_norm", "level": "l2",
            "args": [{ "port": "x", "input": "x" }],
            "outputs": [{ "name": "value", "identity": { "unit": "scalar", "estimator": "example.dot" } }]
        }),
        // 端口单位与另一条公式相同：只有摘要能区分这两条数学。
        json!({ "id": "result", "node": "norm", "port": "value", "quantity": "example.norm" }),
    );
    let evaluated = evaluate(&other).expect("well-formed norm fold");
    let digest = evaluated.outputs[0].meta["estimator_digest"].clone();
    assert_ne!(digest, left, "两条不同公式共享摘要 ⇒ 摘要成了装饰");
}

#[test]
fn the_stamp_upgrades_a_reader_identity_from_name_only_to_defined() {
    // 这一步才是 §2.3 要的：生产者盖了摘要之后，比较链路按摘要入场。
    let result = evaluate(&folded()).unwrap();
    let digest = result.outputs[0].meta["estimator_digest"]
        .as_str()
        .expect("stamped digest");
    let with_digest = stamped(digest);
    assert!(with_digest.estimator_identity().is_defined());

    // 名字相同、对面没有摘要：不构成可比，只能 undetermined（而不是静默相减）。
    let admission = estimator_admission(
        &with_digest.estimator_identity(),
        &DefinitionIdentity::name_only("example.dot"),
        &with_digest.equivalences(),
    );
    assert!(
        matches!(admission, atlas_core::Admission::Undetermined { .. }),
        "只有名字的一侧本不该被放行，实得 {admission:?}"
    );

    // 名字相同、摘要也相同：按定义入场。
    let twin = stamped(digest);
    assert!(matches!(
        estimator_admission(
            &with_digest.estimator_identity(),
            &twin.estimator_identity(),
            &[]
        ),
        atlas_core::Admission::Comparable
    ));
}

#[test]
fn a_node_without_a_shipped_definition_stamps_nothing() {
    // `atlas.const` 是图自带的常量算子，不是公式库里的定义：说不出摘要就不写这个键。
    let calculation = computation(
        json!({
            "id": "pass", "op": "atlas.const", "level": "l2", "params": { "value": 7 },
            "outputs": [{ "name": "v", "identity": { "unit": "scalar", "estimator": "fixture.const" } }]
        }),
        json!({ "id": "result", "node": "pass", "port": "v", "quantity": "fixture.const" }),
    );
    let result = evaluate(&calculation).expect("well-formed constant");
    assert_eq!(result.status, ComputeStatus::Ok, "{:#?}", result.outputs);
    let meta = &result.outputs[0].meta;
    assert!(
        !meta.contains_key("estimator_digest"),
        "没有分发定义可指时不该编一个摘要：{meta:?}"
    );
    assert!(
        !meta.contains_key("aggregation_digest"),
        "同上，聚合口径的摘要也不能凭空补：{meta:?}"
    );
}
