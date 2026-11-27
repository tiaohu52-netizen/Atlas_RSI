//! `atlas formula list --json` 把单位一侧的**结构**说出来，而不是只给展示串。
//!
//! 为什么需要：Python 侧（`atlas_runtime/ir_eval.py`）要按公式声明决定 IR 文档输出端口的单位。
//! 只有展示串（`u[pos,feat]`、`u*v`）时，它就得靠「这个名字看起来像不像一个字母」猜哪个是
//! 单位变量 —— 猜错一次绑定，产出单位就写成别的量（`u` 绑成 `scalar` 还是 `count` 是两个不同
//! 的数），而这正是要防的「看着像数的假读数」。编译器本来就知道答案，不该往外推。

mod common;

use std::fs;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};

fn rows() -> Vec<Value> {
    let output = atlas(&["formula", "list", "--json"]);
    assert!(output.status.success(), "{}", combined(&output));
    let doc: Value = serde_json::from_slice(&output.stdout).expect("formula list --json 应当是 JSON");
    doc["formulas"]
        .as_array()
        .expect("formulas 应当是数组")
        .clone()
}

fn row(name: &str) -> Value {
    rows()
        .into_iter()
        .find(|item| item["name"].as_str() == Some(name))
        .unwrap_or_else(|| panic!("公式库里没有 {name}"))
}

#[test]
fn named_units_are_reported_as_named_including_dimensionless_tags() {
    // `nat` / `nll` / `count` / `probability` 是无量纲结果上的**具名标签**（见
    // `crates/atlas-formula/src/check.rs::ascribe_dimensionless_tag`）。
    // 调用方照名字用即可，不需要知道它是标签还是量纲单位。
    for (formula, want) in [
        ("softmax_entropy", "nat"),
        ("nll_mean", "nll"),
        ("coordinate_energy_effective_count", "count"),
        ("top1_hit", "probability"),
    ] {
        let item = row(formula);
        assert_eq!(item["ret_form"]["kind"].as_str(), Some("named"), "{formula}");
        assert_eq!(item["ret_form"]["name"].as_str(), Some(want), "{formula}");
        assert_eq!(item["ret"].as_str(), Some(want), "{formula} 的展示串与结构应一致");
    }
}

#[test]
fn unit_variables_are_reported_as_variables_with_their_binding_source() {
    let item = row("mean_abs");
    assert_eq!(item["ret_form"]["kind"].as_str(), Some("var"));
    assert_eq!(item["ret_form"]["name"].as_str(), Some("u"));
    let forms = item["param_forms"].as_array().expect("param_forms 应当是数组");
    assert_eq!(forms.len(), 1);
    assert_eq!(forms[0]["kind"].as_str(), Some("var"));
    assert_eq!(forms[0]["name"].as_str(), Some("u"));

    // 混合情形：`x` 带单位变量、`floor` 是具名标量 —— 变量只能从 `x` 那侧绑定。
    let mixed = row("coordinate_energy_effective_count");
    let forms = mixed["param_forms"].as_array().expect("param_forms 应当是数组");
    assert_eq!(forms[0]["kind"].as_str(), Some("var"));
    assert_eq!(forms[1]["kind"].as_str(), Some("named"));
    assert_eq!(forms[1]["name"].as_str(), Some("scalar"));
}

#[test]
fn a_unit_expression_is_reported_as_such_rather_than_a_guessable_name() {
    // `slice_dot(u[], u[]) -> u*v`：乘除式没有唯一答案，只能由调用方显式声明单位。
    // 这里如实报 `expr` 且不给名字，Python 才不会把「猜不出来」当成「就是 scalar」。
    let item = row("slice_dot");
    assert_eq!(item["ret_form"]["kind"].as_str(), Some("expr"));
    assert!(item["ret_form"]["name"].is_null(), "expr 不该带一个可被误用的名字");
    assert_eq!(item["ret"].as_str(), Some("u*v"));
}

#[test]
fn every_formula_publishes_a_digest_of_its_definition_body() {
    // 摘要指定义体，不指名字（设计 §2.3）：全部公式共用一个值就是算错了对象。
    let library = rows();
    assert!(!library.is_empty());
    let mut distinct = std::collections::BTreeSet::new();
    for item in &library {
        let name = item["name"].as_str().expect("公式有名字");
        let digest = item["digest"]
            .as_str()
            .unwrap_or_else(|| panic!("{name} 没有发布定义摘要：{:?}", item["digest"]));
        assert!(
            digest.starts_with("sha256:") && digest.len() == 71,
            "{name} 的摘要不是 `sha256:` + 64 位十六进制：{digest}"
        );
        distinct.insert(digest.to_string());
    }
    assert!(
        distinct.len() > 1,
        "发布出来的摘要全部相同 ⇒ 它没有指到各自的定义体"
    );
}

#[test]
fn the_published_digest_equals_the_one_stamped_on_computation_results() {
    // 一份标准，两个生产者：`formula list` 公布的摘要必须逐字等于求值器盖在结果 `meta` 上的摘要。
    // 这两条路径一个走清单、一个走 `compute run` 的结果，任何一套自己算哈希都会在这里露出来。
    let want = row("slice_norm")["digest"]
        .as_str()
        .expect("slice_norm 的定义摘要")
        .to_string();
    let dir = temp_dir("estimator-digest");
    let doc = dir.join("computation.json");
    write_json(
        &doc,
        &json!({
            "schema": "atlas.computation/2",
            "id": "digest-cross-check",
            "inputs": [{ "id": "x", "role": "artifact", "unit": "scalar", "value": [3.0, 4.0] }],
            "nodes": [{
                "id": "norm", "op": "atlas.slice_norm", "level": "l2",
                "args": [{ "port": "x", "input": "x" }],
                "outputs": [{ "name": "v", "identity": { "unit": "scalar", "estimator": "example.norm" } }]
            }],
            "outputs": [{ "id": "out", "node": "norm", "port": "v", "quantity": "example.norm" }]
        }),
    );
    let out = dir.join("result.json");
    let run = atlas(&[
        "compute",
        "run",
        doc.to_str().expect("utf-8 path"),
        "--out",
        out.to_str().expect("utf-8 path"),
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let result: Value =
        serde_json::from_slice(&fs::read(&out).expect("结果文件")).expect("结果 JSON");
    assert_eq!(
        result["outputs"][0]["meta"]["estimator_digest"].as_str(),
        Some(want.as_str()),
        "清单里的摘要与结果上的摘要不是同一个值 ⇒ 存在第二套哈希"
    );
    fs::remove_dir_all(&dir).ok();
}
