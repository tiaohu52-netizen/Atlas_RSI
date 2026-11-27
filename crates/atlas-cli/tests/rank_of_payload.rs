//! 载荷**实际是几秩**是实测的：声明 `u[,,]` 的算子必须能看到那份载荷真的是 rank-3。
//!
//! 缘起（2026-11-03 实测）：`graph.rs::json_rank` 把维数 ≥ 3 的载荷塌成 `Rank::Vector`，
//! 于是新分发的 `atlas.head_mean<u>(a: u[query, key, head])` 对着真的 rank-3 载荷报
//! 「实际是秩 1 数组」，模板进不来。这里钉三件事：
//! 1. rank-3 载荷满足 rank-3 声明（修好的那侧）；
//! 2. 秩更低的载荷满足不了 rank-3 声明（闸仍然在闸）；
//! 3. **声明秩是下限**这条既有语义没被动：标量 / 向量公式对更高秩载荷按元素提升、形状保持
//!    （与 `crates/atlas-compute/tests/user_formulas.rs` 同一条口径，这里从 CLI 侧再钉一次）。

mod common;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};
use std::path::Path;

fn doc(op: &str, params: &[(&str, &str)], payload: Value, out_unit: &str) -> Value {
    let args: Vec<Value> = params
        .iter()
        .map(|(port, input)| json!({"port": port, "input": input}))
        .collect();
    json!({
        "schema": "atlas.computation/2",
        "id": "rank-of-payload",
        "inputs": [{"id": params[0].1, "role": "readout", "unit": "scalar", "value": payload}],
        "nodes": [{
            "id": "n", "op": op, "level": "l2", "args": args,
            "outputs": [{"name": "v", "identity": {"unit": out_unit, "estimator": op}}]
        }],
        "outputs": [{"id": "o", "node": "n", "port": "v", "quantity": "q", "unit": out_unit,
                     "estimator": op}]
    })
}

fn check(path: &Path) -> (bool, String) {
    let out = atlas(&["compute", "check", path.to_str().expect("utf-8 path")]);
    (out.status.success(), combined(&out))
}

#[test]
fn a_rank_three_payload_satisfies_a_rank_three_operand() {
    // `head_mean<u>(a: u[query, key, head]) -> u[query, key]`：签名要秩 3，载荷就是秩 3。
    let dir = temp_dir("rank-three-ok");
    let path = dir.join("computation.json");
    write_json(&path, &doc("atlas.head_mean", &[("a", "readout.x")],
                           json!([[[0.1, 0.3], [0.5, 0.7]], [[0.2, 0.4], [0.6, 0.8]]]),
                           "scalar"));
    let (ok, text) = check(&path);
    assert!(ok, "秩 3 的公式配秩 3 的载荷本应通过，实得：{text}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_lower_rank_payload_cannot_satisfy_a_rank_three_operand() {
    // 修好「实际秩」这一侧之后，闸仍然在闸：秩 2 的载荷满足不了声明 `u[,,]` 的操作数。
    let dir = temp_dir("rank-two-against-three");
    let path = dir.join("computation.json");
    write_json(&path, &doc("atlas.head_mean", &[("a", "readout.x")],
                           json!([[0.1, 0.3], [0.5, 0.7]]),
                           "scalar"));
    let (ok, text) = check(&path);
    assert!(!ok, "秩 2 的载荷本不该满足秩 3 的操作数，实得：{text}");
    assert!(
        text.contains("秩"),
        "拒绝必须点名是秩的问题，而不是含糊失败：{text}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn declared_rank_stays_a_lower_bound_for_elementwise_formulas() {
    // 这条是**没有被动**的那一侧：声明 `u[]` 的逐元素/全体归约公式接受更高秩的载荷
    // （`slice_norm` 沿全体归约），与 `user_formulas.rs` 的按元素提升同一条口径。
    // 把它写进 CLI 侧是因为这次的改动就在同一个函数里：塌档要修，下限语义不能跟着改坏。
    let dir = temp_dir("rank-three-for-vector");
    let path = dir.join("computation.json");
    write_json(&path, &doc("atlas.slice_norm", &[("x", "readout.x")],
                           json!([[[1.0, 2.0]], [[3.0, 4.0]]]),
                           "scalar"));
    let (ok, text) = check(&path);
    assert!(ok, "声明秩是下限：秩 3 的载荷应能满足 `u[]`，实得：{text}");
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn a_rank_two_payload_still_satisfies_a_matrix_operand() {
    // 同一份解释不能把已有的秩 2 情形带崩：`cos_matrix` 要 `scalar[row, feat]`。
    let dir = temp_dir("rank-two-still-ok");
    let path = dir.join("computation.json");
    write_json(
        &path,
        &json!({
            "schema": "atlas.computation/2",
            "id": "rank-two",
            "inputs": [
                {"id": "readout.x", "role": "readout", "unit": "scalar", "value": [[1.0, 0.0], [0.0, 1.0]]},
                {"id": "readout.y", "role": "readout", "unit": "scalar", "value": [[1.0, 2.0], [2.0, 1.0]]}
            ],
            "nodes": [{
                "id": "n", "op": "atlas.cos_matrix", "level": "l2",
                "args": [{"port": "x", "input": "readout.x"}, {"port": "y", "input": "readout.y"}],
                "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.cos_matrix"}}]
            }],
            "outputs": [{"id": "o", "node": "n", "port": "v", "quantity": "q", "unit": "scalar",
                         "estimator": "atlas.cos_matrix"}]
        }),
    );
    let (ok, text) = check(&path);
    assert!(ok, "秩 2 的既有情形被这次改动带崩：{text}");
    std::fs::remove_dir_all(&dir).ok();
}
