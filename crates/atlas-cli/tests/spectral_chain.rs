//! 谱量这条链在 CLI 上的两端：数出来的谱要等于闭式解，越界的输入必须点名拒。
//!
//! 与 Python 侧的 numpy 参照（`atlas_runtime/tests/test_spectral_kernel_oracle.py`）互补：
//! 那份对的是 LAPACK，这份对的是**不需要线代库**的事实 —— 2×2 的解析解、以及
//! 「Gram 的谱之和等于元素平方和（迹）」。内核若算错了对象，这两条一起露出来。

mod common;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};
use std::fs;

fn run(doc: &Value, tag: &str) -> Result<Value, String> {
    let dir = temp_dir(tag);
    let path = dir.join("computation.json");
    write_json(&path, doc);
    let out = dir.join("result.json");
    let proc = atlas(&[
        "compute",
        "run",
        path.to_str().expect("utf-8 path"),
        "--out",
        out.to_str().expect("utf-8 path"),
    ]);
    let text = combined(&proc);
    let result = if proc.status.success() && out.exists() {
        fs::read(&out).ok().and_then(|bytes| serde_json::from_slice(&bytes).ok())
    } else {
        None
    };
    fs::remove_dir_all(&dir).ok();
    result.ok_or(text)
}

fn doc(id: &str, inputs: Vec<Value>, nodes: Vec<Value>, outputs: Vec<Value>) -> Value {
    json!({
        "schema": "atlas.computation/2",
        "id": id,
        "inputs": inputs,
        "nodes": nodes,
        "outputs": outputs
    })
}

fn matrix_input(id: &str, rows: &[&[f64]]) -> Value {
    json!({"id": id, "role": "readout", "unit": "scalar", "value": rows})
}

#[test]
fn the_spectrum_of_a_two_by_two_matches_the_closed_form() {
    let result = run(
        &doc(
            "spectrum-two-by-two",
            vec![matrix_input("m", &[&[2.0, 1.0], &[1.0, 2.0]])],
            vec![json!({
                "id": "s", "op": "atlas.spectrum", "level": "l2",
                "args": [{"port": "x", "input": "m"}],
                "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.spectrum"}}]
            })],
            vec![json!({"id": "o", "node": "s", "port": "v", "quantity": "spectrum",
                        "unit": "scalar", "estimator": "atlas.spectrum"})],
        ),
        "spectrum-2x2",
    )
    .expect("2×2 对称矩阵的谱应当算得出");
    assert_eq!(
        result["outputs"][0]["value"],
        json!([1.0, 3.0]),
        "[[2,1],[1,2]] 的谱是 1 与 3（特征向量 (1,±1)/√2）"
    );
}

#[test]
fn the_gram_spectrum_sums_to_the_element_squares() {
    // Gram = Xᵀ X 的迹 = Σᵢⱼ Xᵢⱼ²；谱之和必须等于它，且升序、非负（X 是 3×3 ⇒ 三个特征值）。
    let x = [[1.0, 0.0, 0.5], [0.0, 2.0, 0.5], [1.0, 1.0, 0.0]];
    let result = run(
        &doc(
            "spectrum-gram",
            vec![matrix_input("x", &[&x[0], &x[1], &x[2]])],
            vec![
                json!({
                    "id": "gram", "op": "atlas.gram", "level": "l2",
                    "args": [{"port": "x", "input": "x"}, {"port": "y", "input": "x"}],
                    "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.gram"}}]
                }),
                json!({
                    "id": "s", "op": "atlas.spectrum", "level": "l2",
                    "args": [{"port": "x", "node": "gram", "output": "v"}],
                    "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.spectrum"}}]
                }),
            ],
            vec![json!({"id": "o", "node": "s", "port": "v", "quantity": "spectrum",
                        "unit": "scalar", "estimator": "atlas.spectrum"})],
        ),
        "spectrum-gram",
    )
    .expect("Gram → 谱 的两节点链应当跑通");
    let spectrum = result["outputs"][0]["value"]
        .as_array()
        .expect("谱是一条轴上的载荷");
    assert_eq!(spectrum.len(), 3, "3 阶 Gram 应有三个特征值");
    let values: Vec<f64> = spectrum.iter().map(|item| item.as_f64().expect("数值")).collect();
    let sum: f64 = values.iter().sum();
    let trace: f64 = x.iter().flatten().map(|item| item * item).sum();
    assert!((sum - trace).abs() < 1e-9, "Σλ={sum} 应等于迹 {trace}");
    assert!(values.windows(2).all(|pair| pair[0] <= pair[1]), "谱必须升序：{values:?}");
}

#[test]
fn an_asymmetric_matrix_is_refused_rather_than_symmetrised() {
    let result = run(
        &doc(
            "spectrum-asymmetric",
            vec![matrix_input("m", &[&[4.0, 1.0, 0.0], &[9.0, 3.0, 1.0], &[0.0, 1.0, 2.0]])],
            vec![json!({
                "id": "s", "op": "atlas.spectrum", "level": "l2",
                "args": [{"port": "x", "input": "m"}],
                "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "atlas.spectrum"}}]
            })],
            vec![json!({"id": "o", "node": "s", "port": "v", "quantity": "spectrum",
                        "unit": "scalar", "estimator": "atlas.spectrum"})],
        ),
        "spectrum-asymmetric",
    );
    let text = match result {
        Ok(value) => panic!("不对称输入本不该算出谱：{value}"),
        Err(text) => text,
    };
    assert!(
        text.contains("不对称"),
        "拒绝要说清是「不对称」，而不是含糊失败或取对称化替身：{text}"
    );
}
