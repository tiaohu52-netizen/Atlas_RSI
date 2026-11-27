//! T1-09：compute 侧的一阶传播必须逐对使用声明的相关性。
//!
//! 这个图故意让同一个来源 `x` 出现两次，再引入 `y`：
//! `b = x + x + y`。同一节点里的 `x~x` 对是 ρ=1，必须计入交叉项；`x~y` 对
//! 没有任何声明时**不得**按 0 处理，否则方差会静默变成 `2²σx² + σy²`。
//!
//! 手算（σx = σy = 1）：
//! - 缺 ρ(x,y)：拒绝给标准差，输出 `undetermined`；
//! - ρ(x,y) = 0：`Var = 1+1+1 + 2·1·1·1 = 5` ⇒ `sd = √5`；
//! - ρ(x,y) = 0.5：`Var = 5 + 2·1·1·0.5 + 2·1·1·0.5 = 7` ⇒ `sd = √7`；
//! - 显式 `correlation_assumption = independent`：同 ρ=0，`sd = √5`。

use atlas_compute::{evaluate_with_values, Computation, Uncertainty};
use serde_json::{json, Value};

fn shared_source_computation(meta: Value) -> Computation {
    serde_json::from_value(json!({
      "schema": "atlas.computation/2",
      "id": "correlation-t1-09",
      "inputs": [
        {
          "id": "x", "role": "artifact", "unit": "scalar", "value": 2.0,
          "uncertainty": {"kind": "sd", "value": 1.0, "unit": "scalar", "n": 10, "method": "test"}
        },
        {
          "id": "y", "role": "artifact", "unit": "scalar", "value": 3.0,
          "uncertainty": {"kind": "sd", "value": 1.0, "unit": "scalar", "n": 10, "method": "test"}
        }
      ],
      "nodes": [
        {
          "id": "b", "op": "atlas.add", "level": "l2",
          "args": [
            {"port": "x", "input": "x"},
            {"port": "x", "input": "x"},
            {"port": "y", "input": "y"}
          ],
          "outputs": [{"name": "v", "identity": {"unit": "scalar", "estimator": "e"}}]
        }
      ],
      "outputs": [{"id": "out", "node": "b", "port": "v", "quantity": "derived"}],
      "meta": meta
    }))
    .unwrap()
}

fn output_of(computation: &Computation) -> atlas_compute::OutputResult {
    let evaluation = evaluate_with_values(computation).unwrap();
    evaluation.result.outputs[0].clone()
}

fn sd_of(output: &atlas_compute::OutputResult) -> Option<f64> {
    match output.uncertainty.as_ref()? {
        Uncertainty::Sd { value, .. } => Some(*value),
        _ => None,
    }
}

#[test]
fn shared_source_with_undeclared_covariance_is_undetermined() {
    let output = output_of(&shared_source_computation(json!({})));
    assert_eq!(output.value, Some(json!(7.0)), "算术本身仍然成立");
    assert!(
        sd_of(&output).is_none(),
        "缺 ρ(x,y) 时不得静默按独立给出 sd：{:?}",
        output.uncertainty
    );
    let reason = output
        .meta
        .get("uncertainty_missing_reason")
        .and_then(Value::as_str)
        .unwrap_or_default();
    assert!(
        reason.contains("correlation_pair_missing"),
        "必须点名缺的是哪一对，而不是笼统说缺假设：{reason}"
    );
    assert!(reason.contains('x') && reason.contains('y'), "{reason}");
}

#[test]
fn declared_covariance_enters_the_shared_source_variance() {
    let output = output_of(&shared_source_computation(json!({
        "caliber": {"extra": {"correlations": [
            {"left": "x", "right": "y", "coefficient": 0.5}
        ]}}
    })));
    assert_eq!(output.value, Some(json!(7.0)));
    let sd = sd_of(&output).expect("声明了 ρ 就必须给出 sd");
    assert!((sd - 7.0_f64.sqrt()).abs() < 1e-12, "{sd}");
}

#[test]
fn declared_zero_covariance_matches_the_hand_value() {
    let output = output_of(&shared_source_computation(json!({
        "caliber": {"extra": {"correlations": [
            {"left": "x", "right": "y", "coefficient": 0.0}
        ]}}
    })));
    let sd = sd_of(&output).expect("声明了 ρ=0 就必须给出 sd");
    assert!((sd - 5.0_f64.sqrt()).abs() < 1e-12, "{sd}");
}

#[test]
fn explicit_independence_matches_declared_zero_covariance() {
    let output = output_of(&shared_source_computation(json!({
        "caliber": {"extra": {"correlation_assumption": "independent"}}
    })));
    let sd = sd_of(&output).expect("显式独立声明必须给出 sd");
    assert!((sd - 5.0_f64.sqrt()).abs() < 1e-12, "{sd}");
}
