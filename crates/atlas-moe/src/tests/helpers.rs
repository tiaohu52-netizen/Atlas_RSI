//! 测试夹具：构造请求体与独立取值的 oracle。
//!
//! 这里的取值路径**不复用被测实现的任何中间量**，所以能当独立手算用。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::moe::*;
pub(super) fn request(body: serde_json::Value) -> MoeRequest {
    serde_json::from_value(body).expect("deserialize request")
}

/// `T=8, E=4, k=2`，负载 `(6,4,4,2)`（kernel.md §8 的对照场景）。
pub(super) fn loads_request() -> MoeRequest {
    request(json!({
        "loads": [6.0, 4.0, 4.0, 2.0],
        "n_experts": 4,
        "n_tokens": 8,
        "top_k": 2,
        "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real",
        "load_weighting": "count"
    }))
}

/// 独立取标量：不复用被测实现的任何中间量。
pub(super) fn eval_scalar_independent(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}
