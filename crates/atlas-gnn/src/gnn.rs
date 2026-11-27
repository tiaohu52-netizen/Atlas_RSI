//! 图神经网络表达力与 WL 检验（K 系列 K94 裁决接入）。
//!
//! K94 的裁决是 `schema`：对象是「给定显式层数与度数分布，GNN 的表达力上界（WL 等价）能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 消息传递 GNN 的表达力 ≤ 1-WL 检验（Xu–Leskovec）与度数判别增强是标准结果；**具体图的同构判定未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_GNN_REQUEST, SCHEMA_GNN};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum GnnError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl GnnError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { GnnError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { GnnError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { GnnError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            GnnError::Missing(r) | GnnError::Undetermined(r) | GnnError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.gnn_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GnnRequest {
    /// 规模参数。
    pub n: u32,

    /// 节点数。
    pub nodes: u32,

    /// GNN 层数。
    pub layers: u32,
}

/// 读数（产物 `atlas.gnn/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Gnn {
    /// 产物 schema 标识。
    pub schema: String,
    /// WL 颜色细化轮数上界。
    pub wl_rounds_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// WL 轮数上界 `n−1`：数学定义唯一来源是公式 `gnn_wl_rounds`，生产路径经求值器取值。
pub fn wl_rounds_bound(nodes: u32) -> Result<f64, GnnError> {
    if nodes < 2 {
        return Err(GnnError::undetermined("nodes_invalid: 节点数必须 ≥ 2"));
    }
    eval_scalar("gnn_wl_rounds", &[atlas_formula::Value::Scalar(nodes as f64)])
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, GnnError> {
    atlas_compute::eval_scalar(name, args).map_err(GnnError::from)
}

impl From<atlas_compute::ExecFailure> for GnnError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        GnnError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &GnnRequest) -> Result<(), GnnError> {
    if request.n == 0 {
        return Err(GnnError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_gnn(request: &GnnRequest) -> Result<Gnn, GnnError> {
    validate(request)?;
    let wl = wl_rounds_bound(request.nodes)?;
    let reading = Gnn {
        schema: SCHEMA_GNN.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "gnn_expressivity_wl",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "wl_rounds_bound": "gnn_wl_rounds",
            },
            "note": "显式层数/度数上的表达力界；不构造 GNN",
        }),
        wl_rounds_bound: wl,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn gnn_request_schema() -> &'static str { SCHEMA_GNN_REQUEST }
