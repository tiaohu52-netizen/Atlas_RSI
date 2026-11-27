//! 稀疏矩阵消去法与填充（fill-in）的图理论（K 系列 K13 裁决接入）。
//!
//! K13 的裁决是 `边`：对象是「给定显式稀疏模式（图 `G`），稀疏 Cholesky/LU 的填充、
//! 消去树高度与运算量能否由图的分离器/树宽闭式界定，并比较 AMD / 嵌套剖分排序的优劣」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的网格维度与排序策略声明。本模块不读 safetensors/GGUF payload，
//! 不加载任何模型，不构造真实稀疏矩阵；真实权重稀疏模式 ⇒ `needs_backend`（KA1 只给
//! shape/stride 声明，payload 不读）。
//!
//! # 诚实边界
//!
//! 本模块只登记 **2 维网格**上的嵌套剖分律（George 1973）：fill `O(n² log n)`、
//! 运算 `O(n³)`、朴素消去 `O(n⁴)`、消去树高度 `log₂ n`、树宽 `= n`。这些是**量级项**，
//! **常数未登记**（定理只给量级）。`grid_dim ≠ 2` ⇒ `undetermined(dim_not_supported)`；
//! `n < 2` ⇒ `undetermined`。与 **K5**（稠密/声明图的 FLOPs/字节）不混：本模块是
//! **稀疏结构利用与排序**的图论。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_SPARSEFILL_BOUND, SCHEMA_SPARSEFILL_BOUND_REQUEST};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SparseFillError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1/KA1 的稀疏模式声明。
    NeedsBackend(String),
}

impl SparseFillError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SparseFillError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SparseFillError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SparseFillError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            SparseFillError::Missing(reason)
            | SparseFillError::Undetermined(reason)
            | SparseFillError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.sparsefill_bound_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseFillRequest {
    /// 网格边长 `n`（`n×n` 网格）。
    pub n: u32,
    /// 网格维数（本模块只支持 2）。
    #[serde(default)]
    pub grid_dim: u32,
    /// 排序策略（`nested_dissection` / `amd` / `naive`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ordering: Option<String>,
}

/// 读数（产物 `atlas.sparsefill_bound/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SparseFill {
    /// 产物 schema 标识。
    pub schema: String,
    /// 网格边长。
    pub n: u32,
    /// 网格维数。
    pub grid_dim: u32,
    /// 树宽（2 维网格 = `n`）。
    pub treewidth: u32,
    /// 消去树高度（嵌套剖分深度 `log₂ n`）。
    pub elimination_height: f64,
    /// fill 量级项 `n²·log₂ n`（常数未登记）。
    pub fill_order: f64,
    /// 运算量级项 `n³`。
    pub flops_order: f64,
    /// 朴素消去运算量级项 `n⁴`。
    pub naive_flops_order: f64,
    /// 最大 fill 度下界（= 树宽）。
    pub max_fill_degree_lower_bound: u32,
    /// 排序策略。
    pub ordering: String,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 2 维网格树宽 `= n`（Rose–Tarjan–Lueker）：恒等声明回显，不是闭式公式量。
pub fn grid_treewidth(n: u32) -> u32 {
    n
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, SparseFillError> {
    atlas_compute::eval_scalar(name, args).map_err(SparseFillError::from)
}

impl From<atlas_compute::ExecFailure> for SparseFillError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        SparseFillError::Undetermined(failure.reason().to_string())
    }
}

/// 2 维网格嵌套剖分消去树高度 `log₂ n`（量级项）：数学定义唯一来源是公式 `sparsefill_elimination_height`。
/// `n = 0` 时 `log` 定义域不成立，求值器如实报 undetermined（不取绝对值、不平移）。
pub fn elimination_height(n: u32) -> Result<f64, SparseFillError> {
    eval_scalar("sparsefill_elimination_height", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 2 维网格 fill 量级项 `n²·log₂ n`：数学定义唯一来源是公式 `sparsefill_grid_fill_order`（单一给出，不在此手写乘法）。
pub fn fill_order(n: u32) -> Result<f64, SparseFillError> {
    eval_scalar("sparsefill_grid_fill_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 2 维网格嵌套剖分运算量级项 `n³`：数学定义唯一来源是公式 `sparsefill_grid_flops_order`。
pub fn flops_order(n: u32) -> Result<f64, SparseFillError> {
    eval_scalar("sparsefill_grid_flops_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 2 维网格朴素消去运算量级项 `n⁴`：数学定义唯一来源是公式 `sparsefill_grid_naive_flops_order`。
pub fn naive_flops_order(n: u32) -> Result<f64, SparseFillError> {
    eval_scalar("sparsefill_grid_naive_flops_order", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 最大 fill 度下界（树宽）：任何弦完成的最大团 ≥ 树宽 + 1。恒等声明回显，不是闭式公式量。
pub fn max_fill_degree_lower_bound(treewidth: u32) -> u32 {
    treewidth
}

fn validate(n: u32, grid_dim: u32) -> Result<(), SparseFillError> {
    if n < 2 {
        return Err(SparseFillError::undetermined(format!(
            "n_too_small: n = {n} < 2 ⇒ 网格退化"
        )));
    }
    if grid_dim != 2 {
        return Err(SparseFillError::undetermined(format!(
            "dim_not_supported: 本模块只登记 2 维网格律，收到 grid_dim = {grid_dim}"
        )));
    }
    Ok(())
}

/// 由请求产出稀疏填充分读数。
pub fn evaluate_sparsefill(request: &SparseFillRequest) -> Result<SparseFill, SparseFillError> {
    validate(request.n, request.grid_dim)?;
    let ordering = request
        .ordering
        .clone()
        .unwrap_or_else(|| "nested_dissection".into());
    if !matches!(ordering.as_str(), "nested_dissection" | "amd" | "naive") {
        return Err(SparseFillError::undetermined(format!(
            "unknown_ordering: {:?} 未登记（nested_dissection / amd / naive）",
            ordering
        )));
    }
    let tw = grid_treewidth(request.n);
    Ok(SparseFill {
        schema: SCHEMA_SPARSEFILL_BOUND.into(),
        n: request.n,
        grid_dim: request.grid_dim,
        treewidth: tw,
        elimination_height: elimination_height(request.n)?,
        fill_order: fill_order(request.n)?,
        flops_order: flops_order(request.n)?,
        naive_flops_order: naive_flops_order(request.n)?,
        max_fill_degree_lower_bound: max_fill_degree_lower_bound(tw),
        ordering,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "sparse_elimination_fill",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "elimination_height": "sparsefill_elimination_height",
                "fill_order": "sparsefill_grid_fill_order",
                "flops_order": "sparsefill_grid_flops_order",
                "naive_flops_order": "sparsefill_grid_naive_flops_order",
            },
            "note": "显式网格维度上的嵌套剖分律（量级项，常数未登记）；不构造稀疏矩阵。\
                     treewidth 与 max_fill_degree_lower_bound 是恒等声明回显（= n / = 树宽），不是闭式公式量",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn sparsefill_bound_request_schema() -> &'static str {
    SCHEMA_SPARSEFILL_BOUND_REQUEST
}
