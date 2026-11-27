//! 内存管理与分配器碎片界（K 系列 K61 裁决接入）。
//!
//! K61 的裁决是 `边`：对象是「给定显式块大小分布与分配序列，分配器的碎片界与失败概率能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 最坏情况碎片 `≤ (max/min − 1)·堆大小`（伙伴系统型）与首次适配的渐近碎片率是标准结果；**具体分配器的常数依赖实现** ⇒ 未登记。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_ALLOCATOR_REQUEST, SCHEMA_ALLOCATOR};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum AllocatorError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl AllocatorError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { AllocatorError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { AllocatorError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { AllocatorError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            AllocatorError::Missing(r) | AllocatorError::Undetermined(r) | AllocatorError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.allocator_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AllocatorRequest {
    /// 规模参数。
    pub n: u32,

    /// 最大块大小。
    pub max_block: f64,

    /// 最小块大小。
    pub min_block: f64,

    /// 堆大小。
    pub heap: f64,
}

/// 读数（产物 `atlas.allocator/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Allocator {
    /// 产物 schema 标识。
    pub schema: String,
    /// 外部碎片界。
    pub fragmentation_bound: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 外部碎片界 `(max/min − 1)·heap`：数学定义唯一来源是公式 `allocator_fragmentation`，生产路径经求值器取值。
pub fn fragmentation_bound(max_block: f64, min_block: f64, heap: f64) -> Result<f64, AllocatorError> {
    if !(min_block > 0.0) || !max_block.is_finite() || !heap.is_finite() {
        return Err(AllocatorError::undetermined("block_invalid: 块大小必须为正有限"));
    }
    eval_scalar(
        "allocator_fragmentation",
        &[
            atlas_formula::Value::Scalar(max_block),
            atlas_formula::Value::Scalar(min_block),
            atlas_formula::Value::Scalar(heap),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, AllocatorError> {
    atlas_compute::eval_scalar(name, args).map_err(AllocatorError::from)
}

impl From<atlas_compute::ExecFailure> for AllocatorError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        AllocatorError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &AllocatorRequest) -> Result<(), AllocatorError> {
    if request.n == 0 {
        return Err(AllocatorError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_allocator(request: &AllocatorRequest) -> Result<Allocator, AllocatorError> {
    validate(request)?;
    let reading = Allocator {
        schema: SCHEMA_ALLOCATOR.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "allocator_fragmentation",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "fragmentation_bound": "allocator_fragmentation",
            },
            "note": "显式块大小上的碎片界；不执行分配",
        }),
        fragmentation_bound: fragmentation_bound(request.max_block, request.min_block, request.heap)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn allocator_request_schema() -> &'static str { SCHEMA_ALLOCATOR_REQUEST }
