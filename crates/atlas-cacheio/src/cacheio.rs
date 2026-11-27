//! 缓存无关算法的 I/O 计数（K 系列 K45 裁决接入）。
//!
//! K45 的裁决是 `边`：对象是「给定显式问题规模与内存/块参数，缓存无关算法的 I/O 次数能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 缓存无关矩阵乘法的 I/O 界 `O(n³/(M^{1/2}B))`（Hong–Kung 型）与扫描的 `O(N/B)` 是标准结果；**精确常数依赖布局** ⇒ 只登记 leading 阶。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_CACHEIO_REQUEST, SCHEMA_CACHEIO};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum CacheIoError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl CacheIoError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { CacheIoError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { CacheIoError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { CacheIoError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            CacheIoError::Missing(r) | CacheIoError::Undetermined(r) | CacheIoError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.cacheio_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CacheIoRequest {
    /// 规模参数。
    pub n: u32,

    ///  fast内存元素数。
    pub m: f64,

    /// 块大小（元素）。
    pub b: f64,
}

/// 读数（产物 `atlas.cacheio/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CacheIo {
    /// 产物 schema 标识。
    pub schema: String,
    /// 矩阵乘法 I/O 界（leading 阶）。
    pub matmul_io: f64,

    /// 扫描 I/O 次数。
    pub scan_io: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 缓存无关矩阵乘法 I/O 界 `n³/(√M·B)`：数学定义唯一来源是公式 `cacheio_matmul`，生产路径经求值器取值。
pub fn matmul_io(n: u32, m: f64, b: f64) -> Result<f64, CacheIoError> {
    if !(m > 0.0) || !m.is_finite() || !(b > 0.0) || !b.is_finite() {
        return Err(CacheIoError::undetermined("memory_invalid: M 与 B 必须为正有限"));
    }
    eval_scalar(
        "cacheio_matmul",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(m),
            atlas_formula::Value::Scalar(b),
        ],
    )
}

/// 扫描 I/O 次数 `N/B`：数学定义唯一来源是公式 `cacheio_scan`，生产路径经求值器取值。
pub fn scan_io(n: u32, b: f64) -> Result<f64, CacheIoError> {
    if !(b > 0.0) || !b.is_finite() {
        return Err(CacheIoError::undetermined("b_invalid: 块大小必须为正有限"));
    }
    eval_scalar(
        "cacheio_scan",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(b),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, CacheIoError> {
    atlas_compute::eval_scalar(name, args).map_err(CacheIoError::from)
}

impl From<atlas_compute::ExecFailure> for CacheIoError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        CacheIoError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &CacheIoRequest) -> Result<(), CacheIoError> {
    if request.n == 0 {
        return Err(CacheIoError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_cacheio(request: &CacheIoRequest) -> Result<CacheIo, CacheIoError> {
    validate(request)?;
    let matmul = matmul_io(request.n, request.m, request.b)?;
    let scan = scan_io(request.n, request.b)?;
    let reading = CacheIo {
        schema: SCHEMA_CACHEIO.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "cache_oblivious_io_count",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "matmul_io": "cacheio_matmul",
                "scan_io": "cacheio_scan",
            },
            "note": "显式 n/M/B 上的 I/O 计数；不执行算法",
        }),
        matmul_io: matmul,
        scan_io: scan,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn cacheio_request_schema() -> &'static str { SCHEMA_CACHEIO_REQUEST }
