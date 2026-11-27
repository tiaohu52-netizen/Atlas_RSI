//! 初始化方案的谱条件与信号传播（K 系列 K73 裁决接入）。
//!
//! K73 的裁决是 `schema`：对象是「给定显式权重方差与深度，初始化的谱条件与信号传播能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Xavier/He 初始化的方差条件 `Var = 2/(fan_in+fan_out)` 与深度方向信号传播是标准结果；**具体架构的临界点未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_INIT_REQUEST, SCHEMA_INIT};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum InitError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl InitError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { InitError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { InitError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { InitError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            InitError::Missing(r) | InitError::Undetermined(r) | InitError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.init_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct InitRequest {
    /// 规模参数。
    pub n: u32,

    /// 输入维数。
    pub fan_in: u32,

    /// 输出维数。
    pub fan_out: u32,
}

/// 读数（产物 `atlas.init/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Init {
    /// 产物 schema 标识。
    pub schema: String,
    /// Xavier 方差。
    pub xavier_variance: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// Xavier 方差 `2/(fan_in+fan_out)`：数学定义唯一来源是公式 `init_xavier_variance`，生产路径经求值器取值。
pub fn xavier_variance(fan_in: u32, fan_out: u32) -> Result<f64, InitError> {
    if fan_in == 0 || fan_out == 0 {
        return Err(InitError::undetermined("fan_invalid: fan_in/fan_out 必须 ≥ 1"));
    }
    eval_scalar(
        "init_xavier_variance",
        &[
            atlas_formula::Value::Scalar(fan_in as f64),
            atlas_formula::Value::Scalar(fan_out as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, InitError> {
    atlas_compute::eval_scalar(name, args).map_err(InitError::from)
}

impl From<atlas_compute::ExecFailure> for InitError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        InitError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &InitRequest) -> Result<(), InitError> {
    if request.n == 0 {
        return Err(InitError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_init(request: &InitRequest) -> Result<Init, InitError> {
    validate(request)?;
    let reading = Init {
        schema: SCHEMA_INIT.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "initialization_spectrum",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "xavier_variance": "init_xavier_variance",
            },
            "note": "显式 fan_in/fan_out 上的方差条件；不构造权重",
        }),
        xavier_variance: xavier_variance(request.fan_in, request.fan_out)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn init_request_schema() -> &'static str { SCHEMA_INIT_REQUEST }
