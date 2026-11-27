//! 并发与数据竞争检测（K 系列 K64 裁决接入）。
//!
//! K64 的裁决是 `边`：对象是「给定显式 happens-before 图与访问事件，数据竞争的判定与检测复杂度能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! 数据竞争判定的 `O(事件数·锁集数)` 与 happens-before 的传递闭包是标准结果；**lockset 分析的高误报率未登记**。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_RACE_REQUEST, SCHEMA_RACE};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RaceError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl RaceError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { RaceError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { RaceError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { RaceError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            RaceError::Missing(r) | RaceError::Undetermined(r) | RaceError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.race_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct RaceRequest {
    /// 规模参数。
    pub n: u32,

    /// 访问事件数。
    pub events: u32,

    /// 锁集数。
    pub locks: u32,
}

/// 读数（产物 `atlas.race/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Race {
    /// 产物 schema 标识。
    pub schema: String,
    /// 竞争检测复杂度（leading 阶）。
    pub detection_complexity: f64,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// 竞争检测复杂度 `事件数·锁集数`：数学定义唯一来源是公式 `race_detection_complexity`，生产路径经求值器取值。
pub fn detection_complexity(events: u32, locks: u32) -> Result<f64, RaceError> {
    eval_scalar(
        "race_detection_complexity",
        &[
            atlas_formula::Value::Scalar(events as f64),
            atlas_formula::Value::Scalar(locks as f64),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, RaceError> {
    atlas_compute::eval_scalar(name, args).map_err(RaceError::from)
}

impl From<atlas_compute::ExecFailure> for RaceError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        RaceError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &RaceRequest) -> Result<(), RaceError> {
    if request.n == 0 {
        return Err(RaceError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_race(request: &RaceRequest) -> Result<Race, RaceError> {
    validate(request)?;
    let reading = Race {
        schema: SCHEMA_RACE.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "happens_before_and_race",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "detection_complexity": "race_detection_complexity",
            },
            "note": "显式事件/锁集上的竞争判定复杂度；不执行检测",
        }),
        detection_complexity: detection_complexity(request.events, request.locks)?,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn race_request_schema() -> &'static str { SCHEMA_RACE_REQUEST }
