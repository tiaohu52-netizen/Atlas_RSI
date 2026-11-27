//! 并行与分布式算法的 work-span 与通信复杂度（K 系列 K44 裁决接入）。
//!
//! K44 的裁决是 `边`：对象是「给定显式 work/span/处理器数，并行算法的 work-span 界、加速比与通信量能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本模块不读 safetensors/GGUF payload，不加载任何模型。
//!
//! # 诚实边界
//!
//! Brent 型 work-span `W/p + S`、Amdahl 加速比 `1/(f + (1−f)/p)` 与通信量 `消息数 × 字数` 是标准结果；**具体网络的通信下界依赖拓扑** ⇒ 未登记。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_PARALLEL_REQUEST, SCHEMA_PARALLEL};

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum ParallelError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要后端实测。
    NeedsBackend(String),
}

impl ParallelError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self { ParallelError::Missing(reason.into()) }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self { ParallelError::Undetermined(reason.into()) }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self { ParallelError::NeedsBackend(reason.into()) }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            ParallelError::Missing(r) | ParallelError::Undetermined(r) | ParallelError::NeedsBackend(r) => r,
        }
    }
}

/// 请求（输入端口 `atlas.parallel_request/2`）。
///
/// `/2` 删除了调用方自报的 `undetermined_flag`：状态由输入校验与公式求值派生，
/// 不由调用方声明。未知字段一律拒绝（旧 `/1` 载荷带 flag 会被 serde 拒），
/// 不给同 id 第二份形状。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ParallelRequest {
    /// 规模参数。
    pub n: u32,

    /// 总工作量。
    pub work: f64,

    /// 跨度（关键路径）。
    pub span: f64,

    /// 处理器数。
    pub p: u32,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 串行比例（缺省不报 Amdahl）。
    pub serial_fraction: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 消息数（缺省不报通信量）。
    pub messages: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 每消息字数（缺省不报通信量）。
    pub words: Option<f64>,
}

/// 读数（产物 `atlas.parallel/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Parallel {
    /// 产物 schema 标识。
    pub schema: String,
    /// work-span 总时间。
    pub work_span_time: f64,

    /// 相对串行的加速比。
    pub speedup: f64,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// Amdahl 加速比（若给串行比例）。
    pub amdahl_speedup: Option<f64>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    /// 通信量（若给消息数与字数）。
    pub communication_volume: Option<f64>,

    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
/// work-span 总时间 `W/p + S`：数学定义唯一来源是公式 `parallel_work_span`，生产路径经求值器取值。
pub fn work_span_time(work: f64, span: f64, p: u32) -> Result<f64, ParallelError> {
    if !(work >= 0.0) || !work.is_finite() || !(span >= 0.0) || !span.is_finite() {
        return Err(ParallelError::undetermined("work_span_invalid: work/span 必须非负有限"));
    }
    if p == 0 {
        return Err(ParallelError::undetermined("p_zero: 处理器数必须 ≥ 1"));
    }
    eval_scalar(
        "parallel_work_span",
        &[
            atlas_formula::Value::Scalar(work),
            atlas_formula::Value::Scalar(span),
            atlas_formula::Value::Scalar(p as f64),
        ],
    )
}

/// Amdahl 加速比 `1/(f + (1−f)/p)`：数学定义唯一来源是公式 `parallel_amdahl`。
pub fn amdahl_speedup(serial_fraction: f64, p: u32) -> Result<f64, ParallelError> {
    if !(0.0..=1.0).contains(&serial_fraction) || !serial_fraction.is_finite() {
        return Err(ParallelError::undetermined("f_invalid: 串行比例必须在 [0,1]"));
    }
    if p == 0 {
        return Err(ParallelError::undetermined("p_zero: 处理器数必须 ≥ 1"));
    }
    eval_scalar(
        "parallel_amdahl",
        &[
            atlas_formula::Value::Scalar(serial_fraction),
            atlas_formula::Value::Scalar(p as f64),
        ],
    )
}

/// 通信量 `消息数 × 每消息字数`：数学定义唯一来源是公式 `parallel_communication`。
pub fn communication_volume(messages: f64, words: f64) -> Result<f64, ParallelError> {
    if !(messages >= 0.0) || !(words >= 0.0) || !messages.is_finite() || !words.is_finite() {
        return Err(ParallelError::undetermined("communication_invalid: 消息数/字数必须非负有限"));
    }
    eval_scalar(
        "parallel_communication",
        &[
            atlas_formula::Value::Scalar(messages),
            atlas_formula::Value::Scalar(words),
        ],
    )
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, ParallelError> {
    atlas_compute::eval_scalar(name, args).map_err(ParallelError::from)
}

impl From<atlas_compute::ExecFailure> for ParallelError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        ParallelError::Undetermined(failure.reason().to_string())
    }
}
fn validate(request: &ParallelRequest) -> Result<(), ParallelError> {
    if request.n == 0 {
        return Err(ParallelError::undetermined("n_zero: 规模必须 ≥ 1"));
    }
    Ok(())
}

/// 由请求产出读数。
pub fn evaluate_parallel(request: &ParallelRequest) -> Result<Parallel, ParallelError> {
    validate(request)?;
    let time = work_span_time(request.work, request.span, request.p)?;
    // 加速比 `W/T` 也是闭式：唯一实现是公式 `parallel_speedup`。
    // T = 0（work = span = 0）时比值没有定义，公式如实报错 ⇒ undetermined，不再产出 NaN 读数。
    let speedup = eval_scalar(
        "parallel_speedup",
        &[
            atlas_formula::Value::Scalar(request.work),
            atlas_formula::Value::Scalar(time),
        ],
    )?;
    let amdahl = match request.serial_fraction {
        Some(f) => Some(amdahl_speedup(f, request.p)?),
        None => None,
    };
    let comm = match (request.messages, request.words) {
        (Some(m), Some(w)) => Some(communication_volume(m, w)?),
        _ => None,
    };
    let reading = Parallel {
        schema: SCHEMA_PARALLEL.into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "work_span_and_communication",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "work_span_time": "parallel_work_span",
                "speedup": "parallel_speedup",
                "amdahl_speedup": "parallel_amdahl",
                "communication_volume": "parallel_communication",
            },
            "note": "显式 work/span/p/通信参数上的并行界；不执行并行算法",
        }),
        work_span_time: time,
        speedup,
        amdahl_speedup: amdahl,
        communication_volume: comm,
    };
    Ok(reading)
}

/// 请求端口的载荷标识。
pub fn parallel_request_schema() -> &'static str { SCHEMA_PARALLEL_REQUEST }
