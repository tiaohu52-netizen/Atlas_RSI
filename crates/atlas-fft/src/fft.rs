//! 谱方法与 FFT 的误差与代价（K 系列 K35 裁决接入）。
//!
//! K35 的裁决是 `边`：对象是「给定显式函数与维数 `n`，FFT 的 `O(n log n)` 代价、谱方法的
//! 指数收敛率与 aliasing/dealiasing 误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的维数与指数收敛率常数。本模块不读 payload，不加载任何模型，
//! 不执行 FFT。
//!
//! # 诚实边界
//!
//! FFT 乘法次数 `(n/2)log₂n`（Cooley–Tukey）、解析函数的谱方法指数收敛 `O(e^{−cn})`、
//! 2/3 dealiasing 规则与 Gibbs 过冲常数 `≈0.08949`（Wilbraham–Gibbs）是标准结果；
//! **aliasing 误差的具体估计需要模式相互作用分析** ⇒ 未登记。`n < 1` 或 `c ≤ 0` ⇒
//! `undetermined`。与 **K3**（RoPE 频率机理）、**K5**（一般代价）不混。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_FFT, SCHEMA_FFT_REQUEST};

/// Wilbraham–Gibbs 过冲常数 `(1/π)∫₀^π (sin t)/t dt − 1/2`。
pub const GIBBS_OVERSHOOT: f64 = 0.0894898722360836;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum FftError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L2/L3 的函数值。
    NeedsBackend(String),
}

impl FftError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        FftError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        FftError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        FftError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match &self {
            FftError::Missing(reason)
            | FftError::Undetermined(reason)
            | FftError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.fft_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FftRequest {
    /// 维数 `n`。
    pub n: u32,
    /// 谱方法指数率常数 `c`（缺省不报指数收敛率）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rate_constant: Option<f64>,
}

/// 读数（产物 `atlas.fft/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Fft {
    /// 产物 schema 标识。
    pub schema: String,
    /// 维数。
    pub n: u32,
    /// FFT 乘法次数 `(n/2)log₂n`。
    pub fft_flops: f64,
    /// 谱方法指数误差界 `e^{−cn}`（若给 c）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spectral_error_bound: Option<f64>,
    /// 2/3 dealiasing 保留模式数 `(2/3)n`。
    pub dealiasing_modes: f64,
    /// Gibbs 过冲常数。
    pub gibbs_overshoot: f64,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 公共执行切片（`atlas_compute::exec`，设计 §5.2）是闭式算术的唯一实现：
/// 失败如实报 undetermined，不回退手写算式（无影子算式）。本 crate 只把公共失败
/// 接到自己的错误契约上，不再抄一份四分支映射。
fn eval_scalar(name: &str, args: &[atlas_formula::Value]) -> Result<f64, FftError> {
    atlas_compute::eval_scalar(name, args).map_err(FftError::from)
}

impl From<atlas_compute::ExecFailure> for FftError {
    fn from(failure: atlas_compute::ExecFailure) -> Self {
        FftError::Undetermined(failure.reason().to_string())
    }
}

/// FFT 乘法次数 `(n/2)log₂n`：数学定义唯一来源是公式 `fft_flops`，生产路径经求值器取值。
pub fn fft_flops(n: u32) -> Result<f64, FftError> {
    if n < 1 {
        return Err(FftError::undetermined("n_invalid: 维数必须 ≥ 1"));
    }
    eval_scalar("fft_flops", &[atlas_formula::Value::Scalar(n as f64)])
}

/// 谱方法指数误差界 `e^{−cn}`：数学定义唯一来源是公式 `fft_spectral_error`，生产路径经求值器取值。
pub fn spectral_error_bound(n: u32, rate_constant: f64) -> Result<f64, FftError> {
    if n < 1 {
        return Err(FftError::undetermined("n_invalid: 维数必须 ≥ 1"));
    }
    if !(rate_constant > 0.0) || !rate_constant.is_finite() {
        return Err(FftError::undetermined(format!(
            "rate_constant_invalid: c = {rate_constant} 必须为正有限"
        )));
    }
    eval_scalar(
        "fft_spectral_error",
        &[
            atlas_formula::Value::Scalar(n as f64),
            atlas_formula::Value::Scalar(rate_constant),
        ],
    )
}

/// 由请求产出 FFT/谱方法读数。
pub fn evaluate_fft(request: &FftRequest) -> Result<Fft, FftError> {
    let flops = fft_flops(request.n)?;
    let spectral = match request.rate_constant {
        Some(c) => Some(spectral_error_bound(request.n, c)?),
        None => None,
    };
    let dealiasing = eval_scalar(
        "fft_dealiasing_modes",
        &[atlas_formula::Value::Scalar(request.n as f64)],
    )?;
    Ok(Fft {
        schema: SCHEMA_FFT.into(),
        n: request.n,
        fft_flops: flops,
        spectral_error_bound: spectral,
        dealiasing_modes: dealiasing,
        gibbs_overshoot: GIBBS_OVERSHOOT,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fft_spectral_error",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "fft_flops": "fft_flops",
                "spectral_error_bound": "fft_spectral_error",
                "dealiasing_modes": "fft_dealiasing_modes",
            },
            "note": "显式 n/c 上的 FFT 代价与谱方法指数收敛率；不执行 FFT；Gibbs 常数是登记常量回显",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn fft_request_schema() -> &'static str {
    SCHEMA_FFT_REQUEST
}
