//! FFT/WHT/NTT 的精确运算计数与舍入增长（K 系列 K40 裁决接入）。
//!
//! K40 的裁决是 `边`：对象是「给定显式长度 `n` 与变换类型，radix-2 FFT 的精确
//! butterfly/乘法/加法计数、WHT 的加法计数、NTT 的模数条件与舍入增长能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的长度 `n`、变换类型、单位舍入 `u` 与 NTT 模数。本模块不读
//! safetensors/GGUF payload，不加载任何模型，不执行任何变换；真实信号 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! radix-2 FFT 的 butterfly 数 `(n/2)·log₂n`、复数乘法数 `(n/2)·log₂n`、复数加法数
//! `n·log₂n` 与舍入增长 `log₂n·u` 是 Cooley–Tukey 标准结果；WHT 为 `n·log₂n` 次加法、
//! 0 次乘法；NTT 要求 `q ≡ 1 (mod 2n)`。`n` 非 2 的幂 ⇒ `undetermined`；未知 transform
//! ⇒ `undetermined`；NTT 模数不满足同余 ⇒ `undetermined`；缺字段 ⇒ `missing`。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::{SCHEMA_FFT_EXACT_COUNT, SCHEMA_FFT_EXACT_COUNT_REQUEST};

/// 支持的变换类型。
pub const TRANSFORMS: [&str; 3] = ["fft", "wht", "ntt"];

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum FftExactCountError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要 L1 payload 侧的真实信号。
    NeedsBackend(String),
}

impl FftExactCountError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        FftExactCountError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        FftExactCountError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        FftExactCountError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            FftExactCountError::Missing(reason)
            | FftExactCountError::Undetermined(reason)
            | FftExactCountError::NeedsBackend(reason) => reason,
        }
    }
}

/// 请求（输入端口 `atlas.fft_exact_count_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FftExactCountRequest {
    /// 变换长度 `n`（必须是 2 的幂）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u32>,
    /// 变换类型：`"fft"` / `"wht"` / `"ntt"`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transform: Option<String>,
    /// 单位舍入 `u`（fft / wht 用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub u: Option<f64>,
    /// NTT 模数 `q`（ntt 用，要求 `q ≡ 1 (mod 2n)`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modulus: Option<u64>,
}

/// 读数（产物 `atlas.fft_exact_count/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FftExactCount {
    /// 产物 schema 标识。
    pub schema: String,
    /// 变换长度。
    pub n: u32,
    /// 变换类型。
    pub transform: String,
    /// `log₂n`。
    pub log2_n: f64,
    /// 精确 butterfly 数 `(n/2)·log₂n`。
    pub butterfly_count: f64,
    /// 复数乘法数。
    pub complex_multiplications: f64,
    /// 复数加法数。
    pub complex_additions: f64,
    /// 舍入增长 `log₂n·u`（NTT 为 0，精确模算术）。
    pub rounding_growth: f64,
    /// NTT 模数（仅 ntt）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modulus: Option<u64>,
    /// `ready` / `missing` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// `n` 是否是 2 的幂（`n > 0` 且二进制只有一个 1）。
pub fn is_power_of_two(n: u32) -> bool {
    n > 0 && (n & (n - 1)) == 0
}

/// `log₂n`（`n` 为 2 的幂时精确）。
pub fn log2_exact(n: u32) -> f64 {
    (n as f64).log2()
}

/// radix-2 FFT 精确 butterfly 数 `(n/2)·log₂n`。
pub fn fft_butterfly_count(n: u32) -> f64 {
    (n as f64 / 2.0) * log2_exact(n)
}

/// radix-2 FFT 复数乘法数 `(n/2)·log₂n`（每个 butterfly 一次旋转因子乘法）。
pub fn fft_complex_multiplications(n: u32) -> f64 {
    fft_butterfly_count(n)
}

/// radix-2 FFT 复数加法数 `n·log₂n`（每个 butterfly 两次加法）。
pub fn fft_complex_additions(n: u32) -> f64 {
    n as f64 * log2_exact(n)
}

/// 单位舍入必须非负有限。
fn validate_u(u: f64) -> Result<(), FftExactCountError> {
    if !u.is_finite() || u < 0.0 {
        return Err(FftExactCountError::undetermined(format!(
            "u_invalid: 单位舍入必须非负有限，收到 {u}"
        )));
    }
    Ok(())
}

/// 由请求产出 FFT/WHT/NTT 精确计数读数。
pub fn evaluate_fft_exact_count(
    request: &FftExactCountRequest,
) -> Result<FftExactCount, FftExactCountError> {
    let n = request
        .n
        .ok_or_else(|| FftExactCountError::missing("n_missing: 未提供变换长度"))?;
    let transform = request
        .transform
        .clone()
        .ok_or_else(|| FftExactCountError::missing("transform_missing: 未提供变换类型"))?;
    if !is_power_of_two(n) {
        return Err(FftExactCountError::undetermined(format!(
            "n_not_power_of_two: n = {n} 不是 2 的幂"
        )));
    }
    let log2_n = log2_exact(n);
    let (butterflies, multiplications, additions, rounding_growth, modulus) =
        match transform.as_str() {
            "fft" => {
                let u = request
                    .u
                    .ok_or_else(|| FftExactCountError::missing("u_missing: 未提供单位舍入"))?;
                validate_u(u)?;
                (
                    fft_butterfly_count(n),
                    fft_complex_multiplications(n),
                    fft_complex_additions(n),
                    log2_n * u,
                    None,
                )
            }
            "wht" => {
                let u = request
                    .u
                    .ok_or_else(|| FftExactCountError::missing("u_missing: 未提供单位舍入"))?;
                validate_u(u)?;
                (
                    fft_butterfly_count(n),
                    0.0,
                    fft_complex_additions(n),
                    log2_n * u,
                    None,
                )
            }
            "ntt" => {
                let modulus = request
                    .modulus
                    .ok_or_else(|| FftExactCountError::missing("modulus_missing: 未提供 NTT 模数"))?;
                let two_n = 2 * n as u64;
                if modulus == 0 || modulus % two_n != 1 {
                    return Err(FftExactCountError::undetermined(format!(
                        "ntt_modulus_invalid: q = {modulus} 不满足 q ≡ 1 (mod 2n = {two_n})"
                    )));
                }
                (
                    fft_butterfly_count(n),
                    fft_complex_multiplications(n),
                    fft_complex_additions(n),
                    0.0,
                    Some(modulus),
                )
            }
            other => {
                return Err(FftExactCountError::undetermined(format!(
                    "unknown_transform: transform {other:?} 未登记（只有 fft / wht / ntt）"
                )));
            }
        };
    Ok(FftExactCount {
        schema: SCHEMA_FFT_EXACT_COUNT.into(),
        n,
        transform,
        log2_n,
        butterfly_count: butterflies,
        complex_multiplications: multiplications,
        complex_additions: additions,
        rounding_growth,
        modulus,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fft_exact_operation_count",
            "source": "declared_inputs",
            "ka_level": "KA0",
            "synthetic_only": true,
            "zero_model": true,
            "note": "显式 n/transform 上的精确运算计数与舍入增长；不执行变换",
        }),
    })
}

/// 请求端口的载荷标识。
pub fn fft_exact_count_request_schema() -> &'static str {
    SCHEMA_FFT_EXACT_COUNT_REQUEST
}
