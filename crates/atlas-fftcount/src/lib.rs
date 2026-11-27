//! atlas-fftcount —— FFT/WHT/NTT 的精确运算计数与舍入增长（K 系列 K40 裁决的接入）。
//!
//! K40 的裁决是 `边`：对象是「给定显式长度 `n` 与变换类型，radix-2 FFT 的精确
//! butterfly/乘法/加法计数、WHT 的加法计数、NTT 的模数条件与舍入增长能否闭式给出」。
//! 本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_FFT_EXACT_COUNT_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_FFT_EXACT_COUNT`]（产物）；
//! - 一个 estimator 名：`fft_exact_operation_count`（与 **K35** 的 FFT 渐近代价/谱方法
//!   误差、**K5** 的一般算子代价均不混；建边四条件之 4）；
//! - 一组纯函数（[`fftcount::fft_butterfly_count`] / [`fftcount::fft_complex_multiplications`] /
//!   [`fftcount::fft_complex_additions`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的长度 `n`、变换类型、单位舍入 `u` 与 NTT 模数。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行任何变换；真实信号 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! radix-2 FFT 的 butterfly 数 `(n/2)·log₂n`、复数乘法数 `(n/2)·log₂n`、复数加法数
//! `n·log₂n` 与舍入增长 `log₂n·u` 是 Cooley–Tukey 标准结果；WHT 为 `n·log₂n` 次加法、
//! 0 次乘法；NTT 要求 `q ≡ 1 (mod 2n)`。`n` 非 2 的幂 ⇒ `undetermined`；未知 transform
//! ⇒ `undetermined`；NTT 模数不满足同余 ⇒ `undetermined`；缺字段 ⇒ `missing`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod fftcount;
pub mod schema;

pub use fftcount::{
    evaluate_fft_exact_count, fft_butterfly_count, fft_complex_additions,
    fft_complex_multiplications, is_power_of_two, log2_exact, FftExactCount, FftExactCountError,
    FftExactCountRequest, TRANSFORMS,
};

/// FFT 精确计数请求端口的载荷标识。
pub const SCHEMA_FFT_EXACT_COUNT_REQUEST: &str = "atlas.fft_exact_count_request/1";
/// FFT 精确计数读数的 schema 标识。
pub const SCHEMA_FFT_EXACT_COUNT: &str = "atlas.fft_exact_count/1";

#[cfg(test)]
mod tests;
