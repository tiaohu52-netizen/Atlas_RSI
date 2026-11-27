//! atlas-fft —— 谱方法与 FFT 的误差与代价（K 系列 K35 裁决的接入）。
//!
//! K35 的裁决是 `边`：对象是「给定显式函数与维数 n，FFT 的 O(n log n) 代价、谱方法的指数收敛率与 aliasing/dealiasing 误差能否闭式给出」。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的声明。本 crate 不读 safetensors/GGUF payload，不加载任何模型；
//! 真实模型对象 ⇒ `needs_backend`。
//!
//! # 诚实边界
//!
//! FFT 乘法次数 (n/2)log₂n、解析函数的谱方法指数收敛 O(e^{−cn})、2/3 dealiasing 规则与 Gibbs 过冲常数 ≈0.08949 是标准结果；aliasing 误差的具体估计需要模式相互作用分析 ⇒ 未登记。n<1 或 c≤0 ⇒ undetermined。与 K3、K5 不混。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod fft;
pub mod schema;

pub use fft::{
    evaluate_fft, fft_flops, spectral_error_bound, Fft, FftError, FftRequest,
    GIBBS_OVERSHOOT,

};

/// 请求端口的载荷标识。
pub const SCHEMA_FFT_REQUEST: &str = "atlas.fft_request/1";
/// 读数的 schema 标识。
pub const SCHEMA_FFT: &str = "atlas.fft/1";

#[cfg(test)]
mod tests;
