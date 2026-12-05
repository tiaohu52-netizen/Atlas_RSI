//! 跨参数规模的统计公式发现。
//!
//! 对象是声明族生成的显式矩阵及其真实谱/矩/量化误差，不是外部 LLM 能力曲线。
//! calibration 拟合、dev 选式、sealed 大尺度与独立种子裁决严格分开；常数零模型
//! 在 sealed 上未被击败时，不签发尺度公式。这里的 emergence 指统计规律随规模表达，
//! 不指能力相变，也不外推为普遍定律。

mod contract;
mod fitting;
mod matrix;
mod observation;
mod report;
mod spectrum;

pub use contract::*;
pub use matrix::*;
pub use report::*;

