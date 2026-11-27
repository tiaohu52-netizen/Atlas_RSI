//! atlas-sketch —— 随机降维的复杂度（K 系列 K41 裁决的接入）。
//!
//! K41 的裁决是 `边`：对象是「给定显式点数 `n`、失真 `ε`、失败概率 `δ` 与目标秩/过采样，
//! JL 引理的目标维数、随机 SVD 的样本量与失败概率—维数关系能否闭式给出」。本 crate 把裁决落成：
//!
//! - 两份 kind：[`schema::SCHEMA_SKETCH_COMPLEXITY_REQUEST`]（输入端口）与
//!   [`schema::SCHEMA_SKETCH_COMPLEXITY`]（产物）；
//! - 一个 estimator 名：`sketch_complexity`（与 **K12** 的 HMT 概率界、**K2** 的 Eckart–Young
//!   最优性界均不混；建边四条件之 4）；
//! - 一组纯函数（[`sketch::jl_dimension`] / [`sketch::jl_dimension_for_delta`] /
//!   [`sketch::random_svd_samples`]）。
//!
//! # 零模型、零 payload
//!
//! 输入是**显式给定**的 `n`、`ε`、`δ`、目标秩 `k` 与过采样 `p`。本 crate 不读
//! safetensors/GGUF payload，不加载任何模型，不执行任何采样或矩阵分解。
//!
//! # 诚实边界
//!
//! JL 目标维数 `d = ⌈4·ln(n)/(ε²/2 − ε³/3)⌉`（Achlioptas 常数 4）与失败概率—维数关系
//! `d_δ = ⌈4·ln(n/δ)/(ε²/2 − ε³/3)⌉` 是标准 JL 引理；随机 SVD 样本量 `k + p`。
//! `ε ≤ 0` 或 `ε ≥ 1` 或 `n ≤ 1` ⇒ `undetermined`；`δ` 不在 `(0,1)` ⇒ `undetermined`；
//! 缺字段 ⇒ `missing`。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
pub mod sketch;

pub use sketch::{
    evaluate_sketch_complexity, jl_denominator, jl_dimension, jl_dimension_for_delta,
    random_svd_samples, SketchComplexity, SketchComplexityError, SketchComplexityRequest,
    ACHLIOPTAS_NUMERATOR,
};

/// 草图复杂度请求端口的载荷标识。
pub const SCHEMA_SKETCH_COMPLEXITY_REQUEST: &str = "atlas.sketch_complexity_request/1";
/// 草图复杂度读数的 schema 标识。
pub const SCHEMA_SKETCH_COMPLEXITY: &str = "atlas.sketch_complexity/1";

#[cfg(test)]
mod tests;
