//! atlas-capcurve —— 压缩档曲线回归器。
//!
//! 解决一个具体的数学问题：**把「量化档位 → 损失增量」拟合成一条单调曲线，
//! 并明确回答目标档位的读数是内插、外推还是不足。**
//!
//! 输入是 `atlas.capcurve_points/1`：若干 `(bits_per_weight, delta_nll_per_token)`
//! 点；输出是 `atlas.capcurve_fit/1`：族、系数、R²、LOO 误差、单调违例数，
//! 以及目标点的预测与状态。另带一个纯文本入口 [`extract_eval_log`]，
//! 把 llama.cpp `kl_divergence` 的逐 chunk 表变成同样口径的点。
//!
//! 边界：
//! - 不做测量、不读权重、不提作业；曲线只来自调用方给的数字；
//! - 参数字典由调用方声明（`linear` / `log_linear` / `isotonic`），
//!   代码里没有「某个模型该用哪条曲线」的名单；
//! - 外推不装成插值：目标超出观测区间一律标 `extrapolated` 并给出距离；
//! - 点数不足（去重后 < 3）标 `insufficient`，不给出目标预测。
//!
//! # 为什么独立成 crate
//!
//! 现有 crate 里没有「压缩档曲线的单调回归」：`atlas-capability-ledger` 只存
//! 单条事实与跨条目算术，`atlas-prescribe` 的投影/判定解决的是算子选择，
//! 都不做「按 bpw 单调化 + 留一误差 + 外推标记」。本 crate 只依赖
//! serde/serde_json/schemars/thiserror，不触发任何其他 crate 的改动。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod curve;
mod log;
pub mod scaling;

pub use curve::fit;
pub use log::extract_eval_log;
pub use scaling::estimate as estimate_scaling;
pub use schema::*;

/// 曲线组件错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum CurveError {
    /// 产物声明的 schema 不是本组件支持的版本。
    #[error("schema 应为 {expected}，得到 {got}")]
    UnknownSchema {
        /// 期望的 schema 标识。
        expected: &'static str,
        /// 实际读到的标识。
        got: String,
    },
    /// 点集为空。
    #[error("点集为空：没有 (bpw, delta) 点就无法拟合")]
    EmptyPoints,
    /// 数值字段非有限（NaN / Inf）。
    #[error("第 {index} 个点的 {field} 非有限：{value}")]
    NonFinite {
        /// 点下标。
        index: usize,
        /// 字段名。
        field: &'static str,
        /// 实际数值。
        value: f64,
    },
    /// bits-per-weight 必须为正。
    #[error("第 {index} 个点的 bits_per_weight 必须为正，得到 {value}")]
    NonPositiveBpw {
        /// 点下标。
        index: usize,
        /// 实际数值。
        value: f64,
    },
    /// 目标 bpw 非有限。
    #[error("target_bpw 非有限：{0}")]
    NonFiniteTarget(f64),
    /// 日志里没有逐 chunk 表。
    #[error("eval 日志没有逐 chunk 表：{0}")]
    MissingChunkTable(String),
    /// 逐 chunk 行无法解析。
    #[error("eval 日志第 {line} 行无法解析：{detail}")]
    MalformedChunkRow {
        /// 行号（从 1 开始）。
        line: usize,
        /// 解析器给出的原因。
        detail: String,
    },
}
