//! atlas-routestat —— 路由稳定性度量。
//!
//! 解决一个具体的数学问题：**给定每层专家使用直方图（或只有摘要），
//! 给出该层的使用熵、有效专家数、死专家比例、负载变异系数，
//! 以及两个 run 之间同一层的 Jensen–Shannon 散度。**
//!
//! 口径全部是信息论/统计量，不含阈值判断：
//! - `H = -Σ p ln p`（nat），`H_norm = H / ln E`；
//! - 有效专家数 `N_eff = exp(H)`（使用分布 perplexity）；
//! - 负载 CV `= SD(p) / mean(p) = sqrt(max(E·Σp² - 1, 0))`；生产口径是已登记的
//!   `moe_load_cv_clamped`（`crates/atlas-formula/formulas/moe.atlas`）。严格式
//!   `moe_load_cv` 无 clamp，均衡负载的舍入负 radicand 会让求值器的 `sqrt` 直接
//!   报错——本 crate 不是它的生产方（见 [`LOAD_CV_FORMULA`]）；
//! - 两分布 `JS = ½ Σ p ln(p/m) + ½ Σ q ln(q/m)`，`m=(p+q)/2`。
//!
//! 每层读数经 `atlas_compute` 公共执行切片按登记公式求值，逐量绑定见
//! [`provenance`]；失败以 NaN 传播或具名失败，不折成数字。
//!
//! 「是否漂移」必须由调用方声明阈值（`threshold`）；没声明就是
//! `undetermined`，组件不发明阈值、不按经验值下结论。
//!
//! # 为什么独立成 crate
//!
//! 现有 `atlas-prescribe` 的 n-gram 路由是「为什么能泛化」的机制解释，
//! `atlas-envelope` 的敏感度只比较声明过的结论标签；没有 crate 负责
//! 「专家负载分布本身的稳定性」。本 crate 只做只读统计，输入既可来自
//! 后端导出的直方图，也可只有摘要，因此不需要任何 crate 改动。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod metrics;

pub use metrics::{
    compare, evaluate_report, js_divergence, provenance, report, LOAD_CV_FORMULA,
};
pub use schema::*;

/// 路由统计错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum RouteError {
    /// 产物 schema 版本不匹配。
    #[error("schema 应为 {expected}，得到 {got}")]
    UnknownSchema {
        /// 期望标识。
        expected: &'static str,
        /// 实际标识。
        got: String,
    },
    /// 快照没有任何层。
    #[error("快照没有层")]
    EmptySnapshot,
    /// 同一 run 里层号重复。
    #[error("层号重复：{layer}")]
    DuplicateLayer {
        /// 重复的层号。
        layer: u32,
    },
    /// 直方图长度与 `n_experts` 不一致。
    #[error("层 {layer} 的直方图长度 {len} 与 n_experts {n_experts} 不一致")]
    HistogramLength {
        /// 层号。
        layer: u32,
        /// 直方图长度。
        len: usize,
        /// 声明的专家数。
        n_experts: usize,
    },
    /// 直方图含负值。
    #[error("层 {layer} 的专家使用量含负值：{value}")]
    NegativeUsage {
        /// 层号。
        layer: u32,
        /// 负值。
        value: f64,
    },
    /// 直方图非有限。
    #[error("层 {layer} 的专家使用量非有限：{value}")]
    NonFiniteUsage {
        /// 层号。
        layer: u32,
        /// 数值。
        value: f64,
    },
    /// 直方图权重和为零，无法归一化。
    #[error("层 {layer} 的专家使用量总和为 0，无法归一化")]
    ZeroUsage {
        /// 层号。
        layer: u32,
    },
    /// 摘要里的归一化熵越界。
    #[error("层 {layer} 的 usage_entropy_norm 越界：{value}")]
    EntropyNormOutOfRange {
        /// 层号。
        layer: u32,
        /// 数值。
        value: f64,
    },
    /// 摘要里的死专家数超过专家数。
    #[error("层 {layer} 的 dead_experts {dead} 超过 n_experts {n_experts}")]
    DeadExpertsOutOfRange {
        /// 层号。
        layer: u32,
        /// 死专家数。
        dead: usize,
        /// 专家数。
        n_experts: usize,
    },
    /// 两个分布长度不一致。
    #[error("JS 散度要求两个分布等长：{left} vs {right}")]
    JsLengthMismatch {
        /// 左侧长度。
        left: usize,
        /// 右侧长度。
        right: usize,
    },
    /// 声明的漂移阈值非法。
    #[error("threshold 非法：{0}")]
    InvalidThreshold(f64),
    /// 独立传入的分布非法（负值 / 非有限 / 总和为 0）。
    #[error("分布非法：{0}")]
    InvalidDistribution(String),
    /// 公式求值失败（未登记 / 载荷不合约 / 读数非有限）；失败不折成数字。
    #[error("公式 {formula} 求值失败：{reason}")]
    FormulaFailure {
        /// 公式 id。
        formula: String,
        /// 求值器给出的具名原因。
        reason: String,
    },
    /// 专家数必须为正。
    #[error("层 {layer} 的 n_experts 必须为正")]
    ZeroExperts {
        /// 层号。
        layer: u32,
    },
}
