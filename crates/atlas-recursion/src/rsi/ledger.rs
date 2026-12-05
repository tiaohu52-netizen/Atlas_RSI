//! 记录 RSI 逐轮结果并计算报告中的 C1、C4 和 C5。
//!
//! C1 检查是否有接受的轮次提高封存成绩。C4 比较预设的随机和贪心策略，
//! 给两者相同提案数量。贪心预评分的计算量需另看。C5 比较逐轮增益及其趋势。
//! 报告内嵌实验请求和固定的数据，由 `rsi_report_violations` 复算。

mod chain;
mod criteria;
mod meta_utility;
mod report;
mod request;

pub use chain::{
    compute_convergence, run_chain, rsi_chain_violations, RsiChain, RsiChainLink, RsiConvergence,
};
pub use criteria::{RsiC1, RsiC4, RsiC5};
pub use meta_utility::{
    compute_meta_utility, meta_utility_violations, RsiMetaUtility, SCHEMA_RSI_META_UTILITY,
};
pub use report::{rsi_report_violations, run_rsi, RsiReport, SCHEMA_RSI_REPORT};
pub use request::{RsiRequest, SCHEMA_RSI_REQUEST};
