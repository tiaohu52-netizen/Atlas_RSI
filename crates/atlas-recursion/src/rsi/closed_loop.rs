//! 端到端闭环 RSI 编排：能力债务盘点 → 虚构模型自适应出题 → 预算窗筛选 →
//! 共进化与逆回归验证 → 公式发现与 C6 债务燃烧 → 配对观测反馈 → P0–P4 认识论分层与阶段证据。
//!
//! 本模块把 `debt`/`proposals`、`specimen_round`、`coevolution`、`discovery`/`jump` 与
//! `improve` 阶段的证据链条真正串成单一可重放闭环，彻底告别各子命令彼此孤立的状态。
//! 权威边界严格保持为 `proposal`（仅实验内冠军演化，不自改源码或外部模型权重）。

mod orchestrator;
mod report;
mod request;

pub use orchestrator::{run_closed_loop, run_closed_loop_observed, run_closed_loop_with_lab};
pub use report::{closed_loop_violations, ClosedLoopRound, RsiClosedLoop};
pub use request::{
    LabDispatchRequest, LabDispatcher, RsiClosedLoopRequest, SCHEMA_RSI_CLOSED_LOOP,
    SCHEMA_RSI_CLOSED_LOOP_REQUEST,
};

#[cfg(test)]
mod tests;
