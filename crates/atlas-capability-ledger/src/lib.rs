//! atlas-capability-ledger —— 能力账本。
//!
//! 一句话：让「哪一层在承重、压到什么程度、证据多硬」变成**可查询对象**。
//! 它把散落在 `m1_anchor.json`、逐模块 JSONL、`llama-perplexity` eval 日志里的
//! 实验事实，收敛成同一种 `LedgerEntry`：位置（slot）、数值、估计量、证据等级、
//! 出处（provenance）。存储是追加式 JSONL，按 key 查询；比较层只做算术
//! （跨条目 ΔNLL、合并收益的恢复率、逐模块地图的覆盖率/可加性），不重估效应、
//! 不替调用方下结论。
//!
//! # 为什么不并进 `crates/atlas-ledger`
//!
//! `crates/atlas-ledger` 已经存在，且是**决策账本**（自告知 / 可靠性代数 /
//! 三索引角色卡 / VoI 查询 / 程序账本），并已占用 `atlas.ledger_audit/1`。
//! 本组件是**能力事实账本**，职责与它正交。按本仓库「只加不改别人的 crate」
//! 的提交纪律，独立成 crate，避免把别人的账本改成万能桶。
//!
//! # 前缀选择（为什么不叫 `atlas.ledger`）
//!
//! 选择前对全仓做过两次 grep：`schemas/*.schema.json` 的文件名，以及
//! `crates/**/*.rs` 里的 kind 字面量。已被占用的相近前缀至少有：
//!
//! - `atlas.capability_claim/1`、`atlas.capability_graph/1`（capability 族）
//! - `atlas.ledger_audit/1`、`atlas.program_ledger/1`、`atlas.obligation_ledger/1`
//!   （ledger 族）
//! - `atlas.evidence_assessment/1`、`atlas.evidence_receipt/1`（evidence 族）
//!
//! 因此本组件统一使用 `atlas.capability_ledger_*` 家族：
//! `capability_ledger` 及其六个子名在提交前全仓 grep 命中为 0。这样既不复用
//! `ledger_audit`（决策账本的审计），也不复用 `capability_claim`（主张而非测量），
//! 更不会重演 `atlas.witness` 被 `atlas.witness_request/1` 占位后被迫加
//! `witness_search_` 前缀的撞名。
//!
//! # 边界
//!
//! - 不执行模型、不读权重、不提作业；
//! - loader 只读调用方给的路径，不内置任何绝对路径；
//! - 没有判据阈值的事实（例如结构性的 `1.75 bpw`）不伪造证据等级，`evidence`
//!   保持 `None`，而不是给它一个编造的 T。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod compare;

pub use compare::*;
pub use schema::*;

use std::fmt;

/// 账本操作错误。
#[derive(Debug, Clone, PartialEq)]
pub enum LedgerError {
    /// 文件 I/O 失败（附系统错误文本，不做静默降级）。
    Io(String),
    /// JSON 解析或序列化失败。
    Json(String),
    /// 条目声明的 schema 不是本组件支持的版本。
    UnknownSchema {
        /// 期望的 schema 标识。
        expected: &'static str,
        /// 实际读到的标识。
        got: String,
    },
    /// 存储文件某一行不是合法的 `LedgerEntry`。
    MalformedLine {
        /// 行号（从 1 开始）。
        line: usize,
        /// 解析器给出的原因。
        detail: String,
    },
    /// 查询或比较引用的 key 不存在。
    MissingEntry(String),
    /// 参与比较的条目不属于 `nll` 轴。
    AxisMismatch {
        /// 条目 key。
        key: String,
        /// 条目实际 axis。
        axis: String,
    },
    /// 逐模块地图没有任何 `delta_nll` 条目。
    EmptyModuleMap,
    /// eval 日志缺少必需的指标行。
    MissingMetric(String),
}

impl fmt::Display for LedgerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(detail) => write!(f, "io: {detail}"),
            Self::Json(detail) => write!(f, "json: {detail}"),
            Self::UnknownSchema { expected, got } => {
                write!(f, "unknown schema: expected `{expected}`, got `{got}`")
            }
            Self::MalformedLine { line, detail } => {
                write!(f, "malformed ledger line {line}: {detail}")
            }
            Self::MissingEntry(key) => write!(f, "missing entry `{key}`"),
            Self::AxisMismatch { key, axis } => {
                write!(f, "entry `{key}` has axis `{axis}`, expected `nll`")
            }
            Self::EmptyModuleMap => write!(f, "module map has no `module_delta_nll` entry"),
            Self::MissingMetric(label) => write!(f, "eval log has no `{label}` line"),
        }
    }
}

impl std::error::Error for LedgerError {}

#[cfg(test)]
mod tests;
