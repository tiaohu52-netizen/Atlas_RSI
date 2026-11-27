//! atlas-budget —— 预算分配求解器（0/1 背包 + LP 松弛 + 精确 DP）。
//!
//! 数学问题：给定条目集合 `{(c_i, v_i)}`（`c_i` 为字节成本，`v_i` 为收益，
//! 可正可负）与总预算 `B`，求 `max Σ v_i x_i  s.t.  Σ c_i x_i ≤ B, x_i ∈ {0,1}`。
//!
//! 输出三层信息，而不是只给一个「选中列表」：
//! - **下界**：贪心（按 `v_i/c_i` 降序取整）得到的可行解，永远可执行；
//! - **上界**：LP 松弛（允许最后一件取分数）得到的 `UB`，永远不低估最优；
//! - **间隙**：`UB - LB` 与 `gap/UB`，告诉使用者这个启发解离上界多远；
//!   当状态空间可控时直接做 DP 求精确最优，`gap` 变成 `UB - OPT`。
//!
//! 与已有 crate 的边界：`atlas-prescribe::projection` 解的是**角色能量覆盖**
//! （集合覆盖：选算子让每个角色都有覆盖），约束形式与目标都不同；本 crate
//! 解的是**字节预算下的价值最大化**（0/1 背包），并且显式给出对偶间隙。
//! 两者共享「预算」这个词，但数学对象不同，不能互相替代。
//!
//! # 为什么独立成 crate
//!
//! 只依赖 serde/serde_json/schemars/thiserror；输入是调用方直接给的
//! `(id, cost_bytes, benefit)` 账本条目（例如 M1 的逐模块 ΔNLL 与权重字节），
//! 不需要权重索引、不需要后端、不需要改动任何其他 crate。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;
mod solve;

pub use schema::*;
pub use solve::solve;

/// 默认精确 DP 的状态上限（`n_items × capacity`），可用输入覆盖。
pub const DEFAULT_MAX_EXACT_STATES: u64 = 20_000_000;

/// 预算求解错误。
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum BudgetError {
    /// 产物 schema 版本不匹配。
    #[error("schema 应为 {expected}，得到 {got}")]
    UnknownSchema {
        /// 期望标识。
        expected: &'static str,
        /// 实际标识。
        got: String,
    },
    /// 条目 id 重复。
    #[error("条目 id 重复：{0}")]
    DuplicateId(String),
    /// 收益非有限。
    #[error("条目 {id} 的 benefit 非有限：{value}")]
    NonFiniteBenefit {
        /// 条目 id。
        id: String,
        /// 数值。
        value: f64,
    },
    /// 状态上限非法。
    #[error("max_exact_states 必须为正：{0}")]
    InvalidMaxStates(u64),
}
