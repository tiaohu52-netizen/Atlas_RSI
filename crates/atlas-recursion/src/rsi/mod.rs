//! 比较公式选择、模型构造和训练反馈。
//!
//! `tasks` 与 `sim` 提供受控数据和独立参考值。`env` 用开发集选择方案，再在封存集上比较。
//! `ledger`、`judge` 与 `lineage` 记录比较结果、判定规则的测量和已采用方案的变化。
//! `curriculum` 在不同难度下重复比较。
//!
//! `specimen_lab` 把事前预测和实测配对，其中可包括外部 worker 的结果。
//! `specimen_round` 与 `dynamic_feedback` 用测量提出下一轮题目或读出头更新，权重由执行器更新。

pub mod architecture;
pub mod bindings;
pub mod claim_certificate;
pub mod closed_loop;
pub mod coevolution;
pub mod context_digest;
pub mod cooperative_edit;
pub mod curriculum;
pub mod debt;
pub mod discovery;
pub mod dynamic_feedback;
pub mod emergence;
pub mod epistemic;
pub mod env;
pub mod events;
pub mod exhaustive;
pub mod fiction_certificate;
pub mod factor;
pub mod hidden_edit;
pub mod judge;
pub mod jump;
pub mod ledger;
pub mod lineage;
pub mod loop_distribution;
pub mod loop_efficiency;
pub mod loop_policy;
pub mod machine;
pub mod policy;
pub mod projection;
pub mod proposals;
pub mod sim;
pub mod specimen_lab;
pub mod specimen_round;
pub mod storage;
pub mod substrate;
pub mod tasks;
pub mod topology_train;
pub mod verdict;
pub mod virtual_model;

pub use architecture::*;
pub use closed_loop::*;
pub use coevolution::*;
pub use context_digest::*;
pub use curriculum::*;
pub use debt::*;
pub use discovery::*;
pub use emergence::*;
pub use env::*;
pub use events::*;
pub use exhaustive::*;
pub use judge::*;
pub use jump::*;
pub use ledger::*;
pub use lineage::*;
pub use machine::*;
pub use policy::*;
pub use projection::*;
pub use proposals::*;
pub use sim::*;
pub use storage::*;
pub use substrate::*;
pub use tasks::*;
pub use topology_train::*;
pub use verdict::*;
pub use virtual_model::*;

pub(crate) mod exact_rational;

#[cfg(test)]
mod tests;
