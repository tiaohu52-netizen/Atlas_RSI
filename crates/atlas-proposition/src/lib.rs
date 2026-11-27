//! 定义和检验命题，并据实测提出规律参照。
//!
//! 命题包含公式、适用范围和可反驳条件。检验结果保留支持与反例。
//! 规律提案经过用户批准并取得所需跨模型证据后，可以提供参照。缺少误差界时报告未判定。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod acceptance;
pub mod contract;
pub mod domain;
pub mod ops;
pub mod ledger;
pub mod quality;
pub mod ratification;
pub mod reference_evidence;
pub mod restrict;
pub mod revision;
pub mod schema;

pub use acceptance::*;
pub use contract::*;
pub use domain::*;
pub use ops::*;
pub use ledger::*;
pub use quality::*;
pub use ratification::*;
pub use reference_evidence::*;
pub use restrict::*;
pub use revision::*;

#[cfg(test)]
mod tests;