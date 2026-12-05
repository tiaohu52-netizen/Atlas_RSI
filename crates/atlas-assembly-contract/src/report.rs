//! Machine-readable check report returned by `check.artifact`.

use serde::{Deserialize, Serialize};

/// Schema id for a component check report.
pub const SCHEMA_CHECK_REPORT: &str = "atlas.check_report/1";

/// One check result inside a [`CheckReport`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckEntry {
    /// Check name: `contract:<kind>`, `lint:<id>` or `infer:<id>`.
    pub name: String,
    /// Whether this check passed.
    pub ok: bool,
    /// Violation messages or downgrade warnings.
    pub details: Vec<String>,
}

/// `atlas.check_report/1`: contract, semantic and re-derivation results.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CheckReport {
    /// True only when every check passed.
    pub ok: bool,
    /// Per-check results in evaluation order.
    pub checks: Vec<CheckEntry>,
}

/// 条目名后缀：判据**没有执行**（或没有字段级判据）。
///
/// 带这个后缀的条目 ok 恒为 false —— 不执行不等于通过；
/// 消费侧据此把「没查」渲染成 unverified，既不折成 ok 也不折成 fail。
pub const UNVERIFIED_SUFFIX: &str = ":unverified";

impl CheckEntry {
    /// 判据是否未执行：既不是通过，也不是失败。
    pub fn is_unverified(&self) -> bool {
        !self.ok && self.name.ends_with(UNVERIFIED_SUFFIX)
    }
}
