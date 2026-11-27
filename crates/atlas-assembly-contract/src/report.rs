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
