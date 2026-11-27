//! Validate and compare measured scores for a supplied vocabulary of human labels.
//!
//! The backend supplies label candidates, scores, and measurement identity.
//! Comparisons apply to those labels and conditions.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod contract;
pub mod evaluation;
pub mod project;
mod qc;
// schema 适配层依赖 schemars；关掉 `schema` feature 时整块不参与编译。
#[cfg(feature = "schema")]
pub mod schema;

#[cfg(feature = "atlas-comparison")]
pub mod comparison;

pub use contract::*;
pub use evaluation::*;
pub use project::*;

#[cfg(feature = "atlas-comparison")]
pub use comparison::*;

/// Scalar summary from one aligned semantic-candidate projection.
pub const SCHEMA_SEMANTIC_PROJECTION: &str = "atlas.semantic_projection/1";
/// The projection set emitted by `semantic.project` (a list of
/// `SemanticProjection`).
pub const SCHEMA_SEMANTIC_PROJECTION_SET: &str = "atlas.semantic_projection_set/1";
/// External candidate-score observation contract.
pub const SCHEMA_SEMANTIC_RUN: &str = "atlas.semantic_run/1";
/// Quality-control status for one observation, with no semantic verdict.
pub const SCHEMA_SEMANTIC_EVALUATION: &str = "atlas.semantic_evaluation/1";
/// Per-observation quality evidence keyed by observation id.
pub const SCHEMA_SEMANTIC_EVALUATION_INPUTS: &str = "atlas.semantic_evaluation_inputs/1";

#[cfg(test)]
mod tests;
