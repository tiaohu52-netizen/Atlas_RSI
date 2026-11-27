//! Generic evidence contracts for response experiments and independent reconciliation.

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Manifest schema id for a response experiment run.
pub const SCHEMA_RESPONSE_RUN: &str = "atlas.response_run/1";
/// Expected-value schema id used for independent recomputation.
pub const SCHEMA_RESPONSE_EXPECTATIONS: &str = "atlas.response_expectations/1";
/// Reconciliation schema id for Atlas-vs-independent checks.
pub const SCHEMA_RESPONSE_RECONCILIATION: &str = "atlas.response_reconciliation/1";
/// Declared prompt set a response run scored.
pub const SCHEMA_RESPONSE_PROMPTS: &str = "atlas.response_prompts/1";

/// The texts a response run scored, split by split.
///
/// Every run references this by digest, so the text list is part of the evidence,
/// not a scratch input: `equal_weight_per_text` means the row count *is* the weight.
/// A duplicated or blank text therefore changes the measurement without changing
/// any number in the manifest, which is why it is rejected rather than warned about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponsePrompts {
    /// Schema id.
    #[serde(default = "default_prompts_schema")]
    pub schema: String,
    /// Prompt-set identity, e.g. `response-pilot-v1`.
    pub id: String,
    /// Task the texts serve.
    pub task: String,
    /// Where a text is scored.
    pub anchor: String,
    /// How per-text results are aggregated.
    pub reduction: String,
    /// split → the texts scored under it, in order.
    pub texts: BTreeMap<String, Vec<String>>,
    /// Open future fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

impl ResponsePrompts {
    /// Parse without rejecting unknown open-vocabulary names.
    pub fn from_json_value(value: &Value) -> Result<Self, serde_json::Error> {
        serde_json::from_value(value.clone())
    }

    /// Cross-field violations of the declaration itself.
    pub fn violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_RESPONSE_PROMPTS {
            out.push(format!("schema must be `{SCHEMA_RESPONSE_PROMPTS}`"));
        }
        for (value, name) in [
            (self.id.as_str(), "id"),
            (self.task.as_str(), "task"),
            (self.anchor.as_str(), "anchor"),
            (self.reduction.as_str(), "reduction"),
        ] {
            if value.trim().is_empty() {
                out.push(format!("{name} must not be empty"));
            }
        }
        if self.texts.is_empty() {
            out.push("texts must declare at least one split".to_string());
        }
        for (split, texts) in &self.texts {
            if texts.is_empty() {
                out.push(format!("texts[{split}] declares no text"));
            }
            if texts.iter().any(|text| text.trim().is_empty()) {
                out.push(format!("texts[{split}] contains a blank text"));
            }
            let unique: BTreeMap<&str, u64> =
                texts.iter().fold(BTreeMap::new(), |mut acc, text| {
                    *acc.entry(text.as_str()).or_insert(0) += 1;
                    acc
                });
            for (text, count) in unique {
                if count > 1 {
                    out.push(format!(
                        "texts[{split}] repeats `{text}` {count} times; equal_weight_per_text would score it twice"
                    ));
                }
            }
        }
        out
    }

    /// Text count per split, for cross-checks against a run's row facts.
    pub fn rows_per_split(&self) -> BTreeMap<&str, usize> {
        self.texts
            .iter()
            .map(|(split, texts)| (split.as_str(), texts.len()))
            .collect()
    }
}

/// Manifest for one response experiment.
///
/// Required fields are the common evidence spine. Fields that were absent in
/// earlier runs remain optional so archived artifacts keep their honest status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseRun {
    /// Schema id.
    #[serde(default = "default_run_schema")]
    pub schema: String,
    /// Experiment lifecycle state, kept open.
    pub status: String,
    /// Creation time when recorded.
    #[serde(default)]
    pub created_at: String,
    /// Script that produced the run, when recorded.
    #[serde(default)]
    pub script: String,
    /// Digest of the producing script, when recorded.
    #[serde(default)]
    pub script_sha256: String,
    /// Reproduction command, when recorded.
    #[serde(default)]
    pub argv: Vec<String>,
    /// Model source or snapshot identity.
    pub model: String,
    /// Immutable model revision when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_revision: Option<String>,
    /// Open model configuration facts.
    #[serde(default)]
    pub model_config: Map<String, Value>,
    /// Intervened parameter or object identity.
    pub parameter: String,
    /// Shape of the intervened parameter.
    pub parameter_shape: Vec<u64>,
    /// Digest of the intervened parameter before execution.
    pub parameter_sha256: String,
    /// Module/path containing the parameter.
    pub layer_module: String,
    /// Parameter dtype.
    pub dtype: String,
    /// Execution device.
    pub device: String,
    /// Experiment seed.
    pub seed: i64,
    /// Intervention amplitudes.
    pub alphas: Vec<f64>,
    /// Declared prompt set this run scored; absent means "not recorded".
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_declaration: Option<ResponsePrompts>,
    /// Dataset and split facts.
    pub data: Value,
    /// Digest of tokenizer vocabulary used by the run.
    pub tokenizer_vocab_sha256: String,
    /// Maximum forward budget.
    pub forward_budget: u64,
    /// Numerical semantics, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerical_semantics: Option<Value>,
    /// Number of forwards actually used.
    pub forward_count: u64,
    /// Whether the parameter was verified as restored.
    pub parameter_restored: bool,
    /// Digest of response directions.
    pub directions_sha256: String,
    /// Finite-difference tensor evidence, when recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finite_difference_tensors: Option<Value>,
    /// Digest of per-row response events.
    pub events_sha256: String,
    /// Open future fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One output expected from an independent recomputation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseExpectedOutput {
    /// Stable output name.
    pub output: String,
    /// Value computed independently of the Atlas result.
    pub expected: f64,
    /// Value recorded by the producing Python experiment.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub python_recorded: Option<f64>,
    /// Declared quantity, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub quantity: Option<String>,
    /// Open future fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Expected values used to validate an Atlas computation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseExpectations {
    /// Schema id.
    #[serde(default = "default_expectations_schema")]
    pub schema: String,
    /// Computation id being checked.
    pub computation: String,
    /// Absolute comparison tolerance.
    pub tolerance: f64,
    /// Expected outputs.
    pub outputs: Vec<ResponseExpectedOutput>,
    /// Open future fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Atlas-vs-independent reconciliation result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ResponseReconciliation {
    /// Schema id.
    #[serde(default = "default_reconciliation_schema")]
    pub schema: String,
    /// Computation id that was checked.
    pub computation: String,
    /// Whether all checks passed.
    pub ok: bool,
    /// Execution status of the Atlas result.
    pub result_status: String,
    /// Number of checked outputs.
    pub outputs_checked: u64,
    /// Absolute tolerance used by the check.
    pub tolerance: f64,
    /// Maximum absolute error against independent expectations.
    pub max_abs_error_against_independent_expectation: f64,
    /// Maximum absolute error against Python-recorded values.
    pub max_abs_error_against_python_record: f64,
    /// Failure records remain open; unknown shapes are preserved.
    #[serde(default)]
    pub failures: Vec<Value>,
    /// Digest of the Atlas result.
    pub result_sha256: String,
    /// Digest of the expectations document.
    pub expectations_sha256: String,
    /// Open future fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

fn default_run_schema() -> String {
    SCHEMA_RESPONSE_RUN.to_string()
}

fn default_prompts_schema() -> String {
    SCHEMA_RESPONSE_PROMPTS.to_string()
}

fn default_expectations_schema() -> String {
    SCHEMA_RESPONSE_EXPECTATIONS.to_string()
}

fn default_reconciliation_schema() -> String {
    SCHEMA_RESPONSE_RECONCILIATION.to_string()
}

#[cfg(test)]
mod tests;
