//! Blind selectors receive a `Question`. Only the scorer sees a `Trial`.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Selector output or explicit refusal; numeric answers compare as binary64.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum Answer {
    /// Concrete numeric answer.
    Value(f64),
    /// Selector cannot distinguish the offered hypotheses on the given evidence.
    Unidentifiable,
    /// Selector declines to answer.
    Abstain,
}

/// One theory's forecast for a single question.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Hypothesis {
    /// Theory name as registered in the library; scoring matches by name.
    pub theory: String,
    /// Forecast value or refusal.
    pub prediction: Answer,
}

/// Blind packet handed to a selector: the target and its competing hypotheses.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Question {
    /// Identifier of the measured quantity; downstream coordinates repeat it verbatim.
    pub target: String,
    /// Candidate forecasts offered for this target.
    pub hypotheses: Vec<Hypothesis>,
}

/// Question plus its measured truth; assembled after the blind selector ran.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Trial {
    /// The blind packet this trial scores.
    pub question: Question,
    /// Measured answer used as the scoring reference.
    pub truth: Answer,
}

/// Data partition of a sample; the lab rejects two samples with the same specimen condition even across different partitions.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
pub enum Split {
    /// Development partition, available for iteration.
    Dev,
    /// Regression partition, fixed checks that a change must keep passing.
    Regression,
    /// Sealed partition, held out from iteration.
    Sealed,
}

/// Trial bound to the sample and partition it was drawn from.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BoundTrial {
    /// Partition of the source sample; carried into arena grouping.
    pub split: Split,
    /// Cohort label grouping samples that share a selection rule; non-empty.
    pub cohort: String,
    /// Case identifier of the source sample; unique within the request.
    pub case_id: String,
    /// Digest of the specimen condition; equal digests mark the same physical study.
    pub instance_digest: String,
    /// The trial queued for the arena.
    pub trial: Trial,
}
