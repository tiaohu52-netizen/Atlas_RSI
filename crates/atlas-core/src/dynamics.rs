//! Compact, ordered observations shared by the model host and the native desktop.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// RMS across the feature axis of a measured module output at the last input token.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LayerSample {
    /// Actual named module, with an invocation suffix when a module ran more than once.
    pub name: String,
    /// Root mean square, in the units of the observed activation.
    pub rms: f64,
}

/// One measured output logit. The worker does not send a vocabulary-sized vector to the monitor.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct TokenLogit {
    /// Vocabulary index.
    pub token: u64,
    /// Raw next-token logit, before softmax.
    pub logit: f64,
}

/// One parameter edit from a successful model receipt.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EditMark {
    /// Named parameter.
    pub parameter: String,
    /// Operation the worker applied.
    pub op: String,
    /// Stored rectangle and exact before/after byte identities reported by a cooperative write.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub block: Option<WrittenBlock>,
}

/// The actual changed region of one named two-dimensional parameter.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct WrittenBlock {
    /// Block identity, unique within the receipt that lists it.
    pub id: String,
    /// Half-open row coordinates in the named parameter.
    pub rows: [usize; 2],
    /// Half-open column coordinates in the named parameter.
    pub cols: [usize; 2],
    /// Storage dtype of the written region.
    pub dtype: String,
    /// Number of elements in the written region.
    pub numel: u64,
    /// Digest of the bytes before the write.
    pub before_digest: String,
    /// Digest of the bytes after the write.
    pub after_digest: String,
}

/// Measured validation or audit results for one cooperative edit candidate, in nats.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CandidateReading {
    /// Candidate identifier in the retained task receipt.
    pub id: String,
    /// Whether the candidate passed this measurement panel's gates.
    pub eligible: bool,
    /// Weighted goal loss improvement against unchanged weights.
    pub gain: f64,
    /// Population loss increase.
    pub global_regression: f64,
    /// Largest regression in a declared group.
    pub worst_group_regression: f64,
    /// Largest regression on a retention case.
    pub worst_retention: f64,
    /// First recorded reason for rejection, when present.
    pub reason: Option<String>,
}

/// Size of a measured four-arm interaction in its declared loss units.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct InteractionReading {
    /// Candidate identifier of the joint edit.
    pub joint: String,
    /// Mean absolute non-additive effect across the measured cases.
    pub mean_abs_nats: f64,
}

/// Compact receipt of a trial at an unchanged token and weight boundary.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CooperativeReading {
    /// Identity of the submitted dataset and objective.
    pub study_id: String,
    /// Final eligibility, including the independent audit when requested.
    pub eligible: bool,
    /// Digest that the resident model accepts for explicit adoption.
    pub proposal: Option<String>,
    /// Validation winner, including when an independent audit vetoed it.
    pub validation_selected: Option<String>,
    /// Starting revision of a multi-round lineage if the original reference was measured.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin_revision: Option<u64>,
    /// Measured retained-reference readings for displayed candidates in a multi-round lineage.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub original: Vec<CandidateReading>,
    /// Number of candidate measurements in the full task receipt.
    pub candidate_count: usize,
    /// Bounded rows from the candidate comparison, including the validation winner.
    pub candidates: Vec<CandidateReading>,
    /// Independent evaluation of the validation winner.
    pub audit: Option<CandidateReading>,
    /// Measured pair interactions for the displayed candidate programs.
    pub interactions: Vec<InteractionReading>,
    /// Actual model calls counted by the Worker.
    pub forwards: u64,
    /// Actual backward calls counted by the Worker.
    pub backwards: u64,
}

/// Structured interpretability, perturbation bound, or counterexample probe summary.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MechanismReading {
    /// Probe category (for example diff_certify, leace_audit, rome_propose, hybrid_margin).
    pub probe_kind: String,
    /// Epistemic precision tier (P0..P4).
    pub precision: String,
    /// Verification outcome (certified, refuted, undetermined, ready, rejected).
    pub status: String,
    /// Remaining distance before a discrete token or classification decision flips.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub margin_to_flip: Option<f64>,
    /// Lower bound of the measured or certified perturbation interval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interval_lower: Option<f64>,
    /// Upper bound of the measured or certified perturbation interval.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub interval_upper: Option<f64>,
    /// Key explanatory axes or diagnostics surfaced by the probe.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub dominant_axes: Vec<String>,
    /// Concrete counterexample description when a hypothesis or margin is refuted.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub counterexample: Option<String>,
}

/// Epistemic tier carried by a narration card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NarrationPrecision {
    /// Exact rational arithmetic.
    #[serde(rename = "P0")]
    P0,
    /// Certified affine or interval bounds.
    #[serde(rename = "P1")]
    P1,
    /// Structural reachability.
    #[serde(rename = "P2")]
    P2,
    /// Floating-point measurement; proposal only.
    #[serde(rename = "P3")]
    P3,
    /// Statistical sample; validation only.
    #[serde(rename = "P4")]
    P4,
}

impl NarrationPrecision {
    /// Protocol spelling of this tier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::P0 => "P0",
            Self::P1 => "P1",
            Self::P2 => "P2",
            Self::P3 => "P3",
            Self::P4 => "P4",
        }
    }
}

/// Statement tier carried by a narration card.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NarrationStatus {
    /// A certificate supports the statement.
    Certified,
    /// A measured or inferred proposal.
    Proposed,
    /// Evidence is present but does not settle the statement.
    Undetermined,
    /// A required backend or input is absent.
    NeedsBackend,
    /// A direct observation without a certificate.
    Observed,
    /// Evidence contradicts the statement.
    Refuted,
    /// The candidate was rejected by a gate.
    Rejected,
}

impl NarrationStatus {
    /// Protocol spelling of this status.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Certified => "certified",
            Self::Proposed => "proposed",
            Self::Undetermined => "undetermined",
            Self::NeedsBackend => "needs_backend",
            Self::Observed => "observed",
            Self::Refuted => "refuted",
            Self::Rejected => "rejected",
        }
    }
}

/// A canonical `sha256:<64 lowercase hex>` evidence reference.
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub struct EvidenceDigest(String);

impl std::fmt::Display for EvidenceDigest {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}

impl EvidenceDigest {
    /// Borrow the canonical `sha256:<64hex>` spelling.
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// Validate and wrap a canonical evidence digest.
    pub fn parse(value: &str) -> Result<Self, String> {
        let hex = value
            .strip_prefix("sha256:")
            .ok_or_else(|| "evidence_digest 必须以 sha256: 开头".to_string())?;
        if hex.len() != 64
            || !hex
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err("evidence_digest 必须是 64 位小写十六进制".into());
        }
        Ok(Self(value.to_string()))
    }
}

impl<'de> Deserialize<'de> for EvidenceDigest {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let value = String::deserialize(deserializer)?;
        Self::parse(&value).map_err(serde::de::Error::custom)
    }
}

/// Agent-authored narration bound to real evidence, rendered as a prescribed card.
///
/// 约束：卡片必须绑定真实证据摘要（sha256:64hex），层级与状态取自证据本身；
/// 三态不折叠。宿主只有在核对证据字节后才把 `verified` 置真。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrationReading {
    /// What this narration explains (receipt, probe, edit, gap, comparison).
    pub subject: String,
    /// SHA-256 digest (`sha256:<64 hex>`) binding the narration to real evidence.
    pub evidence_digest: EvidenceDigest,
    /// Epistemic tier carried from the evidence (P0..P4).
    pub precision: NarrationPrecision,
    /// Statement tier carried by the evidence.
    pub status: NarrationStatus,
    /// Plain-language summary line.
    pub title: String,
    /// Narration body: what happened, what it means, what to check.
    pub body: String,
    /// Structured conditions the measurement belongs to (model, session, measurement, run).
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub conditions: BTreeMap<String, String>,
    /// Decision support: the next action the user could take.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next: Option<String>,
    /// True only after the host matched the evidence bytes.
    #[serde(default)]
    pub verified: bool,
    /// How the host checked the evidence, or why it remains unverified.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verification: Option<String>,
}

impl NarrationReading {
    /// Reject structurally valid but semantically contradictory cards.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        for (name, value) in [
            ("subject", self.subject.as_str()),
            ("title", self.title.as_str()),
            ("body", self.body.as_str()),
        ] {
            if value.trim().is_empty() {
                errors.push(format!("{name} 不能为空"));
            }
        }
        if matches!(
            (self.precision, self.status),
            (
                NarrationPrecision::P3 | NarrationPrecision::P4,
                NarrationStatus::Certified
            )
        ) {
            errors.push("P3/P4 只能提议或对照，不能标记为 certified".into());
        }
        if self.conditions.is_empty() {
            errors.push("conditions 不能为空：至少写出对象、测量语言或运行条件".into());
        }
        if self
            .conditions
            .iter()
            .any(|(key, value)| key.trim().is_empty() || value.trim().is_empty())
        {
            errors.push("conditions 的键和值都不能为空".into());
        }
        if self.next.as_deref().is_some_and(|value| value.trim().is_empty()) {
            errors.push("next 为空时应省略该字段".into());
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }
}

/// A narration card plus the evidence file the host should hash before accepting it.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct NarrationSubmission {
    /// The card the agent asks the host to publish.
    pub narration: NarrationReading,
    /// Optional path to the evidence bytes. The host verifies them itself.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// Projection of a successful model operation onto the observation timeline.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct DynamicsFrame {
    /// Monotonic event sequence within this recording.
    pub seq: u64,
    /// Receipt time at the host in milliseconds since the Unix epoch.
    pub time_ms: u64,
    /// Resident session identity. Reopening the same checkpoint creates a new identity.
    pub session: String,
    /// Model specification recorded by the worker.
    pub model: String,
    /// Base model identity reported by the adapter, when available.
    pub base_model_digest: Option<String>,
    /// Number of input tokens before generation began.
    pub prompt_length: Option<u64>,
    /// Operation that produced the receipt.
    pub action: String,
    /// Original operation, for example worker.live or worker.generate.
    pub source: String,
    /// Revision and token boundary after the operation.
    pub revision: u64,
    /// Number of advanced token positions, excluding the prompt.
    pub position: u64,
    /// Model-selected or externally observed token at this position.
    pub token: Option<u64>,
    /// Identity of the physical loop handoff on the resident model.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub execution_program_id: Option<String>,
    /// Model-selected or external-reference origin of this token.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub token_source: Option<String>,
    /// Negative natural log probability assigned to the observed external target.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reference_nll_nats: Option<f64>,
    /// Actual operator counters at this boundary, including graph replays or observed eager calls.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub execution_counters: BTreeMap<String, BTreeMap<String, u64>>,
    /// Actual device as reported by the worker.
    pub device: Option<String>,
    /// Prefill, incremental decode, or full-prefix execution when measured.
    pub forward: Option<String>,
    /// Worker wall time for the operation, in milliseconds (not kernel or per-layer time).
    pub elapsed_ms: Option<f64>,
    /// Measured module outputs on this forward; no value is imputed for an absent module.
    pub layers: Vec<LayerSample>,
    /// Reason for missing or partial layer observations.
    pub layer_note: Option<String>,
    /// Highest observed output logits according to the requested observation budget.
    pub top_logits: Vec<TokenLogit>,
    /// Targets actually modified by this event.
    pub edits: Vec<EditMark>,
    /// Trial evidence; all candidate writes have been rolled back at this boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<CooperativeReading>,
    /// Structured mechanism or perturbation certificate emitted by a live diagnostic probe.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mechanism: Option<MechanismReading>,
    /// Agent narration bound to measured evidence, rendered as a prescribed card.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub narration: Option<NarrationReading>,
    /// Receipt digest of the trial whose candidate was applied at this boundary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub adopted_proposal: Option<String>,
    /// Content identity of a previously adopted patch restored as an actual write.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_patch: Option<String>,
    /// Proposal from which the restored patch was originally derived.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub restored_proposal: Option<String>,
    /// Acknowledged weight ancestry after this event when provided by the backend.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub weight_chain: Option<String>,
}

/// Cursor-based batch. A client starts without a stream identity and then echoes it and its cursor.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct DynamicsBatch {
    /// Identity of this host's event stream.
    pub stream: String,
    /// Last sequence delivered; reuse for the next request.
    pub cursor: u64,
    /// Oldest sequence still available.
    pub first_available: u64,
    /// The requested predecessor is no longer in the buffer or belonged to another stream.
    pub lost: bool,
    /// Recording failure, distinct from a gap in a client's observation window.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recording_error: Option<String>,
    /// Observations in increasing sequence order.
    pub events: Vec<DynamicsFrame>,
}
