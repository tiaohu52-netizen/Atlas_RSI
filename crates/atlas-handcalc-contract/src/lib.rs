//! atlas-handcalc-contract —— 手算 loop 通道的**契约类型**。
//!
//! 为什么独立成 crate：契约注册表（atlas-registry）要登记这些 schema id，
//! 而独立复算要复用 atlas-check 的既有规则。契约类型如果住在 atlas-handcalc 里，
//! 就会形成 atlas-registry -> atlas-handcalc -> atlas-check -> atlas-registry 的环。
//! 这里只放**类型与 id**，不放任何行为。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;

use std::collections::BTreeMap;

use atlas_core::OpenName;
use atlas_process::{ObligationLedger, RequiredEvidence};
use atlas_session::{ModelBinding, Session, SessionRevalidation};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Loop manifest contract id.
pub const SCHEMA_HANDCALC_LOOP: &str = "atlas.handcalc_loop/1";
/// One missing edge contract id.
pub const SCHEMA_HANDCALC_EDGE: &str = "atlas.handcalc_edge/1";
/// One hand-computed evidence contract id.
pub const SCHEMA_HANDCALC_EVIDENCE: &str = "atlas.handcalc_evidence/1";
/// One action receipt contract id.
pub const SCHEMA_HANDCALC_RECEIPT: &str = "atlas.handcalc_receipt/1";
/// Independent recomputation report contract id.
pub const SCHEMA_HANDCALC_CHECK_REPORT: &str = "atlas.handcalc_check_report/1";
/// Request contract id for `handcalc.open`.
pub const SCHEMA_HANDCALC_OPEN_REQUEST: &str = "atlas.handcalc_open_request/1";
/// Request contract id for every other hand-calc operation.
pub const SCHEMA_HANDCALC_REQUEST: &str = "atlas.handcalc_request/1";
/// Result contract id for every hand-calc operation.
pub const SCHEMA_HANDCALC_RESULT: &str = "atlas.handcalc_result/1";

/// Loop statuses.
pub const LOOP_STATUSES: [&str; 6] = [
    "open",
    "narrowed",
    "closed",
    "abandoned",
    "budget_exhausted",
    "invalid",
];

/// Edge kinds.
pub const EDGE_KINDS: [&str; 9] = [
    "declaration",
    "observation",
    "comparison",
    "counterfactual",
    "negative_cases",
    "independent_verifier",
    "dependency",
    "unresolved",
    "unavailable_authority",
];

/// Why an edge cannot be closed by hand right now.
pub const EDGE_BLOCKERS: [&str; 4] = [
    "budget",
    "cycle",
    "invalid_ledger",
    "unavailable_authority",
];

/// Receipt actions.
pub const RECEIPT_ACTIONS: [&str; 6] = [
    "open",
    "step",
    "revalidate",
    "close",
    "narrow",
    "abandon",
];

/// Session binding that carries the external producer identity.
pub const EXTERNAL_BINDING: &str = "external";

/// Id of the obligation Atlas constructs when the caller declares nothing.
pub const PRIMARY_OBLIGATION_ID: &str = "primary";

/// A closure is local: relative to the declared evidence, not a judgement of truth.
pub const LOCAL_CLOSURE_NOTE: &str = "局部闭合：只表示本 loop 声明的义务与证据齐了，不是对命题为真的判断，也不是对模型行为的认证。";

/// Failure kinds surfaced by the hand-calc loop.
#[derive(Debug, Clone, PartialEq)]
pub enum HandcalcError {
    /// The caller must fix the request.
    Usage(String),
    /// A stored artifact violates its own contract.
    Invalid(String),
    /// `close` refused: the loop is not closable yet.
    CloseRejected {
        /// Why the close was refused.
        message: String,
        /// The edges that are still missing.
        remaining: Vec<HandcalcEdge>,
    },
    /// A filesystem operation failed.
    Io(String),
    /// The requested loop does not exist.
    NotFound(String),
}

impl std::fmt::Display for HandcalcError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HandcalcError::Usage(message) => write!(formatter, "{message}"),
            HandcalcError::Invalid(message) => write!(formatter, "{message}"),
            HandcalcError::CloseRejected { message, .. } => write!(formatter, "{message}"),
            HandcalcError::Io(message) => write!(formatter, "{message}"),
            HandcalcError::NotFound(message) => write!(formatter, "{message}"),
        }
    }
}

impl std::error::Error for HandcalcError {}

impl From<std::io::Error> for HandcalcError {
    fn from(error: std::io::Error) -> Self {
        HandcalcError::Io(error.to_string())
    }
}

/// The claim under hand calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcClaim {
    /// Subject the claim is about.
    pub subject_id: String,
    /// Open proposition kind (free-form; not validated against a closed vocabulary).
    pub proposition_kind: String,
    /// The claim text.
    pub statement: String,
    /// Digest of the subject under examination, when the caller has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_digest: Option<String>,
}

/// Budget for one loop.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcBudget {
    /// Maximum number of accepted steps.
    pub max_steps: u64,
    /// Maximum number of accepted revalidations.
    pub max_revisions: u64,
    /// Steps already consumed.
    pub used_steps: u64,
    /// Revalidations already consumed.
    pub used_revisions: u64,
}

/// What the caller declares counts as "closed".
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcRequiredEvidence {
    /// Quantities that must be observed.
    #[serde(default)]
    pub observation_kinds: Vec<String>,
    /// Relations that must be compared.
    #[serde(default)]
    pub comparison_relations: Vec<String>,
    /// Whether a counterfactual observation is required.
    #[serde(default)]
    pub counterfactual_required: bool,
    /// Whether negative cases are required.
    #[serde(default)]
    pub negative_cases_required: bool,
    /// Whether an independent verifier is required.
    #[serde(default)]
    pub independent_verifier_required: bool,
}

impl HandcalcRequiredEvidence {
    /// True when nothing at all is declared.
    pub fn is_empty(&self) -> bool {
        self.observation_kinds.is_empty()
            && self.comparison_relations.is_empty()
            && !self.counterfactual_required
            && !self.negative_cases_required
            && !self.independent_verifier_required
    }

    /// Convert into the process-level requirement type.
    pub fn to_required(&self) -> RequiredEvidence {
        RequiredEvidence {
            observation_kinds: self
                .observation_kinds
                .iter()
                .map(|kind| OpenName::new(kind.clone()))
                .collect(),
            comparison_relations: self.comparison_relations.clone(),
            counterfactual_required: self.counterfactual_required,
            negative_cases_required: self.negative_cases_required,
            independent_verifier_required: self.independent_verifier_required,
        }
    }
}

/// One link between two loop states.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcRevision {
    /// Previous state reference.
    pub from: String,
    /// New state reference.
    pub to: String,
    /// Why the revision happened.
    pub reason: String,
    /// When it happened.
    pub at: String,
}

/// The loop manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcLoop {
    /// Schema id.
    pub schema: String,
    /// Loop id (also the directory name under the work root).
    pub id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Optional human title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The claim under examination.
    pub claim: HandcalcClaim,
    /// Budget and its consumption.
    pub budget: HandcalcBudget,
    /// One of the loop statuses.
    pub status: String,
    /// Reference to the session manifest.
    pub session_ref: String,
    /// Reference to the obligation ledger.
    pub ledger_ref: String,
    /// Revision links.
    #[serde(default)]
    pub revisions: Vec<HandcalcRevision>,
    /// Digest of the newest receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipts_head: Option<String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// One missing edge: the next thing somebody has to produce.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcEdge {
    /// Schema id.
    pub schema: String,
    /// Loop the edge belongs to.
    pub loop_id: String,
    /// Obligation the edge belongs to.
    pub obligation_id: String,
    /// Subject of the obligation.
    pub subject_id: String,
    /// One of the edge kinds.
    pub kind: String,
    /// Which requirement of the obligation this edge names.
    pub key: String,
    /// Whether the loop can close without this edge.
    pub required: bool,
    /// Minimal condition that unlocks the edge.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unlock_condition: Option<String>,
    /// Self-contained instruction for whoever closes the edge.
    pub instruction: String,
    /// Schema the accepted evidence must declare.
    pub accepted_schema: String,
    /// Real Atlas route, when the edge needs an authority Atlas can reach.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atlas_route: Option<String>,
    /// Why the edge cannot be closed right now.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blocked_by: Option<String>,
}

/// Who produced one piece of hand-computed evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcProducer {
    /// Always `external` for hand-computed evidence.
    pub kind: String,
    /// Name of the producer (a person, a tool, a lab).
    pub name: String,
    /// How the number was produced.
    pub method: String,
    /// When it was produced.
    pub at: String,
}

/// The subject one piece of evidence is about.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcSubject {
    /// Subject id.
    pub subject_id: String,
    /// Digest of the subject, when known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub candidate_digest: Option<String>,
}

/// The measurement conditions one piece of evidence was taken under.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcCondition {
    /// Scope: which range / layer / subset was measured.
    pub scope: String,
    /// Unit of the value.
    pub unit: String,
    /// Condition the measurement was taken under.
    pub condition: String,
    /// Estimator: how the number was obtained from raw data.
    pub estimator: String,
    /// Reference of the compared object (required for comparison edges).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
}

/// One piece of hand-computed evidence.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcEvidence {
    /// Schema id.
    pub schema: String,
    /// Loop the evidence belongs to.
    pub loop_id: String,
    /// Obligation the evidence closes.
    pub obligation_id: String,
    /// Edge kind the evidence answers.
    pub edge_kind: String,
    /// Which requirement of the obligation the evidence answers.
    pub key: String,
    /// Who produced it.
    pub producer: HandcalcProducer,
    /// Always `false`: hand-computed evidence is not Atlas-computed.
    pub atlas_computed: bool,
    /// Subject the evidence is about.
    pub subject: HandcalcSubject,
    /// Conditions the evidence was taken under.
    pub condition: HandcalcCondition,
    /// The value, present only when `status == ok`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// One of the atlas_session entry statuses.
    pub status: String,
    /// Explicit unresolved items (non-empty when `status != ok`).
    #[serde(default)]
    pub unresolved: Vec<String>,
    /// Free-form note.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

/// One action receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcReceipt {
    /// Schema id.
    pub schema: String,
    /// Loop the receipt belongs to.
    pub loop_id: String,
    /// Receipt sequence number, starting at 0.
    pub seq: u64,
    /// One of the receipt actions.
    pub action: String,
    /// When the action happened.
    pub at: String,
    /// Digest of the previous receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prev_digest: Option<String>,
    /// Digest of the action inputs.
    pub inputs_digest: String,
    /// Digest of the action outputs.
    pub outputs_digest: String,
    /// Edge ids before the action.
    #[serde(default)]
    pub edges_before: Vec<String>,
    /// Edge ids after the action.
    #[serde(default)]
    pub edges_after: Vec<String>,
    /// Loop status after the action.
    pub status_after: String,
    /// Free-form note (a closure receipt states that closure is local).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
    /// Digest of every other field of this receipt.
    pub digest: String,
}

/// One violation found by the independent recomputation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcViolation {
    /// Violation code.
    pub code: String,
    /// Where the violation is.
    pub path: String,
    /// What is wrong.
    pub message: String,
    /// How to unlock it.
    pub unlock: String,
}

/// Which recomputation aspects passed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcRecomputed {
    /// The receipt chain is intact.
    pub receipt_chain_ok: bool,
    /// Every evidence file is digest-bound and self-consistent.
    pub evidence_digests_ok: bool,
    /// The obligation ledger and report pass the atlas-check rules.
    pub ledger_rules_ok: bool,
    /// The session passes the atlas-check rules.
    pub session_rules_ok: bool,
    /// The budget counters agree with the receipts.
    pub budget_ok: bool,
}

/// The independent recomputation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcCheckReport {
    /// Schema id.
    pub schema: String,
    /// Loop that was recomputed.
    pub loop_id: String,
    /// `pass` or `fail`.
    pub status: String,
    /// Every violation found.
    #[serde(default)]
    pub violations: Vec<HandcalcViolation>,
    /// Per-aspect results.
    pub recomputed: HandcalcRecomputed,
}

/// Request for `handcalc.open`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcOpenRequest {
    /// Schema id.
    pub schema: String,
    /// Loop id (also the directory name under the work root).
    pub id: String,
    /// Creation timestamp.
    pub created_at: String,
    /// Optional human title.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
    /// The claim under examination.
    pub claim: HandcalcClaim,
    /// Budget for the loop.
    pub budget: HandcalcBudget,
    /// What counts as closed, when the caller already knows.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_evidence: Option<HandcalcRequiredEvidence>,
    /// A complete obligation ledger, when the caller already has one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger: Option<ObligationLedger>,
    /// Authority name to Atlas route.
    #[serde(default)]
    pub atlas_routes: BTreeMap<String, String>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Request for every other hand-calc operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcRequest {
    /// Schema id.
    pub schema: String,
    /// Loop the operation acts on.
    pub loop_id: String,
    /// Evidence to submit (for `handcalc.step`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<HandcalcEvidence>,
    /// Binding whose model changed (for `handcalc.revalidate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub binding: Option<String>,
    /// Replacement model identity (for `handcalc.revalidate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to: Option<ModelBinding>,
    /// Why the loop was narrowed (for `handcalc.narrow`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// The result of one hand-calc operation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HandcalcResult {
    /// Schema id.
    pub schema: String,
    /// Loop the operation acted on.
    pub loop_id: String,
    /// Loop status after the operation.
    pub status: String,
    /// Whether the loop can be closed right now.
    pub closable: bool,
    /// The next missing edge, when there is one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<HandcalcEdge>,
    /// Every edge that is still missing.
    #[serde(default)]
    pub remaining: Vec<HandcalcEdge>,
    /// Receipt written by the operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<HandcalcReceipt>,
    /// Revalidation verdict (for `handcalc.revalidate`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub revalidation: Option<SessionRevalidation>,
    /// Recomputation report (for `handcalc.check`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub report: Option<HandcalcCheckReport>,
    /// The loop manifest.
    #[serde(default, skip_serializing_if = "Option::is_none", rename = "loop")]
    pub manifest: Option<HandcalcLoop>,
    /// The session manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session: Option<Session>,
    /// The obligation ledger.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ledger: Option<ObligationLedger>,
}
