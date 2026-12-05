//! Atlas training control contracts: plans, run requests, receipts, and head state.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use schemars::JsonSchema;

use crate::TrainState;

/// Training plan proposal schema id.
pub const SCHEMA_TRAIN_PLAN: &str = "atlas.train_plan/1";
/// Approved executable training request schema id.
pub const SCHEMA_TRAINING_RUN_REQUEST: &str = "atlas.training_run_request/1";
/// Raw training run receipt schema id.
pub const SCHEMA_TRAINING_RUN_RECEIPT: &str = "atlas.training_run_receipt/1";
/// Current training head schema id.
pub const SCHEMA_TRAINING_HEAD: &str = "atlas.training_head/1";
/// Head promotion receipt schema id.
pub const SCHEMA_TRAINING_PROMOTION: &str = "atlas.training_promotion/1";
/// Training status schema id.
pub const SCHEMA_TRAINING_STATUS: &str = "atlas.training_status/1";
/// Aggregate training evaluation schema id.
pub const SCHEMA_TRAINING_EVALUATION: &str = "atlas.training_evaluation/1";
/// One explicit training gate schema id.
pub const SCHEMA_TRAINING_GATE: &str = "atlas.training_gate/1";
/// Training experiment request schema id.
pub const SCHEMA_TRAINING_EXPERIMENT_REQUEST: &str = "atlas.training_experiment_request/1";
/// Training experiment schema id.
pub const SCHEMA_TRAINING_EXPERIMENT: &str = "atlas.training_experiment/1";
/// Training baseline request schema id.
pub const SCHEMA_TRAINING_BASELINE_REQUEST: &str = "atlas.training_baseline_request/1";
/// Training baseline schema id.
pub const SCHEMA_TRAINING_BASELINE: &str = "atlas.training_baseline/1";
/// Training rejection schema id.
pub const SCHEMA_TRAINING_REJECTION: &str = "atlas.training_rejection/1";
/// Training audit check schema id.
pub const SCHEMA_TRAINING_AUDIT_CHECK: &str = "atlas.training_audit_check/1";
/// Training audit schema id.
pub const SCHEMA_TRAINING_AUDIT: &str = "atlas.training_audit/1";

/// A measured training proposal. It never carries authority by itself.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainPlan {
    /// Schema id.
    pub schema: String,
    /// Proposal state.
    pub status: TrainState,
    /// Base model identity supplied by the caller.
    pub base_model: Value,
    /// Measured inputs and Atlas-derived statistics.
    pub measured: Value,
    /// Chapters selected by the measured protocol.
    pub selected_chapters: Vec<Value>,
    /// Explicit executable request; training fields are copied, never chosen here.
    pub execution_request: Value,
    /// Authority declaration; `proposed` requires explicit user approval.
    pub authority: Value,
    /// Atlas measurement receipts.
    pub receipts: Value,
    /// Reason when the proposal is not ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Optional frozen baseline artifact.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<Value>,
    /// Historical experience references; never lineage parents.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experience_refs: Option<Vec<Value>>,
}

/// One explicit Prism training request.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingRunRequest {
    /// Schema id.
    pub schema: String,
    /// Stable run id.
    pub id: String,
    /// Base model path.
    pub model: String,
    /// Fresh adapter initialization path.
    pub adapter: String,
    /// Window manifest path.
    pub windows: String,
    /// Training context length.
    pub train_ctx: u32,
    /// Explicit learning rate.
    pub lr: f64,
    /// Explicit KL coefficient.
    pub kl_beta: f64,
    /// Explicit gradient clipping bound.
    pub max_grad_norm: f64,
    /// Whether this is a dry-run measurement.
    pub dry_run: bool,
    /// Adapter output path.
    pub output: String,
    /// Approval and lineage metadata.
    pub authority: Value,
    /// Additional explicit engine or lineage fields.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// Raw receipt emitted by the external Prism executor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingRunReceipt {
    /// Schema id.
    pub schema: String,
    /// Stable run id.
    pub run_id: String,
    /// Exact approved request.
    pub plan: TrainingRunRequest,
    /// Engine binary path.
    pub engine: String,
    /// Engine binary SHA-256.
    pub engine_sha256: String,
    /// Base model SHA-256.
    pub model_sha256: String,
    /// Adapter initialization SHA-256.
    pub adapter_sha256: String,
    /// Raw engine identity.
    pub info: Value,
    /// Raw engine step result.
    pub step: Value,
    /// Raw adapter save result, absent for dry runs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub saved: Option<Value>,
    /// Wall-clock seconds.
    pub wall_s: f64,
    /// Raw NDJSON telemetry path.
    pub telemetry: String,
    /// Engine stderr path.
    pub engine_stderr: String,
    /// Optional raw hardware snapshot.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hardware: Option<Value>,
    /// Optional optimizer state load/save metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub optimizer_state: Option<Value>,
}

/// Atomically promoted training head.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingHead {
    /// Schema id.
    pub schema: String,
    /// Head content digest.
    pub digest: String,
    /// Run that produced the head.
    pub run_id: String,
    /// Candidate model and lineage.
    pub candidate: Value,
    /// Evaluation digest used for promotion.
    pub evaluation_digest: String,
    /// Candidate digest.
    pub candidate_digest: String,
    /// Promotion time in Unix seconds.
    pub promoted_at_unix_s: u64,
}

/// Receipt for one aggregate accept/reject decision.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingPromotion {
    /// Schema id.
    pub schema: String,
    /// Promotion status.
    pub status: String,
    /// Evaluated run id.
    pub run_id: String,
    /// Previous head, if any.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous: Option<TrainingHead>,
    /// New head.
    pub head: TrainingHead,
}

/// Current head and optional run receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingStatus {
    /// Schema id.
    pub schema: String,
    /// Head store directory.
    pub head_store: String,
    /// Current head.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub head: Option<TrainingHead>,
    /// Optional raw run receipt.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub run: Option<Value>,
    /// Optional experiment manifest.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub experiment: Option<Value>,
    /// Optional measured baseline.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<Value>,
}


/// One caller-declared aggregate admission gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingGate {
    /// Stable gate id.
    pub id: String,
    /// `passed`, `failed`, or `missing`.
    pub status: String,
    /// Observed value or structured reading.
    pub observed: Value,
    /// Explicit caller threshold.
    pub threshold: Value,
    /// Measurement unit.
    pub unit: String,
    /// Reason when the gate is missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// Aggregate evaluation of one candidate against one frozen baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingEvaluation {
    /// Schema id.
    pub schema: String,
    /// Evaluation state.
    pub status: TrainState,
    /// Evaluated run id.
    pub run_id: String,
    /// Baseline identity and raw measurements.
    pub baseline: Value,
    /// Candidate identity and raw measurements.
    pub candidate: Value,
    /// Atlas-derived measurements.
    pub measurements: Value,
    /// Atlas paired inference.
    pub inference: Value,
    /// Aggregate gates; no per-chapter rollback is represented here.
    pub gates: Vec<TrainingGate>,
    /// Reason when the evaluation is not ready.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}


/// Explicit request to initialize a fresh base-derived experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingExperimentRequest {
    /// Request schema id.
    pub schema: String,
    /// Stable experiment id.
    pub id: String,
    /// Base model path.
    pub base_model: String,
    /// Explicit fresh-adapter initialization fields, or null while deferred.
    #[serde(default)]
    pub adapter_init: Option<Value>,
    /// Training window manifest path.
    pub windows: String,
    /// Frozen validation manifest path.
    pub validation: String,
    /// Experiment head-store directory.
    pub head_store: String,
}

/// Registered fresh base-derived experiment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingExperiment {
    /// Experiment schema id.
    pub schema: String,
    /// Stable experiment id.
    pub id: String,
    /// Base model identity and digest.
    pub base_model: Value,
    /// Fresh adapter identity and digest.
    pub adapter: Value,
    /// Training window manifest path.
    pub windows: String,
    /// Frozen validation manifest path.
    pub validation: String,
    /// Experiment head-store directory.
    pub head_store: String,
    /// Fresh base-derived lineage.
    pub lineage: Value,
    /// Lifecycle state.
    pub status: String,
    /// Creation time in Unix seconds.
    pub created_at_unix_s: u64,
}

/// Explicit request to measure a frozen base validation baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingBaselineRequest {
    /// Request schema id.
    pub schema: String,
    /// Experiment id.
    pub experiment_id: String,
    /// Experiment head-store directory.
    pub head_store: String,
    /// Prism engine path.
    pub engine: String,
    /// Baseline output directory.
    pub out_dir: String,
}

/// Measured frozen base validation baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingBaseline {
    /// Baseline schema id.
    pub schema: String,
    /// Experiment id.
    pub experiment_id: String,
    /// Frozen validation manifest digest.
    pub validation_digest: String,
    /// Base model digest.
    pub model_sha256: String,
    /// Atlas NLL aggregate.
    pub nll: Value,
    /// Raw per-case readings.
    pub cases: Value,
    /// Raw executor receipt.
    pub receipt: Value,
}

/// Recorded aggregate candidate rejection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingRejection {
    /// Rejection schema id.
    pub schema: String,
    /// Rejected run id.
    pub run_id: String,
    /// Evaluation digest.
    pub evaluation_digest: String,
    /// Caller-supplied rejection reason.
    pub reason: String,
    /// Head digest at rejection time.
    pub head_digest: Option<String>,
    /// Rejection time in Unix seconds.
    pub created_at_unix_s: u64,
}

/// One training audit check.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingAuditCheck {
    /// Check name.
    pub name: String,
    /// Whether the check passed.
    pub ok: bool,
    /// Check details.
    pub details: Vec<String>,
}

/// Training experiment, run, evaluation, and head audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct TrainingAudit {
    /// Audit schema id.
    pub schema: String,
    /// Aggregate audit state.
    pub status: String,
    /// Ordered checks.
    pub checks: Vec<TrainingAuditCheck>,
    /// Experiment manifest when available.
    pub experiment: Option<Value>,
    /// Run receipt when available.
    pub run: Option<Value>,
    /// Evaluation when available.
    pub evaluation: Option<Value>,
    /// Current head when available.
    pub head: Option<Value>,
}
