//! Wire contract shared with `atlas_runtime.compute_providers`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

#[derive(Debug, Clone, Serialize, Deserialize)]
/// One capability invocation: request identity, the capability to run, and the caller-supplied payload.
pub struct ComputeRequest {
    /// Caller-assigned request identity, echoed into `ComputeResult.request_id` so a reply can be matched to its request.
    pub id: String,
    /// Dotted capability name the dispatcher routes on, such as `interval.evaluate` or `dag.execute`.
    pub capability: String,
    #[serde(default)]
    /// Capability-specific input object; each capability reads the named keys it requires and reports absent or mistyped keys as issues.
    pub inputs: Map<String, Value>,
    #[serde(default)]
    /// Capability-specific parameters validated per capability rather than globally; interval evaluation reads `dps` here.
    pub params: Map<String, Value>,
    #[serde(default)]
    /// Caller provenance object, copied verbatim into the reply and extended with the provider's backend and primitive keys.
    pub provenance: Map<String, Value>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
/// Terminal status of one computation; the snake_case wire names are part of the contract with the Python runtime.
pub enum ComputeStatus {
    /// A value was computed and is carried in the result value.
    Ready,
    /// Input was absent or malformed, so no value was produced.
    NeedsInput,
    /// The quantity needs a payload-backed measurement that this crate does not perform.
    NeedsBackend,
    /// A mathematical precondition does not hold, so no value can be asserted.
    Undetermined,
    /// Contract violation or evaluation failure, reported as a named issue.
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// One named diagnostic explaining why a computation did not reach the ready status.
pub struct ComputeIssue {
    /// Machine-readable issue kind such as `invalid_input`, `duplicate_node` or `execution_failure`; callers branch on this value.
    pub kind: String,
    /// Human-readable detail; free text that callers do not parse.
    pub message: String,
    #[serde(flatten)]
    /// Extra structured fields flattened into the issue object, for example the id of the node that failed.
    pub details: Map<String, Value>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
/// Reply to exactly one compute request: terminal status, its value, and the provenance chain.
pub struct ComputeResult {
    /// Copy of the originating request id; the only key that ties a reply to its request.
    pub request_id: String,
    /// Provider that produced this reply; the unresolved provider stands in when no provider serves the capability.
    pub provider_id: String,
    /// Copy of the requested capability name so the reply is self-describing.
    pub capability: String,
    /// Terminal status; the value is present exactly when this status is ready.
    pub status: ComputeStatus,
    /// Capability-defined payload, absent for every status other than ready.
    pub value: Option<Value>,
    /// Evidence level of the produced value, from declared-input facts up to the unresolved level.
    pub evidence_level: String,
    /// Input provenance extended with the provider's own backend and primitive tags.
    pub provenance: Map<String, Value>,
    /// Diagnostics of the failed path; empty when the computation returned the ready status.
    pub issues: Vec<ComputeIssue>,
}

impl ComputeRequest {
    /// Build the failure reply for this request: no value, one issue carrying the kind and message, and the caller provenance preserved.
    pub fn issue(
        &self,
        provider_id: &str,
        status: ComputeStatus,
        kind: &str,
        message: impl Into<String>,
    ) -> ComputeResult {
        ComputeResult {
            request_id: self.id.clone(),
            provider_id: provider_id.to_string(),
            capability: self.capability.clone(),
            status,
            value: None,
            evidence_level: "P4".to_string(),
            provenance: self.provenance.clone(),
            issues: vec![ComputeIssue {
                kind: kind.to_string(),
                message: message.into(),
                details: Map::new(),
            }],
        }
    }
}

/// Resolve the provider id and evidence level serving a capability name; an unknown name maps to the unresolved provider at the lowest evidence level.
pub fn provider_for(capability: &str) -> (&'static str, &'static str) {
    match capability {
        "interval.evaluate" => ("atlas.nonlinear.interval", "P1"),
        "artifact.profile" | "json.pointer" => ("atlas.unstructured.artifact", "P0"),
        "dag.execute" => ("atlas.structural.dag", "P0"),
        "oracle.study" => ("atlas.structural.oracle", "P0"),
        _ => ("<unresolved>", "P4"),
    }
}
