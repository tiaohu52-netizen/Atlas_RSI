//! Shared component channel protocol and compute envelope adapters.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use atlas_compute::{ComputationDispatch, ComputationResult, OutputResult};
use crate::*;

/// A value availability state used by the unified component protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ValueState {
    /// A value is present and may be consumed.
    Ready,
    /// A value is expected but not currently available.
    Missing,
    /// The producer could not determine a value from its evidence.
    Undetermined,
    /// Producing the value failed with a typed component error.
    Error,
}

/// A typed value transported between component channels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ValueEnvelope {
    /// Schema id of the envelope.
    pub schema: String,
    /// Availability state; absence is never encoded as a successful null.
    pub state: ValueState,
    /// Typed value when state is `ready`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<TypedValue>,
    /// Reproducible derivation, when the producer can provide one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<atlas_compute::Derivation>,
    /// Independent execution witness, when one exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub receipt: Option<atlas_compute::ExecutionReceipt>,
    /// Why a non-ready value can be unlocked.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

/// A message sent over a named component channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChannelMessage {
    /// Schema id of the message.
    pub schema: String,
    /// Channel carrying this message.
    pub channel: String,
    /// Idempotency or correlation identity.
    pub id: String,
    /// Operation addressed by the message.
    pub operation: String,
    /// Named input values.
    #[serde(default)]
    pub inputs: BTreeMap<String, ValueEnvelope>,
    /// Named output values, populated in responses.
    #[serde(default)]
    pub outputs: BTreeMap<String, ValueEnvelope>,
    /// Open message metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// A claim about a component capability and its evidence boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CapabilityClaim {
    /// Stable claim identity.
    pub id: String,
    /// Component making the claim.
    pub component: String,
    /// Claimed operation, if scoped to one operation.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operation: Option<String>,
    /// Declared input ports.
    #[serde(default)]
    pub inputs: Vec<Port>,
    /// Declared output port.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<Port>,
    /// Authority boundary stated by the component.
    pub authority: String,
    /// Evidence receipt ids supporting this claim.
    #[serde(default)]
    pub evidence: Vec<String>,
}

/// A receipt binding an emitted value to derivation and execution provenance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct EvidenceReceipt {
    /// Schema id of the receipt.
    pub schema: String,
    /// Stable receipt identity.
    pub id: String,
    /// Component that produced the evidence.
    pub producer: String,
    /// Emitted evidence value, when available.
    pub value: ValueEnvelope,
    /// Reproducible derivation, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub derivation: Option<atlas_compute::Derivation>,
    /// Independent execution witness, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub execution: Option<atlas_compute::ExecutionReceipt>,
}

/// A typed error carried by a component response.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComponentError {
    /// Machine-readable error code.
    pub code: String,
    /// Human-readable diagnostic.
    pub message: String,
    /// Whether retrying the same request may succeed.
    pub retryable: bool,
    /// Location in the request or channel contract.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub path: Option<String>,
    /// Structured error details.
    #[serde(default)]
    pub details: BTreeMap<String, Value>,
}

/// A versioned contract for one component channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ChannelContract {
    /// Schema id of the contract.
    pub schema: String,
    /// Stable channel identity.
    pub channel: String,
    /// Contract version.
    pub version: String,
    /// Input ports accepted by the channel.
    #[serde(default)]
    pub inputs: Vec<Port>,
    /// Output ports emitted by the channel.
    #[serde(default)]
    pub outputs: Vec<Port>,
    /// Delivery semantics, such as `request_response` or `stream`.
    pub delivery: String,
    /// Reliability and ordering guarantees.
    #[serde(default)]
    pub guarantees: Vec<String>,
}

/// The common wire envelope for component requests and responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ComponentEnvelope {
    /// Schema id of the envelope.
    pub schema: String,
    /// Component identity.
    pub component: String,
    /// Component protocol version.
    pub version: String,
    /// Message carried by this envelope.
    pub message: ChannelMessage,
    /// Capabilities asserted for this interaction.
    #[serde(default)]
    pub capabilities: Vec<CapabilityClaim>,
    /// Evidence receipts attached to the interaction.
    #[serde(default)]
    pub evidence: Vec<EvidenceReceipt>,
    /// Typed component error for failed interactions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<ComponentError>,
    /// Open envelope metadata.
    #[serde(default)]
    pub extensions: BTreeMap<String, Value>,
}

/// Conversion helpers for compute artifacts and the shared component protocol.
///
/// The original compute JSON is retained under `extensions["compute"]`; the
/// typed channel fields are an index for consumers and cannot lose derivation,
/// receipt, status, identity, or provenance information.
pub trait ComputeEnvelopeExt {
    /// Convert this compute artifact to a versioned component envelope.
    fn to_component_envelope(&self) -> ComponentEnvelope;
}

impl ComputeEnvelopeExt for OutputResult {
    fn to_component_envelope(&self) -> ComponentEnvelope {
        output_result_envelope(self)
    }
}

impl ComputeEnvelopeExt for ComputationDispatch {
    fn to_component_envelope(&self) -> ComponentEnvelope {
        computation_dispatch_envelope(self)
    }
}

impl ComputeEnvelopeExt for ComputationResult {
    fn to_component_envelope(&self) -> ComponentEnvelope {
        computation_result_envelope(self)
    }
}

/// Convert one compute output while preserving its complete legacy JSON.
pub fn output_result_envelope(output: &OutputResult) -> ComponentEnvelope {
    let payload = serde_json::to_value(output).expect("OutputResult is serializable");
    let state = match output.status.as_str() {
        "ok" => ValueState::Ready,
        "undetermined" => ValueState::Undetermined,
        "error" => ValueState::Error,
        _ => ValueState::Missing,
    };
    let value = output.value.as_ref().map(|value| TypedValue {
        schema: SCHEMA_VALUE_JSON.into(),
        value: serde_json::to_value(value).expect("compute value is serializable"),
    });
    let mut extensions = BTreeMap::new();
    extensions.insert("compute".into(), payload);
    extensions.insert("status".into(), serde_json::to_value(&output.status).expect("status is serializable"));
    extensions.insert("identity".into(), serde_json::json!({
        "id": output.id, "quantity": output.quantity, "pathway": output.pathway,
        "scope": output.scope, "unit": output.unit, "estimator": output.estimator,
        "model": output.model, "corpus": output.corpus, "condition": output.condition,
        "variable": output.variable, "task": output.task, "frame": output.frame,
        "level": output.level,
    }));
    let message = ChannelMessage {
        schema: SCHEMA_CHANNEL_MESSAGE.into(), channel: "compute.output".into(),
        id: output.id.clone(), operation: "compute.output_result".into(),
        inputs: BTreeMap::new(),
        outputs: [(output.id.clone(), ValueEnvelope {
            schema: SCHEMA_VALUE_ENVELOPE.into(), state, value,
            derivation: output.derivation.clone(), receipt: None, reason: output.reason.clone(),
        })].into_iter().collect(),
        extensions,
    };
    ComponentEnvelope {
        schema: SCHEMA_COMPONENT_ENVELOPE.into(), component: "atlas-compute".into(),
        version: "1".into(), message, capabilities: Vec::new(), evidence: Vec::new(),
        error: None, extensions: BTreeMap::new(),
    }
}

/// Convert a dispatch artifact without changing `atlas.computation_dispatch/2` JSON.
pub fn computation_dispatch_envelope(dispatch: &ComputationDispatch) -> ComponentEnvelope {
    compute_artifact_envelope("compute.dispatch", "compute.computation_dispatch", &dispatch.schema, &dispatch.computation.id, dispatch)
}

/// Convert a result artifact and index every output on the shared channel.
pub fn computation_result_envelope(result: &ComputationResult) -> ComponentEnvelope {
    let mut envelope = compute_artifact_envelope("compute.result", "compute.computation_result", &result.schema, &result.computation, result);
    envelope.message.extensions.insert("status".into(), serde_json::to_value(&result.status).expect("status is serializable"));
    envelope.message.extensions.insert("provenance".into(), serde_json::to_value(&result.provenance).expect("provenance is serializable"));
    envelope.message.outputs = result.outputs.iter().map(|output| {
        let mut item = output_result_envelope(output).message.outputs.into_values().next().expect("output envelope");
        item.receipt = result.provenance.receipt.clone();
        (output.id.clone(), item)
    }).collect();
    envelope
}

fn compute_artifact_envelope<T: serde::Serialize>(channel: &str, operation: &str, schema: &str, id: &str, artifact: &T) -> ComponentEnvelope {
    let mut extensions: BTreeMap<String, Value> = BTreeMap::new();
    extensions.insert("compute".into(), serde_json::to_value(artifact).expect("compute artifact is serializable"));
    let message = ChannelMessage {
        schema: SCHEMA_CHANNEL_MESSAGE.into(), channel: channel.into(), id: id.into(), operation: operation.into(),
        inputs: BTreeMap::new(), outputs: BTreeMap::new(), extensions: {
            let mut values = BTreeMap::new();
            values.insert("artifact_schema".into(), Value::String(schema.into()));
            values.insert("compute".into(), extensions.remove("compute").expect("compute payload"));
            values
        },
    };
    ComponentEnvelope { schema: SCHEMA_COMPONENT_ENVELOPE.into(), component: "atlas-compute".into(), version: "1".into(), message, capabilities: Vec::new(), evidence: Vec::new(), error: None, extensions: BTreeMap::new() }
}
