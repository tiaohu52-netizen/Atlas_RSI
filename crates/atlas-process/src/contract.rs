//! Wire contract for externally recorded process evidence.
//!
//! Field names and serde representation follow the Python side: `wire.py` is the
//! cross-language authority for this module.
//!
//! Two representations are easy to get wrong: `EventKind` travels as a **bare
//! string** (`"state"` / `"intervention"`), and `ValuePayload` is an adjacent
//! tag, `{"kind": ..., "value": ...}`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Process run artifact id.
pub const SCHEMA_PROCESS_RUN: &str = "atlas.process_run/1";
/// Process event artifact id.
pub const SCHEMA_PROCESS_EVENT: &str = "atlas.process_event/1";

/// Immutable realization identity: which implementation produced the process.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RealizationRef {
    /// Model or implementation identity.
    pub model: String,
    /// Immutable revision identity (weights digest, commit, ...).
    pub revision: String,
    /// Interface digest, when the executor can state one.
    ///
    /// 缺失表示执行器没有声明接口摘要，不是「没有接口差异」。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interface_digest: Option<String>,
}

/// Declared observation context: what was asked, under which condition.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ObservationContext {
    /// Task or question family.
    pub task: String,
    /// Experimental condition, including any intervention arm.
    pub condition: String,
    /// Estimator that turned execution into readings.
    pub estimator: String,
    /// Declared observation scope.
    pub scope: String,
}

/// Who produced the evidence and how to re-check it.
///
/// `extra` 承载 `{"authority": "external_execution_record"}` 这类开放字段。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Provenance {
    /// Recorder identity.
    pub recorder: String,
    /// Command or invocation that produced the record.
    pub command: String,
    /// Digest of the raw execution record.
    pub evidence_digest: String,
    /// Open metadata; unknown keys survive round-trips.
    #[serde(default)]
    pub extra: Map<String, Value>,
}

/// One operation the external executor declares it can perform.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CapabilityDecl {
    /// Open operation name: record, snapshot, fork, replay, intervene, restore, ...
    pub operation: String,
    /// Whether the external executor declares support.
    pub supported: bool,
    /// Why a defined measurement cannot currently be executed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing_reason: Option<String>,
}

/// What fraction of a declared process is actually observable.
///
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct EventCoverage {
    /// Explicit observation window.
    pub window: String,
    /// Regions actually measured.
    pub observed_regions: Vec<String>,
    /// Unmeasured regions; these are not absent structures.
    pub unobserved_regions: Vec<String>,
    /// Whether the trace is sampled rather than complete.
    pub sampled: bool,
    /// Unobserved intervals or missing records.
    pub missing: Vec<String>,
}

/// A run of one implementation under one observation context.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProcessRun {
    /// Schema id; must equal [`SCHEMA_PROCESS_RUN`].
    pub schema: String,
    /// Stable run identity within the external record.
    pub id: String,
    /// Immutable realization identity.
    pub realization: RealizationRef,
    /// Declared observation context.
    pub context: ObservationContext,
    /// What the executor declares it can do; never an inference of what it did.
    #[serde(default)]
    pub capabilities: Vec<CapabilityDecl>,
    /// Which part of the process is observable.
    pub coverage: EventCoverage,
    /// Who produced this record.
    pub provenance: Provenance,
    /// Open run metadata (`state_reset`, `fork_of`, ...).
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// Event kind. `state` and `intervention` are conventional; the vocabulary is open.
///
/// `tests.rs` 又要求 `EventKind::Other("router_flux")` 原样往返。 因此这里手写 Serialize/Deserialize，而不是用 `#[serde(tag=...)]`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EventKind {
    /// A recorded state or output reading.
    State,
    /// An externally executed intervention.
    Intervention,
    /// Any other open kind name, preserved verbatim.
    Other(String),
}

impl Serialize for EventKind {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(match self {
            EventKind::State => "state",
            EventKind::Intervention => "intervention",
            EventKind::Other(name) => name.as_str(),
        })
    }
}

impl<'de> Deserialize<'de> for EventKind {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let name = String::deserialize(deserializer)?;
        Ok(match name.as_str() {
            "state" => EventKind::State,
            "intervention" => EventKind::Intervention,
            _ => EventKind::Other(name),
        })
    }
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for EventKind {
    fn schema_name() -> String {
        "EventKind".to_string()
    }

    fn json_schema(gen: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        // 开放字符串词表：与 atlas-core 的 `open_enum!` 一致，不写成封闭枚举。
        gen.subschema_for::<String>()
    }
}

/// How strongly an event's content is supported by evidence.
///
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(rename_all = "snake_case")]
pub enum EvidenceStatus {
    /// Directly recorded within the declared observation window.
    Observed,
    /// Compatible interpretation, not counterfactual proof.
    Inferred,
    /// Supported in a declared domain by counterfactual or analytic evidence.
    Validated,
    /// Existing evidence contradicts a previously declared claim.
    Contradicted,
    /// Current evidence cannot uniquely identify the object or relation.
    Undetermined,
}

/// A measured payload. Not every value supports subtraction.
///
/// 相邻标记必须与 Python 完全一致。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", content = "value", rename_all = "snake_case")]
pub enum ValuePayload {
    /// One scalar reading.
    Scalar(f64),
    /// One vector reading on a declared axis order.
    Vector(Vec<f64>),
    /// Structured reading; it is not subtractable without a declared functional.
    Structured(Value),
}

#[cfg(feature = "schema")]
impl schemars::JsonSchema for ValuePayload {
    fn schema_name() -> String {
        "ValuePayload".to_string()
    }

    fn json_schema(_gen: &mut schemars::gen::SchemaGenerator) -> schemars::schema::Schema {
        use schemars::schema::{InstanceType, ObjectValidation, Schema, SchemaObject};
        let kind = SchemaObject {
            instance_type: Some(InstanceType::String.into()),
            enum_values: Some(vec![
                Value::String("scalar".into()),
                Value::String("vector".into()),
                Value::String("structured".into()),
            ]),
            ..Default::default()
        };
        let mut object = ObjectValidation::default();
        object.properties.insert("kind".into(), Schema::Object(kind));
        // 载荷本身保持开放：`structured` 允许任意 JSON，不在 schema 层假装有类型。
        object.properties.insert("value".into(), Schema::Bool(true));
        object.required.insert("kind".into());
        object.required.insert("value".into());
        SchemaObject {
            instance_type: Some(InstanceType::Object.into()),
            object: Some(Box::new(object)),
            ..Default::default()
        }
        .into()
    }
}

/// One named measurement inside an event.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ValueObservation {
    /// Measured quantity name; unique within its event.
    pub quantity: String,
    /// Measurement unit; comparisons require equal units.
    pub unit: String,
    /// The measured payload. Not every value supports subtraction.
    pub value: ValuePayload,
    /// Measurement uncertainty or bound, if actually known.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
}

/// One recorded step of an external process.
///
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ProcessEvent {
    /// Schema id; must equal [`SCHEMA_PROCESS_EVENT`].
    pub schema: String,
    /// Stable event id within the run.
    pub id: String,
    /// Execution order; strictly increasing within a run.
    pub sequence: u64,
    /// Event kind.
    pub kind: EventKind,
    /// Events this one depends on, by id.
    #[serde(default)]
    pub predecessors: Vec<String>,
    /// Observed target (module, state slot, output).
    pub target: String,
    /// Coordinate frame of the target, when the executor can state one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Intervention identity, required for [`EventKind::Intervention`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub intervention: Option<String>,
    /// Measured quantities.
    #[serde(default)]
    pub observations: Vec<ValueObservation>,
    /// Evidence status of this event.
    pub evidence_status: EvidenceStatus,
    /// Pointer to the retained receipt, when one exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence_ref: Option<String>,
    /// Open metadata (`fresh_context`, `history_complete`, ...).
    #[serde(default)]
    pub meta: Map<String, Value>,
}
