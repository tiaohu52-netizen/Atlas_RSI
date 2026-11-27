//! Local unit declarations, evaluation, transport and composition.
//!
//! The contracts in this module are deliberately evidence-shaped: a unit result
//! carries its full [`ValueIdentity`] and region, a transport may only compare
//! `ok` results through a validated mapping, and a composition may only expose
//! a value while every non-composable state stays explicit.

mod composition;
mod evaluate;
mod transport;

use std::collections::BTreeMap;

use atlas_core::identity::ValueIdentity;
use atlas_core::{OpenName, Unit};
use atlas_space::UnitDecl;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

pub use self::composition::compose_units;
pub use self::evaluate::evaluate_unit;
pub use self::transport::transport_unit;

/// Unit evaluation request contract id.
pub const SCHEMA_UNIT_EVALUATE_REQUEST: &str = "atlas.unit_evaluate_request/1";
/// Unit evaluation result contract id.
pub const SCHEMA_UNIT_RESULT: &str = "atlas.unit_result/1";
/// Unit transport request contract id.
pub const SCHEMA_UNIT_TRANSPORT_REQUEST: &str = "atlas.unit_transport_request/1";
/// Unit transport result contract id.
pub const SCHEMA_UNIT_TRANSPORT: &str = "atlas.unit_transport/1";
/// Unit composition request contract id.
pub const SCHEMA_UNIT_COMPOSITION_REQUEST: &str = "atlas.unit_composition_request/1";
/// Unit composition result contract id.
pub const SCHEMA_UNIT_COMPOSITION: &str = "atlas.unit_composition/1";

/// Declared observation functional for a unit evaluation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationFn {
    /// Quantity name; must match the unit declaration.
    pub quantity: String,
    /// Quantity unit; must match the unit declaration.
    pub unit: Unit,
    /// Estimator name (open vocabulary). It resolves against the shipped
    /// formula library as `estimator_<name>` (declared in
    /// `crates/atlas-formula/formulas/estimator.atlas`); a name without such a
    /// formula yields the deferred `undetermined` state, never a default
    /// aggregate. Adding an estimator is one formula line, not a Rust edit.
    pub estimator: String,
}

/// One measured signal for a region entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitSignal {
    /// Measured value.
    pub value: f64,
    /// Unit of the value.
    pub unit: Unit,
    /// Estimator that produced the value.
    pub estimator: String,
    /// Open provenance; must be able to point back to the source record.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Request: a unit declaration, an explicit observation functional and measured
/// signals keyed by region entity id.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitEvaluateRequest {
    /// Schema id.
    pub schema: String,
    /// Unit declaration.
    pub unit: UnitDecl,
    /// Observation functional declaration.
    pub observation_fn: ObservationFn,
    /// Measured signals keyed by region entity id.
    #[serde(default)]
    pub signals: BTreeMap<String, UnitSignal>,
    /// Optional baseline signals under the same unit and observation functional.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub baseline: Option<BTreeMap<String, UnitSignal>>,
}

/// The observed functional difference, when the baseline and signals exist.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitResponse {
    /// `Q(f_U ∘ I) − Q(f_U)`.
    pub value: f64,
    /// Baseline observation `Q(f_U)`.
    pub reference: f64,
    /// Optional uncertainty.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty: Option<f64>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Result of evaluating one local unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitResult {
    /// Schema id.
    pub schema: String,
    /// Unit id.
    pub unit_id: String,
    /// `ok` / `partial` / `needs_backend` / `undetermined` / `error`.
    pub status: String,
    /// Full value identity. It is part of the result so downstream operations
    /// never have to re-derive an identity from a name.
    pub identity: ValueIdentity,
    /// Declared region at evaluation time.
    pub region: Vec<String>,
    /// Declared history window, when one exists.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_window: Option<OpenName>,
    /// Response, only when the declared functional was actually evaluated.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub response: Option<UnitResponse>,
    /// Region ids without a measured current signal.
    #[serde(default)]
    pub missing_signals: Vec<String>,
    /// Region ids without a measured baseline signal.
    #[serde(default)]
    pub missing_baseline: Vec<String>,
    /// Whether the unit declared an unobserved bypass.
    #[serde(default)]
    pub bypass_unresolved: bool,
    /// Why the result is not ok.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Declared mapping between two units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitTransport {
    /// Transport id.
    pub id: String,
    /// Source unit id.
    pub from_unit: String,
    /// Target unit id.
    pub to_unit: String,
    /// Open kind (`identity` / `linear_map` / `rotation` / `learned` / ...).
    pub kind: String,
    /// Validation evidence references.
    #[serde(default)]
    pub validation_refs: Vec<String>,
    /// `proposed` / `validated` / `invalidated`.
    pub status: String,
    /// Domain where the mapping is claimed.
    pub domain: String,
    /// Declared tolerance.
    pub tolerance: f64,
}

/// Request to compare two unit responses through a declared transport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitTransportRequest {
    /// Schema id.
    pub schema: String,
    /// Unit A.
    pub unit_a: UnitDecl,
    /// Unit B.
    pub unit_b: UnitDecl,
    /// Result A.
    pub result_a: UnitResult,
    /// Result B.
    pub result_b: UnitResult,
    /// Declared transport.
    pub transport: UnitTransport,
}

/// Result of a transport comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitTransportResult {
    /// Schema id.
    pub schema: String,
    /// Transport id.
    pub transport_id: String,
    /// Source unit id, echoed for audit.
    pub from_unit: String,
    /// Target unit id, echoed for audit.
    pub to_unit: String,
    /// `comparable` / `incomparable` / `undetermined`.
    pub status: String,
    /// Underlying comparison outcome.
    pub outcome: String,
    /// Absolute difference, when both sides have an `ok` response.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub difference: Option<f64>,
    /// Relative difference.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub relative_difference: Option<f64>,
    /// Why not a stronger status.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Comparison gaps.
    #[serde(default)]
    pub unexplained: Vec<String>,
    /// Domain declared by the transport.
    pub domain: String,
    /// Declared transport status (`proposed` / `validated` / `invalidated`).
    pub transport_status: String,
    /// Evidence references declared by the transport.
    #[serde(default)]
    pub validation_refs: Vec<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Declared composition of two units.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitComposition {
    /// Composition id.
    pub id: String,
    /// Binding description. It must state the composition assumption; an empty
    /// binding cannot justify adding responses.
    pub binding: String,
    /// Frame in which the composition is claimed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Coverage declaration.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage: Option<String>,
    /// Whether an interaction observation is required.
    #[serde(default)]
    pub interaction_required: bool,
    /// Tolerance used when a total observation is supplied. It is an input,
    /// never a default constant.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual_tolerance: Option<f64>,
}

/// Request to compose two unit responses.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitCompositionRequest {
    /// Schema id.
    pub schema: String,
    /// Unit A.
    pub unit_a: UnitDecl,
    /// Unit B.
    pub unit_b: UnitDecl,
    /// Composition declaration.
    pub composition: UnitComposition,
    /// Result A.
    pub result_a: UnitResult,
    /// Result B.
    pub result_b: UnitResult,
    /// Measured interaction term, when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<f64>,
    /// Optional measured total for the composed observation. When absent, the
    /// additive value is only a declared composition model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_observation: Option<f64>,
}

/// Additive composition result, with explicit residual accounting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitCompositionResult {
    /// Schema id.
    pub schema: String,
    /// Composition id.
    pub composition_id: String,
    /// `composable` / `interface_mismatch` / `frame_mismatch` /
    /// `bypass_unresolved` / `undetermined` / `error`.
    pub status: String,
    /// Combined response, only for `composable`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<f64>,
    /// Component A, B values.
    #[serde(default)]
    pub components: Vec<f64>,
    /// Interaction term, when supplied.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interaction: Option<f64>,
    /// Observations not explained by the additive model. An empty list means
    /// "none found in the supplied scope", never "the units are additive".
    #[serde(default)]
    pub unexplained_residual: Vec<String>,
    /// Explicit caveats about the composition assumption.
    #[serde(default)]
    pub warnings: Vec<String>,
    /// Why the result is not composable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// Open provenance.
    #[serde(default)]
    pub provenance: Map<String, Value>,
}

/// Build the identity shared by unit evaluation and transport.
pub(crate) fn unit_identity(unit: &UnitDecl, observation: &ObservationFn) -> ValueIdentity {
    ValueIdentity {
        quantity: Some(unit.observation_quantity.clone()),
        pathway: unit.kind.as_str().to_string(),
        scope: atlas_core::Scope::NotApplicable,
        unit: unit.observation_unit.clone(),
        estimator: observation.estimator.clone(),
        model: None,
        corpus: None,
        condition: unit.input_domain.clone(),
        variable: None,
        task: None,
        frame: None,
    }
}

/// Check that a result is still bound to the declared unit before it is
/// transported or composed. A matching `unit_id` alone is not enough.
pub(crate) fn result_binding_errors(result: &UnitResult, unit: &UnitDecl) -> Vec<String> {
    let mut errors = Vec::new();
    if result.unit_id != unit.id {
        errors.push(format!(
            "unit_id `{}` != `{}`",
            result.unit_id, unit.id
        ));
    }
    if result.region != unit.region {
        errors.push(format!(
            "region {:?} != {:?}",
            result.region, unit.region
        ));
    }
    if result.history_window != unit.history_window {
        errors.push("history_window 与 unit 声明不一致".into());
    }
    if result.identity.quantity.as_deref() != Some(unit.observation_quantity.as_str()) {
        errors.push("identity.quantity 与 unit 声明不一致".into());
    }
    if result.identity.unit != unit.observation_unit {
        errors.push("identity.unit 与 unit 声明不一致".into());
    }
    if result.identity.condition != unit.input_domain {
        errors.push("identity.condition 与 unit.input_domain 不一致".into());
    }
    if result.identity.pathway != unit.kind.as_str() {
        errors.push("identity.pathway 与 unit.kind 不一致".into());
    }
    if result.identity.estimator.trim().is_empty() {
        errors.push("identity.estimator 为空".into());
    }
    errors
}

/// Build a result frame shared by all statuses of one evaluation.
pub(crate) struct ResultFrame {
    pub unit_id: String,
    pub identity: ValueIdentity,
    pub region: Vec<String>,
    pub history_window: Option<OpenName>,
    pub bypass_unresolved: bool,
    pub provenance: Map<String, Value>,
}

impl ResultFrame {
    pub(crate) fn result(
        &self,
        status: &str,
        response: Option<UnitResponse>,
        missing_signals: Vec<String>,
        missing_baseline: Vec<String>,
        reason: Option<String>,
    ) -> UnitResult {
        UnitResult {
            schema: SCHEMA_UNIT_RESULT.into(),
            unit_id: self.unit_id.clone(),
            status: status.into(),
            identity: self.identity.clone(),
            region: self.region.clone(),
            history_window: self.history_window.clone(),
            response,
            missing_signals,
            missing_baseline,
            bypass_unresolved: self.bypass_unresolved,
            reason,
            provenance: self.provenance.clone(),
        }
    }
}
