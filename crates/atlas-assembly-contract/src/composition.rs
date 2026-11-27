//! Portable multi-step composition contracts.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use crate::*;

/// A DAG composition step. Steps execute only from explicit named bindings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CompositionStep {
    /// Local step id.
    pub id: String,
    /// Operation invoked by this step.
    pub operation: String,
    /// Named input sources; composition resolves these before invocation.
    pub inputs: BTreeMap<String, InputValue>,
}

/// A typed, reusable multi-step computation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct Composition {
    /// Schema id.
    pub schema: String,
    /// Stable composition id.
    pub id: String,
    /// Global input values keyed by name.
    #[serde(default)]
    pub inputs: BTreeMap<String, InputValue>,
    /// Ordered steps. Later bindings may reference earlier outputs.
    pub steps: Vec<CompositionStep>,
    /// Which step outputs are retained in the composition result.
    pub outputs: Vec<String>,
}

/// Ready step result and all provenance needed for a replay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct StepReceipt {
    /// Local step id.
    pub id: String,
    /// Operation result, including a missing/unavailable result.
    pub result: OperationResult,
}

/// Result of executing a typed composition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CompositionResult {
    /// Schema id.
    pub schema: String,
    /// Composition id.
    pub id: String,
    /// Every step's result, including partial results.
    pub steps: Vec<StepReceipt>,
    /// Selected outputs keyed by step id.
    pub outputs: BTreeMap<String, TypedValue>,
    /// True only when all requested steps are ready.
    pub complete: bool,
}

impl CompositionResult {
    /// Convert the composition result into the shared component protocol envelope.
    pub fn to_component_envelope(&self, component: impl Into<String>, version: impl Into<String>) -> ComponentEnvelope {
        let status = if self.complete { ResultStatus::Ready } else { ResultStatus::NeedsInput };
        let mut envelope = OperationResult {
            schema: SCHEMA_OPERATION_RESULT.into(),
            operation: self.id.clone(),
            status,
            output: Some(TypedValue { schema: SCHEMA_COMPOSITION_RESULT.into(), value: serde_json::to_value(self).expect("composition result serializes") }),
            issues: Vec::new(),
            provenance: serde_json::json!({
                "composition": self.id,
                "complete": self.complete,
                "steps": self.steps.iter().map(|step| serde_json::json!({"id": step.id, "status": step.result.status, "provenance": step.result.provenance})).collect::<Vec<_>>(),
                "evidence": self.steps.iter().flat_map(|step| step.result.provenance.get("evidence").and_then(Value::as_array).cloned().unwrap_or_default()).collect::<Vec<_>>(),
            }),
        };
        if !self.complete {
            envelope.issues.push(AssemblyIssue { code: "composition_incomplete".into(), path: self.id.clone(), message: "composition did not produce all requested outputs".into(), unlock: "supply the missing inputs or resolve blocked steps".into() });
        }
        envelope.to_component_envelope(component, version)
    }
}

/// A composition promoted to a registered, versioned operation.///
/// The definition is data: it declares the public ports, the DAG, and the
/// operation versions it was registered against. Execution still goes through
/// `atlas-assembly` and preserves every inner step receipt.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct CompositionDefinition {
    /// Schema id.
    pub schema: String,
    /// Globally stable operation id.
    pub id: String,
    /// Operation contract version.
    pub version: String,
    /// Public input ports. Each port name is a global binding used by steps.
    pub inputs: Vec<Port>,
    /// Ordered DAG steps.
    pub steps: Vec<CompositionStep>,
    /// Step ids whose outputs are retained.
    pub outputs: Vec<String>,
    /// Operation versions resolved at registration time.
    #[serde(default)]
    pub locked_operations: BTreeMap<String, String>,
    /// Declared typed terminal value: the composition is a **producer of that schema**,
    /// not only of the FC1 result envelope.
    ///
    /// This is the edge that lets a crystallized path re-enter `capability plan`,
    /// `capability closure` and `capability discover`: a composition without a declared
    /// typed output produces `atlas.composition_result/1`, which no domain consumer eats.
    /// The step receipts stay in the operation provenance either way.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typed_output: Option<TypedOutput>,
}

/// One step whose value is the composition's typed output.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, schemars::JsonSchema)]
pub struct TypedOutput {
    /// Step id providing the value; must also appear in `outputs`.
    pub step: String,
    /// Schema the invoking operation declares and returns.
    pub schema: String,
}

impl CompositionDefinition {
    /// Validate the structural contract that does not require the live catalog.
    pub fn validate(&self) -> Result<(), Vec<String>> {
        let mut errors = Vec::new();
        if self.schema != SCHEMA_COMPONENT_DEFINITION {
            errors.push(format!(
                "schema 必须是 {SCHEMA_COMPONENT_DEFINITION}，得到 {}",
                self.schema
            ));
        }
        if self.id.trim().is_empty() {
            errors.push("id 不能为空".into());
        }
        if self.version.trim().is_empty() {
            errors.push("version 不能为空".into());
        }
        if self.outputs.is_empty() {
            errors.push("outputs 不能为空：组合 operation 必须保留至少一个输出".into());
        }
        let mut input_names = BTreeSet::new();
        for port in &self.inputs {
            if port.name.trim().is_empty() {
                errors.push("input port 的 name 不能为空".into());
            }
            if !input_names.insert(port.name.as_str()) {
                errors.push(format!("input port `{}` 重复", port.name));
            }
            if port.schema.trim().is_empty() {
                errors.push(format!("input port `{}` 的 schema 不能为空", port.name));
            }
        }
        let mut step_ids = BTreeSet::new();
        for step in &self.steps {
            if step.id.trim().is_empty() {
                errors.push("step id 不能为空".into());
            }
            if !step_ids.insert(step.id.as_str()) {
                errors.push(format!("step `{}` 重复", step.id));
            }
            if step.operation.trim().is_empty() {
                errors.push(format!("step `{}` 的 operation 不能为空", step.id));
            }
        }
        for output in &self.outputs {
            if !step_ids.contains(output.as_str()) {
                errors.push(format!("output `{output}` 不是已声明的 step"));
            }
        }
        for (operation, version) in &self.locked_operations {
            if version.trim().is_empty() {
                errors.push(format!("locked operation `{operation}` 的 version 不能为空"));
            }
        }
        if let Some(typed) = &self.typed_output {
            if typed.step.trim().is_empty() {
                errors.push("typed_output.step 不能为空".into());
            } else if !self.outputs.iter().any(|output| output == &typed.step) {
                errors.push(format!(
                    "typed_output.step `{}` 不在 outputs 里：类型化输出必须是被保留的输出",
                    typed.step
                ));
            }
            if typed.schema.trim().is_empty() {
                errors.push("typed_output.schema 不能为空；不声明就等于不类型化".into());
            }
        }
        if errors.is_empty() {
            Ok(())
        } else {
            Err(errors)
        }
    }

    /// Materialize the portable composition with concrete global inputs.
    pub fn to_composition(&self, inputs: BTreeMap<String, TypedValue>) -> Composition {
        Composition {
            schema: SCHEMA_COMPOSITION.into(),
            id: self.id.clone(),
            inputs: inputs
                .into_iter()
                .map(|(name, value)| (name, InputValue::Inline { value }))
                .collect(),
            steps: self.steps.clone(),
            outputs: self.outputs.clone(),
        }
    }

    /// Operation descriptor exposed through the catalog.
    ///
    /// With a declared `typed_output` the operation is declared as a producer of that
    /// schema, so planners and closure see the composition as a path to a domain value.
    /// Without one it produces the FC1 envelope.
    pub fn operation(&self) -> Operation {
        let (schema, description) = match &self.typed_output {
            Some(typed) => (
                typed.schema.clone(),
                format!(
                    "组合的类型化终值（step `{}`）：逐步收据与 evidence 在 provenance 里",
                    typed.step
                ),
            ),
            None => (
                SCHEMA_COMPOSITION_RESULT.into(),
                "组合执行结果：逐 step 收据、保留输出与 complete 标志".into(),
            ),
        };
        Operation {
            id: self.id.clone(),
            component: "composition".into(),
            version: self.version.clone(),
            inputs: self.inputs.clone(),
            constraints: Vec::new(),
            output: Port {
                name: if self.typed_output.is_some() {
                    "value".into()
                } else {
                    "result".into()
                },
                schema,
                description,
                required: true,
            },
            deterministic: true,
            read_only: true,
            availability: Availability::Ready,
            missing: None,
        }
    }
}
