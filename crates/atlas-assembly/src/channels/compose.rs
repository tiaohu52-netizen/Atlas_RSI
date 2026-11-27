//! Typed input resolution and DAG composition over the uniform operation interface.

use crate::{Catalog, Composition, CompositionResult, InputValue, ResultStatus, StepReceipt, TypedValue};
use atlas_store::Store;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};

fn unknown_operation(id: &str) -> crate::Operation {
    crate::Operation {
        id: id.into(), component: "unknown".into(), version: "0".into(), inputs: vec![],
        constraints: vec![],
        output: crate::Port { name: "output".into(), schema: "unknown".into(), description: "unknown".into(), required: true },
        deterministic: true, read_only: true, availability: crate::Availability::Unavailable, missing: None,
    }
}

/// Resolve inline/store/extract/missing inputs without making missing a null value.
pub struct Resolver<'a> {
    store: Option<&'a Store>,
    globals: &'a BTreeMap<String, InputValue>,
    steps: &'a BTreeMap<String, TypedValue>,
}

impl<'a> Resolver<'a> {
    /// Bind optional artifact storage and already computed values.
    pub fn new(store: Option<&'a Store>, globals: &'a BTreeMap<String, InputValue>, steps: &'a BTreeMap<String, TypedValue>) -> Self {
        Self { store, globals, steps }
    }

    /// Resolve one input. The expected port schema is checked by the catalog.
    pub fn resolve(&self, input: &InputValue) -> Result<TypedValue, crate::AssemblyIssue> {
        match input {
            InputValue::Inline { value } => Ok(value.clone()),
            InputValue::Artifact { object, schema } => {
                let store = self.store.ok_or_else(|| issue("needs_store", object, "artifact input requires an Atlas store", "pass --store to the assembly command"))?;
                let digest = object.strip_prefix("sha256:").unwrap_or(object);
                let value = store.get_json::<Value>(&atlas_store::digest_of(digest)).map_err(|error| issue("missing_artifact", object, error.to_string(), "materialize or bind the required artifact"))?;
                Ok(TypedValue { schema: schema.clone(), value })
            }
            InputValue::Named { name, schema } => {
                let value = self.named(name)?;
                if &value.schema != schema {
                    return Err(issue("schema_mismatch", name, format!("named value has schema {}, expected {}", value.schema, schema), "declare the actual schema or add an explicit adapter"));
                }
                Ok(value)
            }
            InputValue::Step { step, pointer, schema } => {
                let source = self.steps.get(step).ok_or_else(|| issue("unresolved_binding", step, "step output is not ready", "run the producing step first; do not treat a missing result as a value"))?;
                if pointer.is_empty() && &source.schema != schema {
                    return Err(issue("schema_mismatch", step, format!("step output has schema {}, expected {}", source.schema, schema), "declare the actual schema or add an explicit adapter"));
                }
                let value = if pointer.is_empty() {
                    source.value.clone()
                } else {
                    source.value.pointer(pointer).cloned().ok_or_else(|| issue("missing_pointer", pointer, "JSON Pointer does not resolve in step output", "check the producing operation's output schema"))?
                };
                Ok(TypedValue { schema: schema.clone(), value })
            }
            InputValue::Extract { source, pointer, schema } => {
                let source = self.resolve(source)?;
                if pointer.is_empty() && &source.schema != schema {
                    return Err(issue("schema_mismatch", "schema", format!("source value has schema {}, expected {}", source.schema, schema), "declare the actual schema or add an explicit adapter"));
                }
                let value = source.value.pointer(pointer).cloned().ok_or_else(|| issue("missing_pointer", pointer, "JSON Pointer does not resolve in the source value", "check the source schema and output path; do not invent null"))?;
                Ok(TypedValue { schema: schema.clone(), value })
            }
            InputValue::Missing { schema: _, reason } => Err(issue("missing_input", "input", format!("input is explicitly missing: {reason}"), "supply the named evidence or retain the missing result")),
        }
    }

    /// Resolve a named binding, keeping the binding name (not the reason text) in the issue path.
    pub fn resolve_named(&self, name: &str, input: &InputValue) -> Result<TypedValue, crate::AssemblyIssue> {
        match input {
            InputValue::Missing { schema: _, reason } => Err(issue("missing_input", name, format!("input is explicitly missing: {reason}"), "supply the named evidence or retain the missing result")),
            _ => self.resolve(input),
        }
    }

    /// Resolve a global name or a step result by its local id.
    pub fn named(&self, name: &str) -> Result<TypedValue, crate::AssemblyIssue> {
        if let Some(input) = self.globals.get(name) {
            return self.resolve_named(name, input);
        }
        self.steps.get(name).cloned().ok_or_else(|| issue("unresolved_binding", name, "name is neither a global input nor a completed step output", "declare the binding and run its dependencies first"))
    }
}

/// Execute a DAG composition; ready steps are retained when later steps are missing.
pub fn compose(catalog: &Catalog, store: Option<&Store>, composition: &Composition) -> CompositionResult {
    if composition.schema != crate::SCHEMA_COMPOSITION {
        return CompositionResult {
            schema: crate::SCHEMA_COMPOSITION_RESULT.into(),
            id: composition.id.clone(),
            steps: vec![StepReceipt {
                id: "composition".into(),
                result: crate::OperationResult {
                    schema: crate::SCHEMA_OPERATION_RESULT.into(),
                    operation: "composition".into(),
                    status: ResultStatus::Error,
                    output: None,
                    issues: vec![issue("schema_mismatch", "schema", format!("expected atlas.assembly.composition/1, got {}", composition.schema), "use the composition schema generated by the assembly catalog")],
                    provenance: Value::Null,
                },
            }],
            outputs: BTreeMap::new(),
            complete: false,
        };
    }
    let mut completed = BTreeMap::new();
    let mut receipts = Vec::new();
    let mut blocked = BTreeSet::new();
    let mut seen = BTreeSet::new();
    for step in &composition.steps {
        if !seen.insert(step.id.as_str()) {
            let result = crate::adapters::adapter::failure(&unknown_operation(&step.operation), ResultStatus::Error, "duplicate_step", &step.id, "composition has duplicate step ids", "give each step a unique stable id");
            return CompositionResult { schema: crate::SCHEMA_COMPOSITION_RESULT.into(), id: composition.id.clone(), steps: vec![StepReceipt { id: step.id.clone(), result }], outputs: BTreeMap::new(), complete: false };
        }
    }
    let mut pending: Vec<_> = composition.steps.iter().collect();
    // Explicit inputs may refer to global values or completed step outputs.
    // Scheduling discovers missing dependencies without pretending they are values.
    while !pending.is_empty() {
        let before = pending.len();
        let mut deferred = Vec::new();
        for step in pending {
            if blocked.contains(&step.id) {
                continue;
            }
            let resolver = Resolver::new(store, &composition.inputs, &completed);
            let mut inputs = BTreeMap::new();
            let mut failure = None;
            for (name, input) in &step.inputs {
                match resolver.resolve_named(name, input) {
                    Ok(value) => { inputs.insert(name.clone(), value); }
                    Err(issue) => { failure = Some(issue); break; }
                }
            }
            if let Some(issue) = failure {
                if issue.code == "unresolved_binding" {
                    deferred.push(step);
                    continue;
                }
                let operation = catalog.operation(&step.operation).cloned().unwrap_or_else(|| unknown_operation(&step.operation));
                let result = crate::adapters::adapter::failure(&operation, if issue.code == "missing_input" || issue.code == "missing_artifact" || issue.code == "needs_store" { ResultStatus::NeedsInput } else { ResultStatus::Error }, &issue.code, &issue.path, issue.message, &issue.unlock);
                receipts.push(StepReceipt { id: step.id.clone(), result });
                blocked.insert(step.id.clone());
                continue;
            }
            let result = catalog.invoke_with_store(&step.operation, &inputs, store);
            if result.status == ResultStatus::Ready {
                if let Some(output) = &result.output {
                    completed.insert(step.id.clone(), output.clone());
                }
            } else {
                blocked.insert(step.id.clone());
            }
            receipts.push(StepReceipt { id: step.id.clone(), result });
        }
        if deferred.len() == before {
            for step in deferred {
                let operation = catalog.operation(&step.operation).cloned().unwrap_or_else(|| unknown_operation(&step.operation));
                let result = crate::adapters::adapter::failure(&operation, ResultStatus::NeedsInput, "unresolved_binding", &step.id, "step dependencies cannot be resolved", "bind a global value or an earlier ready step; do not hide missing evidence");
                receipts.push(StepReceipt { id: step.id.clone(), result });
                blocked.insert(step.id.clone());
            }
            break;
        }
        pending = deferred;
    }

    let outputs = composition.outputs.iter().filter_map(|id| completed.get(id).map(|value| (id.clone(), value.clone()))).collect();
    let complete = composition.steps.iter().all(|step| receipts.iter().any(|receipt| receipt.id == step.id && receipt.result.status == ResultStatus::Ready))
        && composition.outputs.iter().all(|id| completed.contains_key(id));
    CompositionResult { schema: crate::SCHEMA_COMPOSITION_RESULT.into(), id: composition.id.clone(), steps: receipts, outputs, complete }
}

/// Stable digest for typed values and provenance. It is not a semantic identity.
pub fn digest_typed(value: &TypedValue) -> String {
    let encoded = serde_json::to_vec(value).expect("typed value serializes");
    format!("sha256:{}", hex::encode(Sha256::digest(encoded)))
}

/// Construct a typed inline value.
pub fn inline(schema: &str, value: Value) -> InputValue {
    InputValue::Inline { value: TypedValue { schema: schema.into(), value } }
}

/// Extract an output with a typed JSON Pointer.
pub fn extract(source: InputValue, pointer: &str, schema: &str) -> InputValue {
    InputValue::Extract { source: Box::new(source), pointer: pointer.into(), schema: schema.into() }
}

fn issue(code: &str, path: &str, message: impl Into<String>, unlock: &str) -> crate::AssemblyIssue {
    crate::AssemblyIssue { code: code.into(), path: path.into(), message: message.into(), unlock: unlock.into() }
}