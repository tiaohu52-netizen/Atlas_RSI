//! Declarative, version-bound projections from object ports to atlas-formula. Feature:
//! `math_methods` (`dep:atlas-formula`). No file I/O, private catalog or model execution.

mod binding;
mod evaluate;
mod numeric;
mod signature;
#[cfg(test)]
mod tests;

pub use atlas_assembly_contract::math_methods::*;
pub use signature::compatible_signatures;

use crate::{failure, Availability, Catalog, Component, ComponentAdapter, Operation, OperationResult, Port, ResultStatus, TypedValue};
use atlas_formula::Library;
use serde::Serialize;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

const SUPPORT_SOURCE: &str = include_str!("../data/math_methods.atlas");
const OWNER: &str = "math";

/// Additional sources installed with a method pack, also usable by a standalone computation.
pub fn additional_formula_sources(manifest: &MathMethodManifest) -> impl Iterator<Item = &str> + '_ {
    std::iter::once(SUPPORT_SOURCE).chain(manifest.formula_sources.iter().map(String::as_str))
}

/// Parse only the bundled declarations. `formula_sources` are inline source text, not paths.
pub fn bundled_manifest() -> Result<MathMethodManifest, String> {
    serde_json::from_str(include_str!("../data/math_methods.json")).map_err(|e| format!("bundled math methods: {e}"))
}

struct FormulaSet {
    library: Arc<Library>,
    digest: String,
}

fn formula_set(manifest: &MathMethodManifest) -> Result<Arc<FormulaSet>, String> {
    if manifest.schema != SCHEMA_MATH_METHOD_MANIFEST {
        return Err(format!("expected {SCHEMA_MATH_METHOD_MANIFEST}, got {}", manifest.schema));
    }
    let compile = || {
        let mut sources = atlas_formula::shipped_sources().to_vec();
        sources.extend(additional_formula_sources(manifest));
        let library = Library::from_sources(&sources).map_err(|e| format!("math formula sources: {e}"))?;
        Ok(Arc::new(FormulaSet { library: Arc::new(library), digest: digest(&sources)? }))
    };
    // Only the immutable, shipped universe is cached. Two user packs with the same formula
    // names but different helper bodies must never share a compiled library by name.
    static SHIPPED: OnceLock<Result<Arc<FormulaSet>, String>> = OnceLock::new();
    if manifest.formula_sources.is_empty() { SHIPPED.get_or_init(compile).clone() } else { compile() }
}

/// Real library for survey/proposal and registration: shipped sources + support + this
/// manifest's sources. Sources-only manifests are valid. The library rejects shadowing.
pub fn method_library(manifest: &MathMethodManifest) -> Result<Arc<Library>, String> {
    Ok(Arc::clone(&formula_set(manifest)?.library))
}

/// Install the catalog's bundled default methods. A second installation is a named error.
pub fn register_bundled(catalog: &mut Catalog) -> Result<(), String> {
    register(catalog, &bundled_manifest()?)
}

/// Preflight an entire pack, then atomically add just its declared operations to the live
/// catalog. Registration does not replace siblings, variants or approved compositions.
pub fn register(catalog: &mut Catalog, manifest: &MathMethodManifest) -> Result<(), String> {
    let formulas = formula_set(manifest)?;
    if manifest.methods.is_empty() { return Ok(()); }
    let mut prepared = BTreeMap::new();
    for m in &manifest.methods {
        if prepared.contains_key(&m.id) || catalog.operation(&m.id).is_some() || !catalog.variants(&m.id).is_empty() {
            return Err(format!("duplicate/conflicting mathematical operation `{}`", m.id));
        }
        binding::validate(m, &formulas.library).map_err(|e| format!("method `{}`: {e}", m.id))?;
        let method_digest = digest(m)?;
        let version = digest(&("atlas.math_method/1", &method_digest, &formulas.digest))?;
        let operation = operation_for(m, version);
        prepared.insert(m.id.clone(), ValidatedMethod { definition: m.clone(), digest: method_digest, operation });
    }
    // register_operation_adapter rejects only occupied or duplicate operation ids. Every
    // id has been checked across this whole pack and the live catalog, still exclusively
    // borrowed here. Install individual executable routes without cloning the catalog.
    for method in prepared.into_values() {
        catalog.register_operation_adapter(Arc::new(MethodAdapter { method, formulas: Arc::clone(&formulas) }))?;
    }
    Ok(())
}

/// Register only methods whose IDs are not yet present in `catalog`, refreshing the inquiry snapshot
/// when at least one new mathematical operation enters the live surface.
pub fn register_new_methods(catalog: &mut Catalog, manifest: &MathMethodManifest) -> Result<Vec<String>, String> {
    let formulas = formula_set(manifest)?;
    let mut added = Vec::new();
    let mut prepared = BTreeMap::new();
    for m in &manifest.methods {
        if catalog.operation(&m.id).is_some() || !catalog.variants(&m.id).is_empty() {
            continue;
        }
        if prepared.contains_key(&m.id) {
            return Err(format!("duplicate mathematical operation `{}` in manifest", m.id));
        }
        binding::validate(m, &formulas.library).map_err(|e| format!("method `{}`: {e}", m.id))?;
        let method_digest = digest(m)?;
        let version = digest(&("atlas.math_method/1", &method_digest, &formulas.digest))?;
        let operation = operation_for(m, version);
        prepared.insert(m.id.clone(), ValidatedMethod { definition: m.clone(), digest: method_digest, operation });
    }
    for (id, method) in prepared {
        catalog.register_operation_adapter(Arc::new(MethodAdapter { method, formulas: Arc::clone(&formulas) }))?;
        added.push(id);
    }
    if !added.is_empty() {
        catalog.refresh_inquiry_snapshot();
    }
    Ok(added)
}

/// Compile discovered RSI formulas `(name, source, primary_kind)` into a validated `MathMethodManifest`
/// executable directly through `Catalog` over typed matrix payloads.
pub fn discovered_formulas_manifest(formulas: &[(&str, &str, &str)]) -> Result<MathMethodManifest, String> {
    let mut seen = std::collections::BTreeSet::new();
    let mut sources = Vec::new();
    let mut methods = Vec::new();
    for &(name, source, kind) in formulas {
        if name.trim().is_empty() || source.trim().is_empty() || !seen.insert(name.to_string()) {
            continue;
        }
        let quantity = if kind.trim().is_empty() { name } else { kind };
        sources.push(source.to_string());
        methods.push(MathMethod {
            id: format!("math.discovered.{name}"),
            formula: name.to_string(),
            ports: BTreeMap::from([(
                "tensor".to_string(),
                MathObjectPort {
                    schema: crate::SCHEMA_VALUE_JSON.to_string(),
                    subject_pointer: "/subject".to_string(),
                    context_pointers: BTreeMap::new(),
                    requires: BTreeMap::new(),
                    source_digests: BTreeMap::new(),
                },
            )]),
            args: vec![MathArgument {
                port: "tensor".to_string(),
                pointer: "/matrix".to_string(),
                role: "matrix".to_string(),
                quantity: "matrix_entry".to_string(),
                estimator: "direct_tensor".to_string(),
                unit: "scalar".to_string(),
                rank: 2,
                axes: vec!["row".to_string(), "col".to_string()],
            }],
            output: MathOutput {
                schema: format!("atlas.discovered_{name}/1"),
                quantity: quantity.to_string(),
                estimator: name.to_string(),
                unit: "scalar".to_string(),
                rank: 0,
                axes: Vec::new(),
            },
        });
    }
    let manifest = MathMethodManifest {
        schema: SCHEMA_MATH_METHOD_MANIFEST.to_string(),
        formula_sources: sources,
        methods,
    };
    let compiled = formula_set(&manifest)?;
    for m in &manifest.methods {
        binding::validate(m, &compiled.library).map_err(|e| format!("method `{}`: {e}", m.id))?;
    }
    Ok(manifest)
}

fn digest(value: &impl Serialize) -> Result<String, String> {
    let bytes = serde_json::to_vec(value).map_err(|e| e.to_string())?;
    Ok(format!("sha256:{}", hex::encode(Sha256::digest(bytes))))
}

struct ValidatedMethod {
    definition: MathMethod,
    digest: String,
    operation: Operation,
}

fn operation_for(m: &MathMethod, version: String) -> Operation {
    let inputs = m.ports.iter().map(|(name, spec)| Port {
        name: name.clone(), schema: spec.schema.clone(), required: true,
        description: format!("subject at {}; {}", spec.subject_pointer, m.args.iter().filter(|arg| &arg.port == name)
            .map(|arg| format!("{} at {} ({} by {}, {}, axes {:?})", arg.role, arg.pointer, arg.quantity, arg.estimator, arg.unit, arg.axes))
            .collect::<Vec<_>>().join("; ")),
    }).collect();
    let out = &m.output;
    Operation {
        id: m.id.clone(), component: OWNER.into(), version, inputs, constraints: Vec::new(),
        output: Port { name: "output".into(), schema: out.schema.clone(), required: true,
            description: format!("{} by {}; {} rank {}, axes {:?}; formula `{}`; numeric payload at /value", out.quantity, out.estimator, out.unit, out.rank, out.axes, m.formula) },
        deterministic: true, read_only: true, availability: Availability::Ready, missing: None,
    }
}

struct MethodAdapter {
    method: ValidatedMethod,
    formulas: Arc<FormulaSet>,
}

impl ComponentAdapter for MethodAdapter {
    fn component(&self) -> Component {
        Component {
            id: OWNER.into(), version: "1".into(),
            operations: vec![self.method.operation.clone()],
            non_authorities: vec!["model execution or training".into(), "estimator substitution by shape".into()],
        }
    }

    fn invoke_in(&self, catalog: &Catalog, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        if catalog.operation(&operation.id) != Some(operation) {
            return failure(operation, ResultStatus::Error, "method_version_drift", &operation.id,
                "operation descriptor no longer matches the live catalog", "use the current registered method");
        }
        self.invoke(operation, inputs)
    }

    fn invoke(&self, operation: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        let m = &self.method;
        if &m.operation != operation {
            return failure(operation, ResultStatus::Error, "unbound_method", &operation.id,
                "method definition does not match the operation/version", "use the registered method");
        }
        let output = match evaluate::evaluate(m, &self.formulas.library, &self.formulas.digest, inputs) {
            Ok(output) => output,
            Err(e) => return failure(operation, e.status, e.code, &e.path, e.message,
                "supply the declared operands and physical context; do not substitute a different estimator"),
        };
        let provenance = json!({
            "component": operation.component, "operation_version": operation.version,
            "read_only": true, "deterministic": true, "formula": m.definition.formula,
            "method_digest": m.digest, "library_digest": self.formulas.digest,
            "inputs": output.lineage.inputs.iter().map(|(name, src)| (name, &src.digest)).collect::<BTreeMap<_, _>>()
        });
        match serde_json::to_value(output) {
            Ok(value) => OperationResult {
                schema: crate::SCHEMA_OPERATION_RESULT.into(), operation: operation.id.clone(), status: ResultStatus::Ready,
                output: Some(TypedValue { schema: operation.output.schema.clone(), value }), issues: Vec::new(), provenance,
            },
            Err(e) => failure(operation, ResultStatus::Error, "invalid_result", "output", e.to_string(), "inspect the result contract"),
        }
    }
}
