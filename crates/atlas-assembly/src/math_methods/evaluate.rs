//! Runtime evidence gates and the single call into the formula evaluator.

use super::{numeric, MathLineage, MathMethodValue, MathSource, ValidatedMethod};
use crate::{digest_typed, ResultStatus, TypedValue};
use atlas_formula::Library;
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) struct Issue {
    pub status: ResultStatus,
    pub code: &'static str,
    pub path: String,
    pub message: String,
}

impl Issue {
    fn invalid(code: &'static str, path: String, message: impl Into<String>) -> Self {
        Self { status: ResultStatus::Error, code, path, message: message.into() }
    }
    fn missing(path: String, message: impl Into<String>) -> Self {
        Self { status: ResultStatus::NeedsInput, code: "missing_evidence", path, message: message.into() }
    }
}

fn identified(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::String(s) => !s.trim().is_empty() && !matches!(s.trim(), "unknown" | "missing" | "undetermined"),
        Value::Array(v) => !v.is_empty() && v.iter().all(identified),
        Value::Object(v) => !v.is_empty() && v.values().all(identified),
        _ => true, // zero and false may be known physical coordinates
    }
}

fn field<'a>(port: &str, object: &'a Value, pointer: &str) -> Result<&'a Value, Issue> {
    object.pointer(pointer).ok_or_else(|| Issue::missing(format!("{port}{pointer}"), "required object field is absent"))
}

pub(super) fn evaluate(
    method: &ValidatedMethod, library: &Library, library_digest: &str, inputs: &BTreeMap<String, TypedValue>,
) -> Result<MathMethodValue, Issue> {
    let m = &method.definition;
    let mut shared = None;
    let mut sources = BTreeMap::new();
    for (port, spec) in &m.ports {
        let object = inputs.get(port).ok_or_else(|| Issue::missing(port.clone(), "object input missing"))?;
        if object.schema != spec.schema || object.value.get("schema").and_then(Value::as_str) != Some(spec.schema.as_str()) {
            return Err(Issue::invalid("schema_mismatch", format!("{port}/schema"), format!("outer and inner schema must be {}", spec.schema)));
        }
        let read_identity = |p: &str| -> Result<Value, Issue> {
            let value = field(port, &object.value, p)?;
            if !identified(value) { return Err(Issue::missing(format!("{port}{p}"), "physical identity/context is missing or unknown")); }
            Ok(value.clone())
        };
        let subject = read_identity(&spec.subject_pointer)?;
        let context = spec.context_pointers.iter().map(|(key, pointer)| Ok((key.clone(), read_identity(pointer)?)))
            .collect::<Result<BTreeMap<String, Value>, Issue>>()?;
        if let Some((first_subject, first_context)) = &shared {
            if first_subject != &subject {
                return Err(Issue::invalid("cross_subject", format!("{port}{}", spec.subject_pointer), "input subjects / physical conditions do not match"));
            }
            if first_context != &context {
                return Err(Issue::invalid("cross_context", port.clone(), format!("required physical coordinates disagree: {first_context:?} vs {context:?}")));
            }
        } else { shared = Some((subject.clone(), context)); }
        for (p, expected) in &spec.requires {
            if field(port, &object.value, p)? != expected {
                return Err(Issue::invalid("precondition_mismatch", format!("{port}{p}"), format!("method requires {expected}")));
            }
        }
        sources.insert(port.clone(), MathSource {
            schema: object.schema.clone(), digest: digest_typed(object), subject_pointer: spec.subject_pointer.clone(),
            subject, context_pointers: spec.context_pointers.clone(),
        });
    }
    // This includes physical factors not represented by a display name or even by the
    // subject. The expected digest is read from the upstream derivation, not synthesized.
    for (port, spec) in &m.ports {
        for (origin, p) in &spec.source_digests {
            let upstream = field(port, &inputs[port].value, p)?;
            if upstream.as_str() != Some(sources[origin].digest.as_str()) {
                return Err(Issue::invalid("cross_source", format!("{port}{p}"), format!("input `{origin}` differs from the source committed by `{port}`")));
            }
        }
    }
    let (subject, context) = shared.ok_or_else(|| Issue::missing("inputs".into(), "no identified subject"))?;
    let mut args = Vec::with_capacity(m.args.len());
    let mut axis_lengths = BTreeMap::new();
    for arg in &m.args {
        let object = &inputs[&arg.port].value;
        field(&arg.port, object, &arg.pointer)?;
        let path = format!("{}{}", arg.port, arg.pointer);
        let value = numeric::select(object, arg, &subject, &context)
            .map_err(|e| Issue::invalid("invalid_operand", path.clone(), e))?;
        for axis in value.shape().0 {
            if let Some(name) = axis.name {
                if axis_lengths.insert(name.clone(), axis.len).is_some_and(|len| len != axis.len) {
                    return Err(Issue::invalid("axis_extent_mismatch", path, format!("shared axis `{name}` has different extents")));
                }
            }
        }
        args.push(value);
    }
    // The registry used check::specialize_shape on these exact units and ranks. select()
    // rejects actual payloads that differ. No numerical formula is implemented here.
    let result = library.eval(&m.formula, &args)
        .ok_or_else(|| Issue::invalid("unknown_formula", m.formula.clone(), "no formula body in the bound library"))?
        .map_err(|e| Issue::invalid("formula_eval", m.formula.clone(), e.to_string()))?;
    let (shape, value) = numeric::encode(&result, &m.output.axes)
        .map_err(|e| Issue::invalid("formula_return_shape", "output".into(), e))?;
    Ok(MathMethodValue {
        schema: m.output.schema.clone(), subject, context, quantity: m.output.quantity.clone(), estimator: m.output.estimator.clone(),
        unit: m.output.unit.clone(), rank: m.output.rank, axes: m.output.axes.clone(), shape, value,
        reference: "missing: no independent comparison reference supplied".into(),
        uncertainty: "missing: no propagated uncertainty bound supplied".into(),
        lineage: MathLineage {
            method: m.id.clone(), operation_version: method.operation.version.clone(), method_digest: method.digest.clone(),
            formula: m.formula.clone(), library_digest: library_digest.into(), inputs: sources, args: m.args.clone(),
        },
    })
}
