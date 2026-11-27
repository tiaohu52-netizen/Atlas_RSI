//! Session artifact selection and typed input resolution.
//!
//! Shared by `measurement route/plan/run` and `capability run --session`:
//! candidates are enumerated deterministically, auto-binding requires a unique
//! candidate, and explicit bindings only resolve against observed artifacts.

use std::collections::{BTreeMap, BTreeSet};

use atlas_assembly::TypedValue;
use atlas_session::measurement::{parse_source, MeasurementSession, MeasurementSource};
use serde_json::Value;

fn scalar_kind(schema: &str) -> Option<&'static str> {
    match schema {
        "atlas.value.number/1" => Some("number"),
        "atlas.value.count/1" => Some("count"),
        "atlas.value.string/1" => Some("string"),
        "atlas.value.bool/1" => Some("bool"),
        _ => None,
    }
}

fn summary_matches(kind: &str, value: &Value) -> bool {
    match kind {
        "number" => value.is_number(),
        "count" => value.is_i64() || value.is_u64(),
        "string" => value.is_string(),
        "bool" => value.is_boolean(),
        _ => false,
    }
}

fn pointer_escape(value: &str) -> String {
    value.replace('~', "~0").replace('/', "~1")
}

/// Enumerate every observed artifact source that can satisfy `schema`.
///
/// Order is deterministic (artifact order, then summary key order). A generic
/// JSON/artifact view has one candidate per observed artifact; a scalar schema
/// has one candidate per matching summary field.
pub(crate) fn session_input_candidates(
    session: &MeasurementSession,
    schema: &str,
) -> Vec<String> {
    let mut out = Vec::new();
    for artifact in session
        .artifacts
        .iter()
        .filter(|artifact| artifact.status == "observed")
    {
        if schema == "atlas.measurement_artifact/1" || schema == "atlas.value.json/1" {
            out.push(format!("artifact:{}", artifact.id));
            continue;
        }
        // An artifact object is never itself a scalar. Scalar schemas resolve to
        // matching summary fields; a `meta.schemas` declaration cannot shadow them.
        if let Some(kind) = scalar_kind(schema) {
            for (key, value) in &artifact.summary {
                if summary_matches(kind, value) {
                    out.push(format!(
                        "artifact:{}#/summary/{}",
                        artifact.id,
                        pointer_escape(key)
                    ));
                }
            }
            continue;
        }
        if let Some(declared) = artifact.meta.get("schemas").and_then(Value::as_array) {
            if declared.iter().any(|item| item.as_str() == Some(schema)) {
                out.push(format!("artifact:{}", artifact.id));
            }
        }
    }
    out
}

/// Resolve one typed input of `schema` from observed session artifacts.
///
/// Auto-binding only happens when exactly one candidate exists. Multiple
/// artifacts or summary fields are an explicit ambiguity: the caller must use
/// `--bindings` to choose a source, otherwise no value is invented. `Ok(None)`
/// means the session has no observed artifact for the schema.
pub(crate) fn input_from_session(
    session: &MeasurementSession,
    schema: &str,
) -> Result<Option<TypedValue>, String> {
    let candidates = session_input_candidates(session, schema);
    let source = match candidates.len() {
        0 => return Ok(None),
        1 => candidates[0].clone(),
        _ => {
            return Err(format!(
                "schema `{schema}` has {} candidate artifact values ({}); use --bindings to choose one",
                candidates.len(),
                candidates.join(", ")
            ));
        }
    };
    match resolve_input(&source, session, &BTreeMap::new())? {
        ResolvedInput::Typed(value) => Ok(Some(value)),
        ResolvedInput::Raw(value) => wrap_value(schema, value).map(Some),
    }
}

/// Enumerate every schema that at least one observed artifact can satisfy.
///
/// This is the same selection rule as [`session_input_candidates`]: declared
/// `meta.schemas`, generic JSON/artifact views, and scalar summary kinds.
pub(crate) fn session_input_schemas(session: &MeasurementSession) -> BTreeSet<String> {
    let mut schemas = BTreeSet::new();
    for artifact in session
        .artifacts
        .iter()
        .filter(|artifact| artifact.status == "observed")
    {
        schemas.insert("atlas.measurement_artifact/1".to_string());
        schemas.insert("atlas.value.json/1".to_string());
        if let Some(declared) = artifact.meta.get("schemas").and_then(Value::as_array) {
            for schema in declared.iter().filter_map(Value::as_str) {
                if scalar_kind(schema).is_none() {
                    schemas.insert(schema.to_string());
                }
            }
        }
        for kind in ["number", "count", "string", "bool"] {
            if artifact
                .summary
                .values()
                .any(|value| summary_matches(kind, value))
            {
                schemas.insert(format!("atlas.value.{kind}/1"));
            }
        }
    }
    schemas
}

/// Resolve an explicit `artifact:<id>[#/<pointer>]` binding for one plan input.
///
/// Only `observed` artifacts participate; a missing/error artifact or an
/// absent pointer is an error, never an empty value.
pub(crate) fn input_from_artifact_source(
    session: &MeasurementSession,
    source: &str,
    schema: &str,
) -> Result<TypedValue, String> {
    let MeasurementSource::Artifact { id, .. } = parse_source(source)? else {
        return Err(format!(
            "binding source `{source}` must be artifact:<id>[#/<pointer>]"
        ));
    };
    let artifact = session
        .artifacts
        .iter()
        .find(|artifact| artifact.id == id)
        .ok_or_else(|| format!("unknown artifact `{id}`"))?;
    if artifact.status != "observed" {
        return Err(format!("artifact `{id}` is {}", artifact.status));
    }
    match resolve_input(source, session, &BTreeMap::new())? {
        ResolvedInput::Typed(value) => Ok(value),
        ResolvedInput::Raw(value) => wrap_value(schema, value),
    }
}

pub(super) fn session_can_satisfy(session: &MeasurementSession, schema: &str) -> bool {
    session_input_schemas(session).contains(schema)
}

pub(super) enum ResolvedInput {
    /// A previous step value keeps its declared schema.
    Typed(TypedValue),
    /// An artifact or inline value is materialized with the operation's expected schema.
    Raw(Value),
}

pub(super) fn resolve_input(
    source: &str,
    session: &MeasurementSession,
    values: &BTreeMap<String, TypedValue>,
) -> Result<ResolvedInput, String> {
    match parse_source(source)? {
        MeasurementSource::Artifact { id, pointer } => {
            let artifact = session
                .artifacts
                .iter()
                .find(|item| item.id == id)
                .ok_or_else(|| format!("unknown artifact `{id}`"))?;
            let base = serde_json::to_value(artifact)
                .map_err(|error| format!("artifact `{id}` cannot serialize: {error}"))?;
            let value = match pointer {
                Some(pointer) => base
                    .pointer(pointer)
                    .cloned()
                    .ok_or_else(|| format!("artifact `{id}` has no pointer `{pointer}`"))?,
                None => base,
            };
            Ok(ResolvedInput::Raw(value))
        }
        MeasurementSource::Cell(id) => {
            let value = values
                .get(id)
                .ok_or_else(|| format!("cell `{id}` is not ready"))?;
            Ok(ResolvedInput::Typed(value.clone()))
        }
        MeasurementSource::Inline(body) => {
            let value: Value = serde_json::from_str(body)
                .map_err(|error| format!("inline source is not JSON: {error}"))?;
            Ok(ResolvedInput::Raw(value))
        }
    }
}

pub(super) fn wrap_value(expected: &str, value: Value) -> Result<TypedValue, String> {
    if expected == "atlas.value.number/1" && !value.is_number() {
        return Err(format!("expected a number for `{expected}`, got {value}"));
    }
    if expected == "atlas.value.count/1" && !(value.is_i64() || value.is_u64()) {
        return Err(format!("expected an integer for `{expected}`, got {value}"));
    }
    Ok(TypedValue {
        schema: expected.into(),
        value,
    })
}