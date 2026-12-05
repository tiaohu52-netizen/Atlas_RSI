//! RFC 6901 JSON Pointer lookup.

use serde_json::{Map, Value};

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};

fn decode(token: &str) -> Result<String, String> {
    let mut out = String::with_capacity(token.len());
    let mut chars = token.chars();
    while let Some(ch) = chars.next() {
        if ch == '~' {
            match chars.next() {
                Some('0') => out.push('~'),
                Some('1') => out.push('/'),
                _ => return Err("invalid JSON pointer escape".to_string()),
            }
        } else {
            out.push(ch);
        }
    }
    Ok(out)
}

fn array_index(token: &str) -> Result<usize, String> {
    if token.is_empty()
        || !token.bytes().all(|byte| byte.is_ascii_digit())
        || (token.len() > 1 && token.starts_with('0'))
    {
        return Err("invalid JSON array index".to_string());
    }
    token
        .parse::<usize>()
        .map_err(|_| "invalid JSON array index".to_string())
}

/// Resolve one RFC 6901 pointer against the `document` input and return the addressed node.
pub fn lookup(request: &ComputeRequest) -> ComputeResult {
    let document = match request.inputs.get("document") {
        Some(document) => document,
        None => {
            return request.issue(
                "atlas.unstructured.artifact",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "document and pointer are required",
            )
        }
    };
    let pointer = match request.inputs.get("pointer").and_then(Value::as_str) {
        Some(pointer) => pointer,
        None => {
            return request.issue(
                "atlas.unstructured.artifact",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "document and pointer are required",
            )
        }
    };
    if !pointer.is_empty() && !pointer.starts_with('/') {
        return request.issue(
            "atlas.unstructured.artifact",
            ComputeStatus::Error,
            "pointer_failure",
            "JSON pointer must be empty or start with '/'",
        );
    }
    let mut current = document;
    for token in pointer.split('/').skip(1) {
        let token = match decode(token) {
            Ok(token) => token,
            Err(message) => {
                return request.issue(
                    "atlas.unstructured.artifact",
                    ComputeStatus::Error,
                    "pointer_failure",
                    message,
                )
            }
        };
        current = match current {
            Value::Object(object) => match object.get(&token) {
                Some(value) => value,
                None => {
                    return request.issue(
                        "atlas.unstructured.artifact",
                        ComputeStatus::Error,
                        "pointer_failure",
                        format!("missing object key {token:?}"),
                    )
                }
            },
            Value::Array(array) => {
                match array_index(&token).ok().and_then(|index| array.get(index)) {
                    Some(value) => value,
                    None => {
                        return request.issue(
                            "atlas.unstructured.artifact",
                            ComputeStatus::Error,
                            "pointer_failure",
                            format!("missing array index {token:?}"),
                        )
                    }
                }
            }
            _ => {
                return request.issue(
                    "atlas.unstructured.artifact",
                    ComputeStatus::Error,
                    "pointer_failure",
                    "pointer traverses a scalar",
                )
            }
        };
    }
    let mut value = Map::new();
    value.insert("value".to_string(), current.clone());
    let mut provenance = request.provenance.clone();
    provenance.insert("backend".to_string(), Value::String("rust".to_string()));
    ComputeResult {
        request_id: request.id.clone(),
        provider_id: "atlas.unstructured.artifact".to_string(),
        capability: request.capability.clone(),
        status: ComputeStatus::Ready,
        value: Some(Value::Object(value)),
        evidence_level: "P0".to_string(),
        provenance,
        issues: Vec::new(),
    }
}
