//! Deterministic facts over inline unstructured text.

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};

/// Compute the deterministic byte, line, character and SHA-256 facts of the `content` string input.
pub fn profile(request: &ComputeRequest) -> ComputeResult {
    let content = match request.inputs.get("content").and_then(Value::as_str) {
        Some(content) => content,
        None => {
            return request.issue(
                "atlas.unstructured.artifact",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "content must be a string",
            )
        }
    };
    let raw = content.as_bytes();
    let mut value = Map::new();
    value.insert(
        "sha256".to_string(),
        Value::String(hex::encode(Sha256::digest(raw))),
    );
    value.insert("bytes".to_string(), Value::from(raw.len()));
    value.insert(
        "lines".to_string(),
        Value::from(if content.is_empty() {
            0
        } else {
            content.bytes().filter(|byte| *byte == b'\n').count() + 1
        }),
    );
    value.insert(
        "characters".to_string(),
        Value::from(content.chars().count()),
    );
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
