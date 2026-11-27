use super::*;
use crate::contract::{
ComponentProtocol,
    BackendCapability, BackendManifest, CorpusRef, ModelRef, RequestProvenance, TransportDecl,
};
use crate::{SCHEMA_BACKEND, SCHEMA_BACKEND_REQUEST};
use atlas_core::OpenName;
use std::path::PathBuf;

fn temp_file(tag: &str, content: &[u8]) -> PathBuf {
    let path =
        std::env::temp_dir().join(format!("atlas-internal-{tag}-{}.txt", std::process::id()));
    fs::write(&path, content).unwrap();
    path
}

fn entry(handler: Option<&str>) -> BackendEntry {
    BackendEntry {
        manifest: BackendManifest {
            protocol: ComponentProtocol::default(),
            schema: SCHEMA_BACKEND.to_string(),
            id: "internal".to_string(),
            kind: OpenName::new("internal"),
            available: Some(true),
            transport: TransportDecl {
                kind: OpenName::new("internal"),
                handler: handler.map(str::to_string),
                ..TransportDecl::default()
            },
            capabilities: vec![BackendCapability {
                protocol: ComponentProtocol::default(),
                quantity: "corpus.line_count".to_string(),
                pathways: vec!["file".to_string()],
                units: vec![Unit::Count],
                required_parameters: vec![],
                models: vec![],
                corpora: vec![],
                meta: Map::new(),
            }],
            models: vec![],
            corpora: vec![],
            limits: Map::new(),
            provenance: Map::new(),
            meta: Map::new(),
        },
        source: "<test>".to_string(),
    }
}

fn request(quantity: &str, uri: Option<&str>) -> BackendRequest {
    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_REQUEST.to_string(),
        backend: "internal".to_string(),
        quantity: quantity.to_string(),
        pathway: "file".to_string(),
        model: ModelRef {
            id: "m0".to_string(),
            uri: None,
            format: None,
            meta: Map::new(),
        },
        corpus: uri.map(|uri| CorpusRef {
            id: "c0".to_string(),
            uri: Some(uri.to_string()),
            format: Some("text_utf8".to_string()),
            language: None,
            meta: Map::new(),
        }),
        unit: None,
        seed: None,
        steps: None,
        params: Map::new(),
        provenance: RequestProvenance::default(),
        meta: Map::new(),
    }
}

#[test]
fn internal_backend_counts_lines_and_bytes() {
    let path = temp_file("count", b"alpha\nbeta\ngamma\n");
    let uri = path.to_str().unwrap();

    let lines = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.line_count", Some(uri)),
    );
    assert_eq!(lines.status, BackendStatus::Ok);
    assert_eq!(lines.value, Some(json!(3)));
    assert_eq!(lines.unit, Some(Unit::Count));
    assert_eq!(lines.identity.corpus.as_deref(), Some("c0"));
    assert_eq!(lines.provenance.transport.as_str(), "internal");
    assert!(lines
        .violations_against(&request("corpus.line_count", Some(uri)))
        .is_empty());

    let bytes = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.utf8_bytes", Some(uri)),
    );
    assert_eq!(bytes.value, Some(json!(17)));
}

#[test]
fn internal_backend_counts_utf8_chars_and_distinct_lines() {
    let path = temp_file("unicode-distinct", "alpha\nβeta\nalpha\n".as_bytes());
    let uri = path.to_str().unwrap();

    let chars = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.utf8_chars", Some(uri)),
    );
    assert_eq!(chars.status, BackendStatus::Ok);
    assert_eq!(chars.value, Some(json!(17)));
    assert_eq!(chars.unit, Some(Unit::Count));

    let distinct = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.distinct_lines", Some(uri)),
    );
    assert_eq!(distinct.status, BackendStatus::Ok);
    assert_eq!(distinct.value, Some(json!(2)));
    assert_eq!(distinct.unit, Some(Unit::Count));
}

#[test]
fn invalid_utf8_is_an_error_for_text_quantities() {
    let path = temp_file("invalid-utf8", b"ok\n\xff\n");
    let result = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.utf8_chars", path.to_str()),
    );
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.reason.unwrap().contains("合法 UTF-8"));
}
#[test]
fn trailing_newline_does_not_add_a_line() {
    let path = temp_file("newline", b"a\nb\n");
    let result = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.line_count", path.to_str()),
    );
    assert_eq!(result.value, Some(json!(2)));
}

#[test]
fn empty_file_has_zero_lines() {
    let path = temp_file("empty", b"");
    let result = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.line_count", path.to_str()),
    );
    assert_eq!(result.value, Some(json!(0)));
}

#[test]
fn unknown_handler_is_an_error_with_the_registered_list() {
    let result = invoke(
        &entry(Some("no.such.handler")),
        &request("corpus.line_count", None),
    );
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.value.is_none());
    assert!(result.reason.unwrap().contains("corpus.file"));
}

#[test]
fn missing_handler_is_an_error_not_a_guess() {
    let result = invoke(&entry(None), &request("corpus.line_count", None));
    assert_eq!(result.status, BackendStatus::Error);
    assert!(result.reason.unwrap().contains("handler 为空"));
}

#[test]
fn unimplemented_quantity_is_needs_backend() {
    let path = temp_file("other", b"x\n");
    let result = invoke(
        &entry(Some("corpus.file")),
        &request("corpus.paragraph_count", path.to_str()),
    );
    assert_eq!(result.status, BackendStatus::NeedsBackend);
    assert!(result.value.is_none());
}
