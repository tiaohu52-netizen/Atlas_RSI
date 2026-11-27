use super::*;
use crate::contract::{
ComponentProtocol,
    BackendCapability, CorpusRef, CorpusSelector, ModelRef, ModelSelector, RequestProvenance,
    TransportDecl,
};
use crate::{SCHEMA_BACKEND, SCHEMA_BACKEND_REQUEST};
use atlas_core::{OpenName, Unit};
use serde_json::json;
use std::sync::atomic::{AtomicUsize, Ordering};

fn capability(quantity: &str) -> BackendCapability {
    BackendCapability {
            protocol: ComponentProtocol::default(),
        quantity: quantity.to_string(),
        pathways: vec!["file".to_string()],
        units: vec![Unit::Count],
        required_parameters: vec![],
        models: vec![],
        corpora: vec![],
        meta: serde_json::Map::new(),
    }
}

fn manifest(id: &str) -> BackendManifest {
    BackendManifest {
            protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND.to_string(),
        id: id.to_string(),
        kind: OpenName::new("test"),
        available: Some(true),
        transport: TransportDecl {
            command: vec!["true".to_string()],
            ..TransportDecl::default()
        },
        capabilities: vec![capability("corpus.line_count")],
        models: vec![],
        corpora: vec![],
        limits: serde_json::Map::new(),
        provenance: serde_json::Map::new(),
        meta: serde_json::Map::new(),
    }
}

fn request(quantity: &str) -> BackendRequest {
    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_REQUEST.to_string(),
        backend: String::new(),
        quantity: quantity.to_string(),
        pathway: "file".to_string(),
        model: ModelRef {
            id: "m0".to_string(),
            uri: Some("models/m0".to_string()),
            format: Some("safetensors".to_string()),
            meta: serde_json::Map::new(),
        },
        corpus: Some(CorpusRef {
            id: "c0".to_string(),
            uri: Some("data/c0.txt".to_string()),
            format: Some("text_utf8".to_string()),
            language: Some("en".to_string()),
            meta: serde_json::Map::new(),
        }),
        unit: None,
        seed: None,
        steps: None,
        params: serde_json::Map::new(),
        provenance: RequestProvenance::default(),
        meta: serde_json::Map::new(),
    }
}

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir =
        std::env::temp_dir().join(format!("atlas-backend-{tag}-{}-{n}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn resolves_by_quantity_and_selectors() {
    let mut accepted = manifest("accepted");
    accepted.models = vec![ModelSelector {
        format: Some("safetensors".to_string()),
        ..ModelSelector::default()
    }];
    accepted.corpora = vec![CorpusSelector {
        language: Some("en".to_string()),
        ..CorpusSelector::default()
    }];
    let registry = BackendRegistry::from_manifests(vec![accepted, manifest("open")]).unwrap();
    let selection = registry.resolve(&request("corpus.line_count"));
    assert!(selection.ok);
    assert_eq!(selection.matches.len(), 2);
    assert!(selection.misses.is_empty());
    assert!(selection.violations().is_empty());

    let mut wrong = request("corpus.line_count");
    wrong.model.format = Some("gguf".to_string());
    let selection = registry.resolve(&wrong);
    assert_eq!(selection.matches.len(), 1);
    assert_eq!(selection.matches[0].backend, "open");
    assert_eq!(selection.misses.len(), 1);
    assert!(selection.misses[0].reason.contains("模型不匹配"));
}

#[test]
fn missing_quantity_explains_what_is_declared() {
    let registry = BackendRegistry::from_manifests(vec![manifest("only-lines")]).unwrap();
    let selection = registry.resolve(&request("corpus.utf8_bytes"));
    assert!(!selection.ok);
    assert!(selection.misses[0]
        .reason
        .contains("未声明 quantity `corpus.utf8_bytes`"));
}

#[test]
fn required_parameters_and_units_are_enforced() {
    let mut strict = manifest("strict");
    strict.capabilities[0].required_parameters = vec!["cut".to_string()];
    strict.capabilities[0].units = vec![Unit::Count];
    let registry = BackendRegistry::from_manifests(vec![strict]).unwrap();

    let mut missing_param = request("corpus.line_count");
    missing_param.unit = Some(Unit::Count);
    let selection = registry.resolve(&missing_param);
    assert!(selection.misses[0].reason.contains("缺少必填参数"));

    missing_param.params.insert("cut".to_string(), json!(128));
    missing_param.unit = Some(Unit::Nll);
    let selection = registry.resolve(&missing_param);
    assert!(selection.misses[0].reason.contains("只能返回单位"));
}

#[test]
fn explicit_backend_filters_and_unknown_id_is_reported() {
    let registry = BackendRegistry::from_manifests(vec![manifest("a"), manifest("b")]).unwrap();
    let mut explicit = request("corpus.line_count");
    explicit.backend = "b".to_string();
    let selection = registry.resolve(&explicit);
    assert_eq!(selection.matches.len(), 1);
    assert_eq!(selection.matches[0].backend, "b");
    assert!(selection.misses.is_empty());

    explicit.backend = "nope".to_string();
    let selection = registry.resolve(&explicit);
    assert!(!selection.ok);
    assert!(selection.misses[0]
        .reason
        .contains("注册表里没有 id `nope`"));
}

#[test]
fn unavailable_backend_is_miss_not_match() {
    let mut off = manifest("off");
    off.available = Some(false);
    let registry = BackendRegistry::from_manifests(vec![off]).unwrap();
    let selection = registry.resolve(&request("corpus.line_count"));
    assert!(!selection.ok);
    assert!(selection.misses[0].reason.contains("available=false"));
}

#[test]
fn best_match_prefers_available_and_exact_unit() {
    let mut undeclared = manifest("a");
    undeclared.available = None;
    undeclared.capabilities[0].units = vec![];
    let mut available = manifest("b");
    available.available = Some(true);
    available.capabilities[0].units = vec![];
    let registry =
        BackendRegistry::from_manifests(vec![undeclared.clone(), available]).unwrap();
    let plain = request("corpus.line_count");
    let selection = registry.resolve(&plain);
    assert_eq!(
        selection
            .best_match(&plain)
            .map(|item| item.backend.as_str()),
        Some("b")
    );

    // 请求指定单位时，明确支持该单位的后端优先于「单位不限」的后端。
    let mut exact = undeclared;
    exact.capabilities[0].units = vec![Unit::Count];
    let mut any_unit = manifest("b");
    any_unit.available = None;
    any_unit.capabilities[0].units = vec![];
    let registry = BackendRegistry::from_manifests(vec![exact, any_unit]).unwrap();
    let mut wanted = request("corpus.line_count");
    wanted.unit = Some(Unit::Count);
    let selection = registry.resolve(&wanted);
    assert_eq!(
        selection
            .best_match(&wanted)
            .map(|item| item.backend.as_str()),
        Some("a")
    );
}

#[test]
fn duplicate_ids_are_rejected() {
    let err =
        BackendRegistry::from_manifests(vec![manifest("same"), manifest("same")]).unwrap_err();
    assert!(matches!(err, BackendError::DuplicateId { .. }));
}

#[test]
fn load_dir_rejects_invalid_manifest_instead_of_skipping_it() {
    let dir = temp_dir("invalid");
    fs::write(dir.join("bad.json"), "{\"schema\":\"atlas.backend/1\"}").unwrap();
    let err = BackendRegistry::load_dir(&dir).unwrap_err();
    assert!(matches!(err, BackendError::Json { .. }));
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn register_is_idempotent_and_refuses_conflict_without_force() {
    let dir = temp_dir("register");
    let original = manifest("one");
    let (path, written) = register_manifest(&dir, &original, false).unwrap();
    assert!(written);
    assert_eq!(path.file_name().unwrap(), "one.json");
    let (_, written) = register_manifest(&dir, &original, false).unwrap();
    assert!(!written);

    let mut changed = original.clone();
    changed.kind = OpenName::new("other");
    let err = register_manifest(&dir, &changed, false).unwrap_err();
    assert!(matches!(err, BackendError::Conflict { .. }));
    let (_, written) = register_manifest(&dir, &changed, true).unwrap();
    assert!(written);
    let _ = fs::remove_dir_all(&dir);
}
