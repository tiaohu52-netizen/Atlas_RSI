use std::collections::BTreeMap;
use std::path::Path;

use serde_json::{json, Map, Value};

use crate::store::sha256_hex;
use atlas_core::{BundleKind, BundleMeta, Caliber, DType, Provenance, Scope, Unit, ValueRef};

use super::*;

const D1: &str = "1111111111111111111111111111111111111111111111111111111111111111";
const D2: &str = "2222222222222222222222222222222222222222222222222222222222222222";

fn tmp_store(tag: &str) -> Store {
    let dir = std::env::temp_dir().join(format!("atlas-store-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    Store::open(&dir).expect("打开 store")
}

fn sample_bundle_meta() -> BundleMeta {
    BundleMeta {
        schema: "atlas.bundle/2".to_string(),
        level: None,
        key: "inner.eff_rank".to_string(),
        kind: BundleKind::Vector,
        unit: Unit::Count,
        axes: BTreeMap::new(),
        axis_of_dim: Vec::new(),
        caliber: Caliber {
            estimator: "atlas_forward.run_row".to_string(),
            rowset: "pool_compliant".to_string(),
            n: 2,
            aggregation: "mean_over_rows(mean_over_positions)".to_string(),
            scope: Scope::NotApplicable,
            extra: Map::new(),
        },
        provenance: Provenance {
            artifact: Some("snap-001".to_string()),
            script: Some("python worker.py".to_string()),
            model_hash: Some("deadbeef".to_string()),
            snapshot_id: Some("snap-001".to_string()),
            created: Some("2026-10-21T00:00:00Z".to_string()),
            backend: None,
            code_version: None,
        },
        meta: Map::new(),
        reference: None,
        uncertainty: None,
        value: ValueRef {
            dtype: DType::F64,
            shape: vec![2],
            data_base64: String::new(),
        },
    }
}

#[test]
fn same_content_gives_same_digest() {
    let store = tmp_store("same-digest");
    let first = store.put_bytes(b"hello atlas").unwrap();
    let second = store.put_bytes(b"hello atlas").unwrap();
    assert_eq!(first, second);
    assert_eq!(first.0.len(), 64);
    assert!(is_hex64(&first.0));
    assert_eq!(store.get_bytes(&first).unwrap(), b"hello atlas");
}

#[test]
fn different_content_gives_different_digest() {
    let store = tmp_store("diff-digest");
    let a = store.put_bytes(b"hello atlas").unwrap();
    let b = store.put_bytes(b"hello atlss").unwrap();
    assert_ne!(a, b);
}

#[test]
fn put_is_idempotent_and_does_not_rewrite() {
    let store = tmp_store("idempotent");
    let digest = store.put_bytes(b"payload").unwrap();
    let path = store.object_path(&digest).unwrap();
    // 手工改坏对象文件：再 put 同内容也不能把它盖回去。
    std::fs::write(&path, b"tampered").unwrap();
    let again = store.put_bytes(b"payload").unwrap();
    assert_eq!(digest, again);
    assert_eq!(std::fs::read(&path).unwrap(), b"tampered");
}

#[test]
fn object_path_is_two_char_sharded() {
    let store = tmp_store("shard");
    let digest = store.put_bytes(b"shard me").unwrap();
    let path = store.object_path(&digest).unwrap();
    assert!(path.ends_with(Path::new("objects").join(&digest.0[..2]).join(&digest.0)));
    assert!(path.exists());
}

#[test]
fn put_json_roundtrip() {
    let store = tmp_store("json");
    let digest = store.put_json(&json!({"a": 1, "b": ["x", "y"]})).unwrap();
    let back: Value = store.get_json(&digest).unwrap();
    assert_eq!(back["a"], json!(1));
    assert_eq!(back["b"][1], json!("y"));
}

#[test]
fn manifest_roundtrip_keeps_bundle_digest_map() {
    let store = tmp_store("manifest");
    let manifest = json!({
        "schema": SCHEMA_SNAPSHOT_V2,
        "snapshot_id": "snap-001",
        "created": "2026-10-21T00:00:00Z",
        "model": {},
        "n_bundles": 2,
        "bundles": {
            "inner.eff_rank": D1,
            "attn.rank": D2,
        }
    });
    store.write_manifest_json("snap-001", &manifest).unwrap();
    let back = store.read_manifest_json("snap-001").unwrap();
    assert_eq!(back, manifest);
    assert_eq!(back["bundles"]["inner.eff_rank"], json!(D1));
    assert!(store.snapshot_path("snap-001").unwrap().exists());
    assert_eq!(
        store.list_snapshots().unwrap(),
        vec!["snap-001".to_string()]
    );
}

#[test]
fn manifest_rejects_non_map_bundles() {
    let store = tmp_store("manifest-bad");
    let bad = json!({
        "schema": SCHEMA_SNAPSHOT_V2,
        "snapshot_id": "snap-bad",
        "bundles": ["inner.eff_rank.json"]
    });
    assert!(store.write_manifest_json("snap-bad", &bad).is_err());
}

#[test]
fn bundle_value_and_sidecar_are_stored_separately() {
    let store = tmp_store("bundle");
    let payload = ValuePayload {
        dtype: DType::F64,
        shape: vec![2],
        data: vec![0u8; 16],
    };
    let meta = json!({
        "schema": "atlas.bundle/2",
        "key": "inner.eff_rank",
        "kind": "vector",
        "unit": "count",
    });
    let refs = store.put_sidecar(&meta, &payload).unwrap();
    assert_ne!(refs.sidecar, refs.value);

    let sidecar = store.get_sidecar_json(&refs.sidecar).unwrap();
    assert_eq!(sidecar["key"], json!("inner.eff_rank"));
    assert_eq!(sidecar["value"]["digest"], json!(refs.value.0.clone()));
    assert_eq!(sidecar["value"]["dtype"], json!("f64"));
    assert_eq!(store.get_bytes(&refs.value).unwrap(), payload.data);
    assert_eq!(store.get_bundle_value(&refs.sidecar).unwrap(), payload.data);
}

#[test]
fn typed_bundle_puts_flat_sidecar_without_inline_bytes() {
    let store = tmp_store("bundle-typed");
    let meta = sample_bundle_meta();
    let payload = ValuePayload {
        dtype: DType::F64,
        shape: vec![2],
        data: vec![0u8; 16],
    };
    let refs = store.put_bundle(&meta, &payload).unwrap();

    let sidecar = store.get_sidecar_json(&refs.sidecar).unwrap();
    assert_eq!(sidecar["key"], json!("inner.eff_rank"));
    assert_eq!(sidecar["value"]["digest"], json!(refs.value.0.clone()));
    // 值不在 sidecar 里：sidecar 只记摘要。
    assert!(sidecar["value"].get("data_base64").is_none());

    let typed = store.get_sidecar(&refs.sidecar).unwrap();
    assert_eq!(typed.meta.key, "inner.eff_rank");
    assert_eq!(typed.value.digest, refs.value);
    assert_eq!(typed.value.dtype, DType::F64);
    assert_eq!(store.get_bundle_value(&refs.sidecar).unwrap(), payload.data);
}

#[test]
fn typed_bundle_rejects_dtype_mismatch() {
    let store = tmp_store("bundle-mismatch");
    let meta = sample_bundle_meta();
    let payload = ValuePayload {
        dtype: DType::F32,
        shape: vec![2],
        data: vec![0u8; 8],
    };
    assert!(store.put_bundle(&meta, &payload).is_err());
}

#[test]
fn migrate_v1_to_v2_maps_names_to_digests() {
    let v1 = json!({
        "schema": SCHEMA_SNAPSHOT_V1,
        "id": "snap-legacy",
        "created": "2026-10-01T00:00:00Z",
        "bundles": [
            format!("inner.eff_rank@{D1}"),
            format!("attn.rank@{D2}"),
        ]
    });
    let v2 = migrate_v1_to_v2(&v1).unwrap();
    assert_eq!(v2["schema"], json!(SCHEMA_SNAPSHOT_V2));
    assert_eq!(v2["id"], json!("snap-legacy"));
    assert_eq!(v2["bundles"]["inner.eff_rank"], json!(D1));
    assert_eq!(v2["bundles"]["attn.rank"], json!(D2));
    // 派生量：映射里有几个就是几个。
    assert_eq!(v2["n_bundles"], json!(2));
    // v1 的 id 搬到 v2 的 snapshot_id。
    assert_eq!(v2["snapshot_id"], json!("snap-legacy"));
}

#[test]
fn migrate_v1_to_v2_needs_resolver_when_name_has_no_digest() {
    let v1 = json!({
        "schema": SCHEMA_SNAPSHOT_V1,
        "id": "snap-files",
        "bundles": ["inner.eff_rank.json", "attn.rank.bin"]
    });
    // 没有解析器 ⇒ 拒绝迁移：宁可报错，也不填猜出来的摘要。
    assert!(matches!(
        migrate_v1_to_v2(&v1),
        Err(StoreError::Migration(_))
    ));

    let v2 = migrate_v1_to_v2_with(&v1, |name| {
        if name == "inner.eff_rank.json" {
            Some(digest_of(D1))
        } else {
            Some(digest_of(D2))
        }
    })
    .unwrap();
    assert_eq!(v2["bundles"]["inner.eff_rank"], json!(D1));
    assert_eq!(v2["bundles"]["attn.rank"], json!(D2));
}

#[test]
fn migrate_dispatches_by_schema() {
    let v1 = json!({
        "schema": SCHEMA_SNAPSHOT_V1,
        "id": "snap-dispatch",
        "bundles": [format!("inner.eff_rank@{D1}")],
    });
    assert_eq!(migrate(&v1).unwrap()["schema"], json!(SCHEMA_SNAPSHOT_V2));

    let v2 = json!({
        "schema": SCHEMA_SNAPSHOT_V2,
        "snapshot_id": "snap-dispatch",
        "bundles": { "inner.eff_rank": D1 },
    });
    assert_eq!(migrate(&v2).unwrap(), v2);

    let unknown = json!({"schema": "atlas.snapshot/9", "bundles": {}});
    assert!(matches!(
        migrate(&unknown),
        Err(StoreError::UnsupportedSchema(_))
    ));
}

#[test]
fn migrate_snapshot_resolves_digest_from_file_content() {
    let store = tmp_store("migrate-store");
    let id = "snap-v1";
    let v1 = json!({
        "schema": SCHEMA_SNAPSHOT_V1,
        "id": id,
        "bundles": ["inner.eff_rank.json"],
    });

    // v1 清单原样落盘：bundles 还是数组，写入侧的新校验不放行，只能手写。
    let manifest_path = store.snapshot_path(id).unwrap();
    std::fs::create_dir_all(manifest_path.parent().unwrap()).unwrap();
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&v1).unwrap()).unwrap();

    let bundles_dir = store.snapshot_dir(id).unwrap().join("bundles");
    std::fs::create_dir_all(&bundles_dir).unwrap();
    std::fs::write(bundles_dir.join("inner.eff_rank.json"), b"value-bytes").unwrap();

    let migrated = store.migrate_snapshot(id).unwrap();
    assert_eq!(migrated["schema"], json!(SCHEMA_SNAPSHOT_V2));
    assert_eq!(
        migrated["bundles"]["inner.eff_rank"],
        json!(sha256_hex(b"value-bytes"))
    );
    // 旧清单留了备份：迁移是单向的。
    assert!(store
        .snapshot_dir(id)
        .unwrap()
        .join("manifest.v1.json")
        .exists());
}

#[test]
fn rejects_path_traversal_in_digest_and_snapshot_id() {
    let store = tmp_store("traversal");
    assert!(matches!(
        store.object_path(&digest_of("../../etc/passwd")),
        Err(StoreError::InvalidDigest(_))
    ));
    assert!(matches!(
        store.snapshot_path("../escape"),
        Err(StoreError::InvalidField(_))
    ));
}
