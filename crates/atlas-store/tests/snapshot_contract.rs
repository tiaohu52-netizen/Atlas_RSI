//! W11：落盘 sidecar 必须声明**它自己的**契约（PROTOCOL §2）。
//!
//! 落盘的 sidecar 与 wire 上的 bundle 形状不同：wire 的 `atlas.bundle/2`
//! 把值内联成 base64，落盘的 sidecar 只记 `value.digest`（值单独存成 blob）。
//! 形状不同就必须各有一个契约 id —— 否则就会出现「盖着 bundle/2 的名却写
//! sidecar 的形状」，闸门按 bundle/2 校验必然判死，而产物本身是好的。

use std::collections::BTreeMap;

use atlas_core::{BundleKind, BundleMeta, Caliber, DType, Provenance, Scope, Unit, ValueRef};
use atlas_store::{Digest, Store, ValuePayload};
use serde_json::{json, Map};

fn tmp_store(tag: &str) -> Store {
    let dir = std::env::temp_dir().join(format!("atlas-store-contract-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    Store::open(&dir).expect("打开 store")
}

fn sample_meta() -> BundleMeta {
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
fn sidecar_declares_its_own_contract_not_the_wire_bundle() {
    let store = tmp_store("sidecar-schema");
    let payload = ValuePayload {
        dtype: DType::F64,
        shape: vec![2],
        data: vec![0u8; 16],
    };
    let put = store.put_bundle(&sample_meta(), &payload).unwrap();
    let sidecar = store.get_sidecar_json(&put.sidecar).unwrap();
    assert_eq!(
        sidecar["schema"], "atlas.bundle_sidecar/1",
        "落盘 sidecar 必须声明 sidecar 契约，不能盖着 wire bundle 的名"
    );
    assert!(sidecar["value"]["digest"].is_string(), "sidecar 的 value 必须带摘要");
    assert!(
        sidecar["value"].get("data_base64").is_none(),
        "落盘 sidecar 不带字节"
    );
    assert_eq!(sidecar["value"]["dtype"], "f64");
    assert_eq!(sidecar["value"]["shape"], json!([2]));
}

#[test]
fn manifest_bundles_map_keys_to_sidecar_digests() {
    let store = tmp_store("manifest-map");
    let payload = ValuePayload {
        dtype: DType::F64,
        shape: vec![2],
        data: vec![0u8; 16],
    };
    let put = store.put_bundle(&sample_meta(), &payload).unwrap();
    let manifest = json!({
        "schema": "atlas.snapshot/2",
        "snapshot_id": "snap-001",
        "created": "2026-10-21T00:00:00Z",
        "model": {},
        "n_bundles": 1,
        "bundles": {"inner.eff_rank": put.sidecar.0},
    });
    store.write_manifest_json("snap-001", &manifest).unwrap();
    let read = store.read_manifest_json("snap-001").unwrap();
    let digest = read["bundles"]["inner.eff_rank"].as_str().unwrap();
    let sidecar = store.get_sidecar_json(&Digest(digest.to_string())).unwrap();
    assert_eq!(sidecar["key"], "inner.eff_rank");
    let bytes = store.get_bundle_value(&Digest(digest.to_string())).unwrap();
    assert_eq!(bytes.len(), 16);
}
