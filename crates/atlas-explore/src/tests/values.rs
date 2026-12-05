//! 值解码与证据可复算：base64 / 小端浮点 / 长度错配 / 从存储重算差分。

use std::collections::BTreeMap;

use serde_json::{Map, Value as JsonValue};

use atlas_core::{BundleKind, DType, Unit};
use atlas_store::{Store, ValuePayload};

use crate::measure::base64_decode;
use crate::{recompute_delta, ExploreError, Readout};

use super::fixtures::sample_caliber;

// -----------------------------------------------------------------------
// 值解码与证据可复算
// -----------------------------------------------------------------------

#[test]
fn base64_decoder_matches_known_vectors() {
    assert_eq!(
        base64_decode("aGVsbG8=").expect("应能解码"),
        b"hello".to_vec()
    );
    assert_eq!(
        base64_decode("aGVsbG8h").expect("应能解码"),
        b"hello!".to_vec()
    );
    // 单字节的双填充也是合法的。
    assert_eq!(base64_decode("QQ==").expect("应能解码"), b"A".to_vec());
    assert!(base64_decode("aGVsbG8").is_err(), "长度不对应报错");
    assert!(base64_decode("a*=b").is_err(), "非法字符应报错");
    assert!(base64_decode("=AAA").is_err(), "填充位靠前应报错");
    assert!(base64_decode("AB=C").is_err(), "填充位之后还有数据应报错");
}

#[test]
fn values_decode_little_endian() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&1.5f64.to_le_bytes());
    bytes.extend_from_slice(&(-2.5f64).to_le_bytes());
    let readout = Readout::from_parts(
        "k",
        BundleKind::Vector,
        Unit::Count,
        sample_caliber("pool", 2),
        DType::F64,
        &[2],
        &bytes,
    )
    .expect("应能解码");
    assert_eq!(readout.values, vec![1.5, -2.5]);
}

#[test]
fn value_length_mismatch_is_refused() {
    let error = Readout::from_parts(
        "k",
        BundleKind::Vector,
        Unit::Count,
        sample_caliber("pool", 2),
        DType::F64,
        &[2],
        &[0u8; 8],
    )
    .expect_err("长度对不上必须报错");
    assert!(matches!(error, ExploreError::ValueLengthMismatch { .. }));
}

#[test]
fn delta_is_recomputable_from_the_store() {
    let dir = std::env::temp_dir().join(format!("atlas-explore-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = Store::open(&dir).expect("应能开库");

    let meta = |key: &str, rowset: &str| {
        let mut axes = BTreeMap::new();
        axes.insert(
            "position".to_string(),
            atlas_core::Axis {
                name: "position".to_string(),
                labels: vec![JsonValue::from(0i64)],
            },
        );
        atlas_core::BundleMeta {
            schema: atlas_core::SCHEMA_BUNDLE.to_string(),
            level: None,
            key: key.to_string(),
            kind: BundleKind::Vector,
            unit: Unit::Count,
            axes,
            axis_of_dim: vec!["position".to_string()],
            caliber: sample_caliber(rowset, 32),
            provenance: atlas_core::Provenance {
                artifact: Some("snap-001".to_string()),
                script: Some("python -m atlas_runtime.probes.inner".to_string()),
                model_hash: Some("deadbeef".to_string()),
                snapshot_id: Some("snap-001".to_string()),
                created: Some("2026-10-21T00:00:00+0800".to_string()),
                backend: None,
                code_version: None,
            },
            meta: Map::new(),
            reference: None,
            uncertainty: None,
            value: atlas_core::ValueRef {
                dtype: DType::F64,
                shape: vec![1],
                data_base64: String::new(),
            },
        }
    };

    let payload = |value: f64| ValuePayload {
        dtype: DType::F64,
        shape: vec![1],
        data: value.to_le_bytes().to_vec(),
    };

    let a = store
        .put_bundle(&meta("inner.eff_rank", "pool"), &payload(1.0))
        .expect("应能写库");
    let b = store
        .put_bundle(&meta("inner.eff_rank", "pool"), &payload(4.0))
        .expect("应能写库");
    let c = store
        .put_bundle(&meta("inner.eff_rank", "FINAL3"), &payload(9.0))
        .expect("应能写库");

    let recomputed = recompute_delta(&store, &a.sidecar, &b.sidecar).expect("应能重算");
    assert_eq!(recomputed.values, vec![3.0]);
    // 口径不同 ⇒ 拒绝。
    assert!(matches!(
        recompute_delta(&store, &a.sidecar, &c.sidecar),
        Err(ExploreError::CaliberMismatch { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
