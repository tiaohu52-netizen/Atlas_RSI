use super::*;

#[test]
fn bundle_v1_allows_missing_value() {
    let text = r#"{
            "schema": "atlas.bundle/1",
            "key": "a",
            "kind": "scalar",
            "unit": "nll",
            "axes": {},
            "caliber": {"estimator": "e", "rowset": "r", "n": 1, "aggregation": "m", "scope": "train"},
            "provenance": {"artifact": "a", "script": "s", "model_hash": "h", "snapshot_id": "x", "created": "t"}
        }"#;
    let bundle: BundleMetaV1 = serde_json::from_str(text).unwrap();
    assert!(bundle.value.is_none());
}

#[test]
fn snapshot_v1_bundles_are_keys() {
    let text = r#"{"schema":"atlas.snapshot/1","snapshot_id":"s","created":"t","n_bundles":2,"bundles":["a","b"]}"#;
    let snapshot: SnapshotManifestV1 = serde_json::from_str(text).unwrap();
    assert_eq!(snapshot.bundles.len(), 2);
}
