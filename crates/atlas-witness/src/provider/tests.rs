use super::*;

fn payload(sha: Option<&str>) -> Value {
    json!({
        "weights": {"path": "/ref/models", "sha256": sha},
        "window": {"tokens": 512},
        "device": "cpu",
        "torch_version": "2.7.1",
        "timestamp": "2026-11-02T00:00:00+0800",
        "script": "fixtures/real_forward/forward_measure.py",
        "measurements": [{
            "id": "p1", "status": "ready",
            "value": 3.511, "reference": 3.508, "uncertainty": 0.0
        }]
    })
}

#[test]
fn ready_reading_carries_full_provenance() {
    let readings = read_measurements(&payload(Some("sha256:abc")));
    let reading = readings.get("p1").expect("p1 应有读数");
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.value, Some(3.511));
    assert_eq!(reading.reference, Some(3.508));
    assert_eq!(reading.uncertainty, Some(0.0));
    let provenance = reading.provenance.as_ref().expect("真实读数必须带 provenance");
    assert_eq!(provenance.weights_path.as_deref(), Some("/ref/models"));
    assert_eq!(provenance.weights_sha256.as_deref(), Some("sha256:abc"));
    assert_eq!(provenance.tokens, Some(512));
    assert_eq!(provenance.device.as_deref(), Some("cpu"));
    assert_eq!(provenance.torch_version.as_deref(), Some("2.7.1"));
    assert!(provenance.timestamp.is_some());
    assert!(provenance.script.is_some());
}

#[test]
fn missing_sha256_is_undetermined_not_faked() {
    let readings = read_measurements(&payload(None));
    let reading = readings.get("p1").expect("p1 仍应出现在结果里");
    assert_eq!(reading.status, "undetermined");
    assert_eq!(reading.value, Some(3.511));
    assert!(reading.reason.as_deref().unwrap().contains("不可追溯"));
}

#[test]
fn unavailable_measurement_is_missing_without_numbers() {
    let mut value = payload(Some("sha256:abc"));
    value["measurements"] = json!([{"id": "p1", "status": "missing", "reason": "probe 未实现"}]);
    let readings = read_measurements(&value);
    let reading = readings.get("p1").unwrap();
    assert_eq!(reading.status, "missing");
    assert!(reading.value.is_none());
    assert!(reading.reference.is_none());
    assert!(reading.provenance.is_none());
}
