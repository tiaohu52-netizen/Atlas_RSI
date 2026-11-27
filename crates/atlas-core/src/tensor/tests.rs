use super::*;
use serde_json::json;

fn reference() -> TensorRef {
    TensorRef {
        source: "work/run/directions.safetensors".to_string(),
        key: "activation.task".to_string(),
        digest: "sha256:abc".to_string(),
        dtype: "f32".to_string(),
        shape: vec![3072],
        frame: "model.layers.14.native".to_string(),
        unit: None,
        meta: Map::new(),
    }
}

#[test]
fn a_complete_address_has_no_violations() {
    assert_eq!(reference().violations("baseline.log_probs"), Vec::<String>::new());
}

#[test]
fn missing_frames_and_shapes_are_rejected() {
    let mut broken = reference();
    broken.frame = String::new();
    broken.shape = vec![3072, 0];
    let messages = broken.violations("m.log_probs");
    assert!(messages.iter().any(|item| item.contains("frame")));
    assert!(messages.iter().any(|item| item.contains("0 维")));
}

#[test]
fn unit_is_optional_and_stays_are_open() {
    let value = serde_json::to_value(reference()).unwrap();
    assert!(value.get("unit").is_none());
    let mut with_stays = reference();
    with_stays.meta.insert("offset".to_string(), json!([0, 128]));
    let round_tripped: TensorRef =
        serde_json::from_value(serde_json::to_value(&with_stays).unwrap()).unwrap();
    assert_eq!(round_tripped, with_stays);
}
