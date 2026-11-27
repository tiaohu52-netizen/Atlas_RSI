use serde_json::json;

use super::{bundle_card, plain_of};

#[test]
fn plain_prefers_plain_then_meaning_then_key() {
    assert_eq!(plain_of(&json!({"plain": "甲", "meaning": "乙"}), "k", "nats"), "甲");
    assert_eq!(plain_of(&json!({"meaning": "乙"}), "k", "nats"), "乙");
    assert_eq!(plain_of(&json!({"plain": "  "}), "k", "nats"), "k（单位 nats）");
    assert_eq!(plain_of(&json!({}), "k", "nats"), "k（单位 nats）");
}

#[test]
fn card_renders_caliber_and_value_shape() {
    let bundle = json!({
        "key": "loss.x", "unit": "nats",
        "value": {"shape": [3]},
        "caliber": {"n": 3, "estimator": "model.native_causal_loss", "scope": "labels != -100"},
        "meta": {"plain": "每样本原生损失"}
    });
    let card = bundle_card("loss.x", &bundle);
    assert!(card.contains("loss.x"));
    assert!(card.contains("单位=nats"));
    assert!(card.contains("形状=[3]"));
    assert!(card.contains("n=3"));
    assert!(card.contains("估计器=model.native_causal_loss"));
    assert!(card.contains("口径=labels != -100"));
    assert!(card.contains("┗ 每样本原生损失"));
}

#[test]
fn missing_fields_stay_missing_not_filled() {
    let card = bundle_card("k", &json!({"key": "k"}));
    assert!(card.contains("单位=-"));
    assert!(card.contains("形状=-"));
    assert!(card.contains("n=-"));
    assert!(card.contains("估计器=-"));
    assert!(card.contains("口径=n/a"));
    assert!(card.contains("┗ k（单位 -）"));
}