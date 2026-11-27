use super::*;
use serde_json::json;

#[test]
fn digest_ignores_created_at_and_digest_field() {
    let a = json!({"meta":{"created_at":"a"},"provenance":{"digest":"old"},"x":1});
    let b = json!({"meta":{"created_at":"b"},"provenance":{"digest":"new"},"x":1});
    assert_eq!(digest_value(&a), digest_value(&b));
}

#[test]
fn digest_changes_with_decision() {
    let a = json!({"meta":{"created_at":"a"},"provenance":{"digest":""},
                   "recommendation":{"method":"lora"}});
    let b = json!({"meta":{"created_at":"a"},"provenance":{"digest":""},
                   "recommendation":{"method":null}});
    assert_ne!(digest_value(&a), digest_value(&b));
}
