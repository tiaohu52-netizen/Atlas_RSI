//! 轴实现检验的判定核测试：指纹是手写的常量，判定不依赖真实模型。

use super::*;

fn pair(axis: &str, left: &str, right: &str, realized: bool) -> AxisTwin {
    AxisTwin {
        axis: axis.into(),
        left_spec: format!("fictional_left_{left}"),
        right_spec: format!("fictional_right_{right}"),
        left_value: "rmsnorm".into(),
        right_value: "layernorm".into(),
        left_fingerprint: "sha256:left".into(),
        right_fingerprint: if realized {
            "sha256:right".into()
        } else {
            "sha256:left".into()
        },
        realized,
    }
}

fn document(axes: &[&str], pairs: Vec<AxisTwin>) -> AxisTwins {
    AxisTwins {
        schema: SCHEMA_FOUNDRY_AXIS_TWINS.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        spec_digest: "sha256:specs".into(),
        axes: axes.iter().map(|axis| axis.to_string()).collect(),
        input_ids: vec![1, 2, 3, 4],
        pairs,
    }
}

#[test]
fn distinct_fingerprints_on_every_declared_axis_are_sound() {
    let doc = document(
        &["norm_kind", "norm_placement"],
        vec![
            pair("norm_kind", "a", "b", true),
            pair("norm_placement", "a", "c", true),
        ],
    );
    assert!(axis_twin_violations(&doc).is_empty());
}

#[test]
fn identical_fingerprints_are_a_violation() {
    let doc = document(&["norm_kind"], vec![pair("norm_kind", "a", "b", false)]);
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("unrealized"), "{messages}");
}

#[test]
fn claiming_realized_with_equal_fingerprints_is_a_violation() {
    let mut row = pair("norm_kind", "a", "b", false);
    row.realized = true;
    let doc = document(&["norm_kind"], vec![row]);
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("重算"), "{messages}");
}

#[test]
fn every_declared_axis_needs_a_witness_pair() {
    let doc = document(
        &["norm_kind", "norm_placement"],
        vec![pair("norm_kind", "a", "b", true)],
    );
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("norm_placement"), "{messages}");
}

#[test]
fn a_pair_on_an_undeclared_axis_is_a_violation() {
    let doc = document(&["norm_kind"], vec![pair("moe", "a", "b", true)]);
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("不在 axes 声明里"), "{messages}");
}

#[test]
fn same_axis_value_on_both_sides_is_not_a_twin() {
    let mut row = pair("norm_kind", "a", "b", true);
    row.right_value = row.left_value.clone();
    let doc = document(&["norm_kind"], vec![row]);
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("不是单轴孪生"), "{messages}");
}

#[test]
fn duplicate_pairs_are_reported() {
    let doc = document(
        &["norm_kind"],
        vec![pair("norm_kind", "a", "b", true), pair("norm_kind", "a", "b", true)],
    );
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("重复"), "{messages}");
}

#[test]
fn empty_document_has_no_implementation_evidence() {
    let doc = document(&["norm_kind"], vec![]);
    let messages = axis_twin_violations(&doc).join("\n");
    assert!(messages.contains("pairs 为空"), "{messages}");
}
