use super::*;

fn minimal() -> serde_json::Value {
    serde_json::json!({
        "schema": SCHEMA_FIELD_PROBE,
        "model": {"id": "any:model"},
        "corpus": {"id": "any:corpus"},
        "modules": [{"role": "mlp", "target_rms_weight": 1.0, "weight_numel": 4.0}]
    })
}

#[test]
fn accepts_minimal_open_field() {
    let artifact: FieldProbeArtifact =
        serde_json::from_value(minimal()).expect("最小场应被接受");
    artifact.validate().expect("最小场应通过契约");
}

#[test]
fn accepts_unknown_roles_and_extra_sections() {
    let mut value = minimal();
    value["modules"][0]["role"] = serde_json::json!("moe.expert.7");
    value["modules"][0]["tower"] = serde_json::json!("vision");
    value["layers"] = serde_json::json!([{"layer": 0, "numel": 4.0}]);
    let artifact: FieldProbeArtifact =
        serde_json::from_value(value).expect("未知角色与扩展字段应被接受");
    artifact.validate().expect("开放场应通过契约");
}

#[test]
fn rejects_wrong_schema_and_empty_roles() {
    let mut wrong = minimal();
    wrong["schema"] = serde_json::json!("atlas.other/1");
    let artifact: FieldProbeArtifact = serde_json::from_value(wrong).expect("字段结构仍可解析");
    assert!(artifact.validate().is_err());

    let mut empty_role = minimal();
    empty_role["modules"][0]["role"] = serde_json::json!(" ");
    let artifact: FieldProbeArtifact =
        serde_json::from_value(empty_role).expect("字段结构仍可解析");
    assert!(artifact.validate().is_err());
}
