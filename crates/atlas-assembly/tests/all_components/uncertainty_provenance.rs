//! 误差预算与身份面：不假设独立、无见证不出见证、同名不证明同一。

use super::*;

#[test]
fn uncertainty_propagate_refuses_to_assume_independence() {
    let request = json!({
        "schema": "atlas.error_budget_request/1", "id": "wiring.budget", "target": "f2",
        "inputs": [
            {"name": "a", "value": 1.0, "unit": "scalar", "components": ["sa"]},
            {"name": "b", "value": 2.0, "unit": "scalar", "components": ["sb"]}
        ],
        "derivation": [
            {"id": "f1", "formula": "formula f1(a: scalar, b: scalar) -> scalar = a + b", "unit": "scalar", "depends": ["a", "b"]},
            {"id": "f2", "formula": "formula f2(f1: scalar) -> scalar = 2 * f1", "unit": "scalar", "depends": ["f1"]}
        ],
        "components": [
            {"name": "sa", "kind": "measurement", "applies_to": ["a"],
             "uncertainty": {"kind": "sd", "value": 0.1, "unit": "scalar", "n": 10, "method": "fixture"}},
            {"name": "sb", "kind": "measurement", "applies_to": ["b"],
             "uncertainty": {"kind": "sd", "value": 0.2, "unit": "scalar", "n": 10, "method": "fixture"}}
        ]
    });
    let catalog = Catalog::discover();
    let inputs = BTreeMap::from([(
        "request".into(),
        direct("atlas.error_budget_request/1", request),
    )]);
    let declared = catalog.invoke("uncertainty.declare", &inputs);
    assert_eq!(declared.status, ResultStatus::Ready, "{:#?}", declared);
    let propagated = catalog.invoke("uncertainty.propagate", &inputs);
    assert_eq!(propagated.status, ResultStatus::Ready, "{:#?}", propagated);
    let budget = propagated.output.as_ref().unwrap().value.clone();
    assert_eq!(budget["independence"], "not_assumed", "{budget:#?}");
    assert!(budget["undeclared_pairs"].as_array().unwrap().len() >= 1);
    assert!(
        budget["distribution"]["sd"].is_null(),
        "未声明相关性就不给合成标准差"
    );
    assert_eq!(budget["value"], 6.0, "目标值仍由公式 AST 算出");

    let explain_inputs =
        BTreeMap::from([("budget".into(), direct("atlas.error_budget/1", budget))]);
    let explained = catalog.invoke("uncertainty.explain", &explain_inputs);
    assert_eq!(explained.status, ResultStatus::Ready, "{:#?}", explained);
}

#[test]
fn provenance_witness_and_resolve_refuse_to_invent_identity() {
    // 没有见证来源 ⇒ 不出见证，也不产出一条空身份顶替。
    let empty = json!({
        "schema": "atlas.provenance_witness_request/1", "subject": "fixture.weights",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}], "sources": []
    });
    let catalog = Catalog::discover();
    let result = catalog.invoke(
        "provenance.witness",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_witness_request/1", empty),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
    assert_eq!(result.issues[0].code, "no_witness");
    assert!(result.output.is_none(), "缺失误报成答案就是违规");

    // 有内容 ⇒ 出可复算见证，强度按声明的算法长度分级。
    let content = json!({
        "schema": "atlas.provenance_witness_request/1", "subject": "fixture.weights",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "sources": [{"content": {"name": "fixture", "shape": [2, 2]}}],
        "locator": "fixture://weights"
    });
    let witnessed = catalog.invoke(
        "provenance.witness",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_witness_request/1", content),
        )]),
    );
    assert_eq!(witnessed.status, ResultStatus::Ready, "{witnessed:#?}");
    let witness_value = witnessed.output.unwrap().value;
    assert_eq!(witness_value["basis"], "computed");
    assert_eq!(witness_value["strength"], "full_content_digest");

    // 只有名字证据 + 缺适用维度 ⇒ 整体 undetermined，逐 subject 判定保留。
    let resolve = json!({
        "schema": "atlas.provenance_request/1", "id": "wiring.provenance",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "subjects": [{"subject": "model.weights",
                      "left": {"name": "same-name"}, "right": {"name": "same-name"}}],
        "dimensions": [{"name": "corpus", "left": null, "right": null}]
    });
    let resolved = catalog.invoke(
        "provenance.resolve",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.provenance_request/1", resolve),
        )]),
    );
    assert_eq!(resolved.status, ResultStatus::Ready, "{:#?}", resolved);
    let resolution = resolved.output.as_ref().unwrap().value.clone();
    assert_eq!(resolution["status"], "undetermined", "{resolution:#?}");
    assert_eq!(
        resolution["subjects"][0]["verdict"]["status"], "unknown",
        "同名不证明同一"
    );
    assert_eq!(resolution["subjects"][0]["left"]["strength"], "missing");

    // 直接比较两侧已解析身份：短摘要相等也只给 unknown，不升级为 same。
    let compare = json!({
        "schema": "atlas.identity_compare_request/1",
        "digest_algorithms": [{"name": "sha256", "hex_length": 64}],
        "left": {"schema": "atlas.identity/1", "subject": "s", "basis": "declared",
                 "strength": "short_or_declared", "digest": "abcdef0123", "algorithm": "sha256"},
        "right": {"schema": "atlas.identity/1", "subject": "s", "basis": "declared",
                  "strength": "short_or_declared", "digest": "abcdef0123", "algorithm": "sha256"}
    });
    let compared = catalog.invoke(
        "provenance.compare",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.identity_compare_request/1", compare),
        )]),
    );
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    assert_eq!(
        compared.output.unwrap().value["verdict"]["status"],
        "unknown",
        "短摘要相等不得升级为 same"
    );
}
