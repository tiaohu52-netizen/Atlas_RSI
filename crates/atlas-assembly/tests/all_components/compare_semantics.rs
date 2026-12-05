//! 比较语义面：复算关系、保留外部声明与调用方缺口、自相矛盾证据不被盖章。

use super::*;

/// 待复算的比较声明：两侧身份一致，容差显式给出（Atlas 不预置容差）。
fn comparison_declaration(left: f64, right: f64) -> serde_json::Value {
    json!({
        "schema": "atlas.comparison/1",
        "id": "assembly-compare",
        "attempted_operation": "atlas.compare.equal_within_tolerance",
        "left": {
            "artifact": "fixture://left", "output": "o.value",
            "identity": {"quantity": "fixture.value", "scope": "n/a", "unit": "ratio", "estimator": "fixture"},
            "value": left
        },
        "right": {
            "artifact": "fixture://right", "output": "o.value",
            "identity": {"quantity": "fixture.value", "scope": "n/a", "unit": "ratio", "estimator": "fixture"},
            "value": right
        },
        "relation": {
            "relation": "equal_within_tolerance",
            "domain": "fixture 域",
            "tolerance": 1e-9,
            "proof_input": {
                "argv": ["atlas", "check", "fixture"],
                "dataset": "fixture://comparison"
            }
        },
        "execution_status": "ok",
        "payload_kind": "point",
        "relation_outcome": "undetermined",
        "transport_candidate": "not_required",
        "transport_validation": "not_applicable",
        "unexplained": [],
        "provenance": {
            "produced_by": "assembly test",
            "argv": ["atlas", "compute", "compare", "fixture://left", "fixture://right"],
            "meta": {
                "derivation": {"kind": "fixture-comparison", "version": "1"},
                "claim_boundary": {"level": "synthetic", "statement": "fixture comparison only"}
            }
        }
    })
}

fn compare(declaration: serde_json::Value) -> OperationResult {
    let inputs = BTreeMap::from([(
        "comparison".into(),
        direct("atlas.comparison/1", declaration),
    )]);
    Catalog::discover().invoke("compute.compare", &inputs)
}

#[test]
fn compute_compare_recomputes_the_relation_and_keeps_caller_declared_gaps() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["unexplained"] = json!(["调用方声明的缺口：拒绝把候选映射升级为已验证"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(
        comparison["relation_outcome"],
        "approximate_within_tolerance"
    );
    assert_eq!(comparison["difference"], 0.0);
    assert_eq!(
        comparison["unexplained"],
        json!(["调用方声明的缺口：拒绝把候选映射升级为已验证"])
    );

    // 缺容差时 verdict 自己产生缺口；调用方的缺口追加在后，不替换它。
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"]
        .as_object_mut()
        .unwrap()
        .remove("tolerance");
    declaration["unexplained"] = json!(["调用方声明的缺口"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(comparison["relation_outcome"], "undetermined");
    assert_eq!(comparison["execution_status"], "undetermined");
    assert_eq!(
        comparison["unexplained"],
        json!(["tolerance", "调用方声明的缺口"])
    );
}

#[test]
fn compute_compare_keeps_evidenced_external_relation_claims_instead_of_downgrading_them() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"] = json!({
        "relation": "external_two_one_sided_test",
        "domain": "fixture 域",
        "proof": "preregistration:fixture",
        "meta": {
            "proof_input": {
                "argv": ["atlas", "check", "fixture"],
                "dataset": "fixture://comparison"
            }
        }
    });
    declaration["attempted_operation"] = json!("atlas.compare.external_two_one_sided_test");
    declaration["relation_outcome"] = json!("empirical_equivalence_supported");
    declaration["reference"] =
        json!({"kind": "ideal", "value": 0.0, "unit": "ratio", "source": "fixture-null"});
    declaration["uncertainty"] = json!({"kind": "external", "source": "fixture-ci"});
    declaration["unexplained"] = json!(["外部检验由声明方执行，Atlas 不复算"]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Ready, "{:#?}", compared);
    let comparison = compared.output.unwrap().value;
    assert_eq!(
        comparison["relation_outcome"],
        "empirical_equivalence_supported"
    );
    assert!(comparison["unexplained"][0]
        .as_str()
        .unwrap()
        .contains("external_two_one_sided_test"));
    assert_eq!(
        comparison["unexplained"][1],
        "外部检验由声明方执行，Atlas 不复算"
    );

    // 外部统计结论不是口号：缺 reference / uncertainty / proof 必须被自检拒绝。
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["relation"] = json!({"relation": "external_two_one_sided_test", "domain": "fixture 域", "proof": "preregistration:fixture"});
    declaration["relation_outcome"] = json!("empirical_equivalence_supported");
    declaration["uncertainty"] = json!({"kind": "external", "source": "fixture-ci"});
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("reference"),
        "{:#?}",
        compared
    );
}

#[test]
fn compute_compare_rejects_self_contradictory_evidence_instead_of_stamping_it() {
    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["unexplained"] = json!([""]);
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("unexplained[0]"),
        "{:#?}",
        compared
    );

    let mut declaration = comparison_declaration(2.0, 2.0);
    declaration["transport_validation"] = json!("validated");
    let compared = compare(declaration);
    assert_eq!(compared.status, ResultStatus::Error, "{:#?}", compared);
    assert_eq!(compared.issues[0].code, "comparison_self_check");
    assert!(
        compared.issues[0].message.contains("reference"),
        "{:#?}",
        compared
    );
}
