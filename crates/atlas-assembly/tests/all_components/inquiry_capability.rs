//! 问题编译与能力协商面：按真实目录解析计划、无实测不产答案、缺面逐条点名。

use super::*;

#[test]
fn inquiry_plan_resolves_against_the_injected_registered_catalog() {
    // 计划引用的是目录里**真实存在**的 operation 与端口名；未注册的那条必须点名。
    let request = json!({
        "schema": "atlas.inquiry_request/1",
        "inquiry": {
            "schema": "atlas.inquiry/1",
            "id": "wiring.check",
            "question_kind": "react",
            "statement": "这个合成推导值是多少？",
            "answer_form": "value",
            "required_evidence": "computed",
            "unknowns": [{"name": "sum", "quantity": "fixture.sum"}],
            "steps": [
                {"id": "eval", "operation": "compute.evaluate", "serves": "sum",
                 "inputs": {"computation": "literal:{}"}},
                {"id": "fwd", "operation": "model.forward", "serves": "sum"}
            ]
        }
    });
    let inputs = BTreeMap::from([("request".into(), direct("atlas.inquiry_request/1", request))]);
    let planned = Catalog::discover().invoke("inquiry.plan", &inputs);
    assert_eq!(planned.status, ResultStatus::Ready, "{:#?}", planned);
    let plan = planned.output.unwrap().value;
    assert_eq!(plan["catalog_origin"], "registered_catalog", "{plan:#?}");
    assert!(
        plan["catalog_operations"].as_u64().unwrap() >= 71,
        "{plan:#?}"
    );
    assert_eq!(
        plan["steps"][0]["catalog_availability"], "ready",
        "{plan:#?}"
    );
    assert_eq!(
        plan["steps"][1]["status"], "unregistered_operation",
        "{plan:#?}"
    );
    assert_eq!(plan["execution"], "not_started", "计划本身从不执行任何东西");
    assert!(plan["unregistered_operations"]
        .as_array()
        .unwrap()
        .contains(&json!("model.forward")));
}

#[test]
fn inquiry_answer_without_observations_keeps_the_definition_and_stays_unanswered() {
    // 没有任何实测回执 ⇒ 只能部分答案 / needs_backend，绝不产出 answered。
    let inquiry = json!({
        "schema": "atlas.inquiry/1", "id": "wiring.answer", "question_kind": "reflect",
        "statement": "真实模型上这个量是多少？", "answer_form": "value",
        "required_evidence": "measured",
        "unknowns": [{"name": "y", "quantity": "readout.nll"}],
        "steps": [{"id": "s1", "operation": "model.forward", "serves": "y", "predicted": 0.5}]
    });
    let plan = json!({"schema": "atlas.inquiry_plan/1", "inquiry": "wiring.answer",
                      "status": "needs_backend",
                      "steps": [{"id": "s1", "operation": "model.forward", "serves": "y",
                                 "required_evidence": "measured", "status": "needs_backend",
                                 "catalog_availability": "absent", "predicted": 0.5}],
                      "edges": [],
                      "catalog_origin": "declared", "catalog_operations": 0,
                      "unregistered_operations": [], "deferred_steps": [],
                      "unserved_unknowns": [], "evidence_note": "x", "execution": "not_started"});
    let request = json!({"schema": "atlas.inquiry_request/1", "inquiry": inquiry, "plan": plan});
    let inputs = BTreeMap::from([("request".into(), direct("atlas.inquiry_request/1", request))]);
    let answered = Catalog::discover().invoke("inquiry.answer", &inputs);
    let value = answered.output.as_ref().unwrap().value.clone();
    assert_ne!(value["status"], json!("answered"), "{value:#?}");
    assert_eq!(
        value["evidence_ceiling"], "none",
        "无回执就没有证据上限可声称"
    );
    assert!(value["candidates"].as_array().unwrap().is_empty());
    assert_eq!(
        value["inquiry_definition"]["id"], "wiring.answer",
        "定义必须原样保留"
    );
    assert_eq!(
        value["predictions"].as_array().unwrap().len(),
        1,
        "预测要登记，不能当证据"
    );
}

#[test]
fn capability_negotiate_names_the_blocked_declaration_instead_of_answering() {
    // 「参数面可读」不等于「前向可执行」：declared 的非 ready 状态必须原样传播成阻塞边。
    let request = json!({
        "schema": "atlas.capability_request/1", "id": "wiring.capability",
        "question": "这个模型能跑前向吗？",
        "targets": [{"quantity": "readout.logits", "required_surfaces": ["activations"],
                     "requires_model_access": true}],
        "surfaces": [{"surface": "activations", "status": "not_ready",
                      "declared": {"execution": "not_ready"}}],
        "required_evidence": "measured"
    });
    let inputs = BTreeMap::from([(
        "request".into(),
        direct("atlas.capability_request/1", request),
    )]);
    let catalog = Catalog::discover();
    let negotiated = catalog.invoke("capability.negotiate", &inputs);
    assert_eq!(negotiated.status, ResultStatus::Ready, "{:#?}", negotiated);
    let contract = negotiated.output.as_ref().unwrap().value.clone();
    assert_eq!(
        contract["targets"][0]["status"], "needs_backend",
        "{contract:#?}"
    );
    assert!(!contract["targets"][0]["gaps"]
        .as_array()
        .unwrap()
        .is_empty());
    assert_eq!(
        contract["question"], "这个模型能跑前向吗？",
        "能力不足不删问题"
    );

    // 解释只摊开缺口，不新增判定。
    let explain_inputs = BTreeMap::from([(
        "contract".into(),
        direct("atlas.capability_contract/1", contract),
    )]);
    let explained = catalog.invoke("capability.explain", &explain_inputs);
    assert_eq!(explained.status, ResultStatus::Ready, "{:#?}", explained);

    // 没有任何目标量 ⇒ undetermined，不是 answerable。
    let empty = json!({"schema": "atlas.capability_request/1", "id": "wiring.capability.empty"});
    let result = catalog.invoke(
        "capability.negotiate",
        &BTreeMap::from([(
            "request".into(),
            direct("atlas.capability_request/1", empty),
        )]),
    );
    assert_eq!(result.output.unwrap().value["status"], "undetermined");
}

