//! inquiry 组件的硬规则测试：定义保留、缺后端 needs_backend、预算截断不补零、
//! 未注册 operation 点名、预测不当证据。

use serde_json::json;
use std::collections::BTreeMap;

use crate::{
    answer, define, plan, refine, Binding, Budget, DeclaredStep, Inquiry, InquiryRequest,
    OperationCatalog, OperationDecl, Observation, PortDecl, Unknown, SCHEMA_INQUIRY,
    SCHEMA_OPERATION_CATALOG,
};

fn cost(items: &[(&str, f64)]) -> BTreeMap<String, f64> {
    items
        .iter()
        .map(|(key, value)| (key.to_string(), *value))
        .collect()
}

fn step(id: &str, operation: &str, serves: &str, cost_map: BTreeMap<String, f64>) -> DeclaredStep {
    DeclaredStep {
        id: id.into(),
        operation: operation.into(),
        serves: (!serves.is_empty()).then(|| serves.to_string()),
        inputs: BTreeMap::new(),
        cost: cost_map,
        required_evidence: None,
        stop_condition: None,
        predicted: None,
        required: true,
    }
}

/// 测试用目录快照：形状取自 `atlas component catalog` 的真实字段，
/// 但内容只是夹具——组件不看名字，只看目录。
fn catalog() -> OperationCatalog {
    OperationCatalog {
        schema: SCHEMA_OPERATION_CATALOG.into(),
        origin: "registered_catalog".into(),
        generated_by: Some("atlas component catalog".into()),
        operations: vec![
            OperationDecl {
                id: "compute.evaluate".into(),
                component: "compute".into(),
                version: Some("1".into()),
                inputs: vec![PortDecl {
                    name: "computation".into(),
                    schema: "atlas.computation/2".into(),
                    required: true,
                }],
                output: Some(PortDecl {
                    name: "result".into(),
                    schema: "atlas.computation_result/2".into(),
                    required: true,
                }),
                availability: "ready".into(),
                missing: None,
            },
            OperationDecl {
                id: "marker.not_ready".into(),
                component: "marker".into(),
                version: Some("1".into()),
                inputs: vec![],
                output: None,
                availability: "not_ready".into(),
                missing: Some("夹具：声明缺执行后端".into()),
            },
        ],
    }
}

fn inquiry() -> Inquiry {
    Inquiry {
        schema: SCHEMA_INQUIRY.into(),
        id: "q.reflect.nll".into(),
        question_kind: "reflect".into(),
        statement: "这个模型在该任务上的读数是多少？".into(),
        bindings: vec![Binding {
            role: "model".into(),
            reference: "models/fixture".into(),
            schema: None,
        }],
        unknowns: vec![Unknown {
            name: "nll".into(),
            quantity: "readout.nll".into(),
            answer_form: Some("value".into()),
            acceptable_evidence: vec!["measured".into()],
            note: None,
        }],
        answer_form: "value".into(),
        required_evidence: "measured".into(),
        budget: Budget::default(),
        steps: vec![step("eval", "compute.evaluate", "nll", cost(&[("forwards", 1.0)]))],
        ..Inquiry::default()
    }
}

#[test]
fn definition_survives_without_any_backend() {
    let defined = define(&inquiry());
    assert_eq!(defined.status.as_deref(), Some("defined"));
    // 空目录：没有任何已注册 operation，问题定义仍必须成立。
    let planned = plan(&inquiry(), &OperationCatalog::empty());
    assert_eq!(planned.status, "partial");
    assert_eq!(planned.unregistered_operations, vec!["compute.evaluate"]);
    assert_eq!(planned.steps.len(), 1, "未注册不删除步骤");
    assert_eq!(planned.steps[0].status, "unregistered_operation");
    assert_eq!(planned.catalog_operations, 0);

    let answered = answer(
        &InquiryRequest {
            inquiry: Some(defined.clone()),
            plan: Some(planned.clone()),
            ..InquiryRequest::default()
        },
        &planned,
        &defined,
    );
    assert_eq!(answered.status, "needs_backend");
    assert_eq!(answered.inquiry_definition.statement, defined.statement, "定义保留");
    assert!(answered.candidates.is_empty(), "没有回执就不许编值");
    assert!(!answered.unexecuted_edges.is_empty());
    assert_eq!(answered.evidence_ceiling, "none");
    assert_eq!(answered.unresolved, vec!["nll".to_string()]);
}

#[test]
fn plan_only_references_registered_operations_and_names_the_missing_edge() {
    let planned = plan(&inquiry(), &catalog());
    assert_eq!(planned.status, "planned");
    assert!(planned.unregistered_operations.is_empty());
    assert_eq!(planned.catalog_origin, "registered_catalog");
    assert_eq!(planned.catalog_operations, 2);

    let mut widened = inquiry();
    widened
        .steps
        .push(step("ghost", "does.not_exist", "nll", cost(&[("forwards", 1.0)])));
    let planned = plan(&widened, &catalog());
    assert_eq!(planned.status, "partial");
    assert_eq!(planned.unregistered_operations, vec!["does.not_exist"]);
    assert!(planned
        .issues
        .iter()
        .any(|issue| issue.code == "unregistered_operation"));
    assert_eq!(planned.steps.len(), 2, "未知 operation 留在原位，不静默替换");
}

#[test]
fn not_ready_catalog_entry_propagates_as_needs_backend() {
    let mut target = inquiry();
    target.steps = vec![step("eval", "marker.not_ready", "nll", cost(&[("forwards", 1.0)]))];
    let planned = plan(&target, &catalog());
    assert_eq!(planned.status, "needs_backend");
    assert_eq!(planned.steps[0].status, "needs_backend");
    assert_eq!(planned.steps[0].catalog_availability, "not_ready");

    let answered = answer(
        &InquiryRequest {
            inquiry: Some(target.clone()),
            plan: Some(planned.clone()),
            ..InquiryRequest::default()
        },
        &planned,
        &target,
    );
    assert_eq!(answered.status, "needs_backend");
    assert!(answered
        .needs_backend
        .iter()
        .any(|item| item.contains("marker.not_ready")));
    assert_eq!(answered.inquiry_definition.id, target.id);
    assert!(answered.claim_boundary.contains("缺的是可执行后端"));
}

#[test]
fn budget_truncation_returns_partial_answer_and_keeps_unexecuted_edges() {
    let mut wide = inquiry();
    wide.budget = Budget {
        limits: cost(&[("forwards", 2.0)]),
        basis: Default::default(),
    };
    wide.steps = vec![
        step("a", "compute.evaluate", "nll", cost(&[("forwards", 1.0)])),
        step("b", "compute.evaluate", "nll", cost(&[("forwards", 1.0)])),
        step("c", "compute.evaluate", "nll", cost(&[("forwards", 1.0)])),
    ];
    // a → b → c 的依赖链，保证确定的执行序，预算只够前两步。
    wide.steps[1]
        .inputs
        .insert("computation".into(), "step:a:result".to_string());
    wide.steps[2]
        .inputs
        .insert("computation".into(), "step:b:result".to_string());

    let planned = plan(&wide, &catalog());
    assert_eq!(planned.deferred_steps, vec!["c"]);
    assert_eq!(planned.status, "partial");
    assert_eq!(planned.steps.len(), 3, "预算只限制执行，不缩小定义");

    let request = InquiryRequest {
        inquiry: Some(wide.clone()),
        plan: Some(planned.clone()),
        observations: vec![
            Observation {
                step: "a".into(),
                port: "result".into(),
                value: Some(json!(2.4)),
                evidence: "measured".into(),
                reference: None,
                provenance: Some(json!({"backend": "fixture"})),
                status: Some("ok".into()),
            },
            Observation {
                step: "b".into(),
                port: "result".into(),
                value: Some(json!(2.5)),
                evidence: "measured".into(),
                reference: None,
                provenance: None,
                status: Some("ok".into()),
            },
        ],
        ..InquiryRequest::default()
    };
    let answered = answer(&request, &planned, &wide);
    assert_eq!(answered.status, "answered");
    assert_eq!(answered.candidates.len(), 2);
    assert!(answered.deferred_steps.contains(&"c".to_string()));
    assert!(answered
        .unexecuted_edges
        .iter()
        .any(|edge| edge.contains("step:b->c")));
    // 被推迟的第三步没有补零值。
    assert!(!answered
        .candidates
        .iter()
        .any(|candidate| candidate.step == "c"));
}

#[test]
fn budget_cut_leaves_answer_partial_when_only_part_ran() {
    let mut wide = inquiry();
    wide.budget = Budget {
        limits: cost(&[("forwards", 1.0)]),
        basis: Default::default(),
    };
    wide.unknowns.push(Unknown {
        name: "delta".into(),
        quantity: "readout.delta".into(),
        answer_form: Some("value".into()),
        acceptable_evidence: vec!["measured".into()],
        note: None,
    });
    wide.steps = vec![
        step("a", "compute.evaluate", "nll", cost(&[("forwards", 1.0)])),
        step("b", "compute.evaluate", "delta", cost(&[("forwards", 1.0)])),
    ];
    let planned = plan(&wide, &catalog());
    assert_eq!(planned.deferred_steps, vec!["b"]);
    let request = InquiryRequest {
        inquiry: Some(wide.clone()),
        plan: Some(planned.clone()),
        observations: vec![Observation {
            step: "a".into(),
            port: "result".into(),
            value: Some(json!(1.5)),
            evidence: "measured".into(),
            reference: None,
            provenance: None,
            status: Some("ok".into()),
        }],
        ..InquiryRequest::default()
    };
    let answered = answer(&request, &planned, &wide);
    assert_eq!(answered.status, "partial");
    assert_eq!(answered.resolved, vec!["nll".to_string()]);
    assert_eq!(answered.unresolved, vec!["delta".to_string()]);
    assert!(answered
        .issues
        .iter()
        .any(|issue| issue.code == "deferred_by_budget"));
    // 缺的那一半没有被补成 0。
    assert_eq!(answered.candidates.len(), 1);
}

#[test]
fn unknown_cost_is_not_assumed_free() {
    let mut target = inquiry();
    target.budget.limits.insert("forwards".into(), 2.0);
    target.steps = vec![
        step("a", "compute.evaluate", "nll", cost(&[("forwards", 1.0)])),
        step("b", "compute.evaluate", "nll", BTreeMap::new()),
    ];
    let planned = plan(&target, &catalog());
    assert_eq!(planned.deferred_steps, vec!["b"]);
    assert!(planned.issues.iter().any(|issue| issue.code == "missing_cost"));
    assert_eq!(planned.unknown_cost_dimensions, vec!["forwards".to_string()]);
}

#[test]
fn predictions_never_count_as_evidence() {
    let mut target = inquiry();
    target.steps[0].predicted = Some(json!(3.1));
    let planned = plan(&target, &catalog());
    assert_eq!(planned.steps[0].predicted, Some(json!(3.1)));

    let answered = answer(
        &InquiryRequest {
            inquiry: Some(target.clone()),
            plan: Some(planned.clone()),
            ..InquiryRequest::default()
        },
        &planned,
        &target,
    );
    assert!(answered.candidates.is_empty());
    assert_eq!(answered.predictions.len(), 1);
    assert_ne!(answered.status, "answered");

    // 回执自称 predicted 也不算证据。
    let request = InquiryRequest {
        inquiry: Some(target.clone()),
        plan: Some(planned.clone()),
        observations: vec![Observation {
            step: "eval".into(),
            port: "result".into(),
            value: Some(json!(3.1)),
            evidence: "predicted".into(),
            reference: None,
            provenance: None,
            status: Some("ok".into()),
        }],
        ..InquiryRequest::default()
    };
    let answered = answer(&request, &planned, &target);
    assert_eq!(answered.evidence_ceiling, "none");
    assert!(answered
        .issues
        .iter()
        .any(|issue| issue.code == "prediction_is_not_evidence"));
    assert!(answered.resolved.is_empty());
}

#[test]
fn declared_evidence_grade_must_be_met() {
    let planned = plan(&inquiry(), &catalog());
    let request = InquiryRequest {
        inquiry: Some(inquiry()),
        plan: Some(planned.clone()),
        observations: vec![Observation {
            step: "eval".into(),
            port: "result".into(),
            value: Some(json!(2.4)),
            evidence: "declared".into(),
            reference: None,
            provenance: None,
            status: Some("ok".into()),
        }],
        ..InquiryRequest::default()
    };
    let answered = answer(&request, &planned, &inquiry());
    assert_eq!(answered.status, "partial", "declared 不满足 measured 要求");
    assert!(answered
        .issues
        .iter()
        .any(|issue| issue.code == "evidence_below_requirement"));
    assert_eq!(answered.candidates.len(), 1, "候选仍保留，只是等级不足");
}

#[test]
fn cycles_are_reported_not_silently_broken() {
    let mut target = inquiry();
    target.steps = vec![
        step("a", "compute.evaluate", "nll", BTreeMap::new()),
        step("b", "compute.evaluate", "nll", BTreeMap::new()),
    ];
    target.steps[0]
        .inputs
        .insert("computation".into(), "step:b:result".to_string());
    target.steps[1]
        .inputs
        .insert("computation".into(), "step:a:result".to_string());
    let planned = plan(&target, &catalog());
    assert_eq!(planned.status, "undetermined");
    assert!(planned.issues.iter().any(|issue| issue.code == "cycle"));
}

#[test]
fn refine_keeps_definition_and_moves_resolved_unknowns_to_bindings() {
    let planned = plan(&inquiry(), &catalog());
    let request = InquiryRequest {
        inquiry: Some(inquiry()),
        plan: Some(planned.clone()),
        observations: vec![Observation {
            step: "eval".into(),
            port: "result".into(),
            value: Some(json!("2.4")),
            evidence: "measured".into(),
            reference: None,
            provenance: None,
            status: Some("ok".into()),
        }],
        ..InquiryRequest::default()
    };
    let answered = answer(&request, &planned, &inquiry());
    assert_eq!(answered.status, "answered");
    let refined = refine(&request, &inquiry(), &answered);
    assert_eq!(refined.revision, 1);
    assert_eq!(refined.refines.as_deref(), Some("q.reflect.nll"));
    assert!(refined.unknowns.is_empty(), "已解决的未知量不再要求测量");
    assert!(refined
        .bindings
        .iter()
        .any(|binding| binding.role == "resolved:nll"));
    assert_eq!(refined.statement, inquiry().statement);
    assert_eq!(refined.question_kind, "reflect");
    assert!(refined
        .issues
        .iter()
        .any(|issue| issue.code == "refined_from_answer"));
}

#[test]
fn cross_source_plan_is_refused() {
    let planned = plan(&inquiry(), &catalog());
    let mut other = inquiry();
    other.id = "q.other".into();
    let answered = answer(
        &InquiryRequest {
            inquiry: Some(other.clone()),
            plan: Some(planned.clone()),
            ..InquiryRequest::default()
        },
        &planned,
        &other,
    );
    assert_eq!(answered.status, "undetermined");
    assert!(answered
        .issues
        .iter()
        .any(|issue| issue.code == "plan_source_mismatch"));
}

#[test]
fn define_rejects_incomplete_questions_but_keeps_them_addressable() {
    let broken = Inquiry {
        id: " ".into(),
        ..Inquiry::default()
    };
    let defined = define(&broken);
    assert_eq!(defined.status.as_deref(), Some("invalid"));
    assert!(defined
        .issues
        .iter()
        .any(|issue| issue.code == "missing_statement"));
    assert_eq!(defined.schema, SCHEMA_INQUIRY);
}

#[test]
fn unserved_unknown_is_named_not_dropped() {
    let mut target = inquiry();
    target.unknowns.push(Unknown {
        name: "orphan".into(),
        quantity: "anything".into(),
        answer_form: None,
        acceptable_evidence: vec![],
        note: None,
    });
    let planned = plan(&target, &catalog());
    assert_eq!(planned.unserved_unknowns, vec!["orphan".to_string()]);
    assert!(planned
        .issues
        .iter()
        .any(|issue| issue.code == "unserved_unknown"));
    assert_eq!(planned.status, "partial");
}

#[test]
fn unknown_port_binding_is_named() {
    let mut target = inquiry();
    target.steps[0]
        .inputs
        .insert("nope".into(), "inquiry:model".to_string());
    let planned = plan(&target, &catalog());
    assert_eq!(planned.steps[0].status, "invalid_binding");
    assert!(planned
        .issues
        .iter()
        .any(|issue| issue.code == "unknown_port"));
}
