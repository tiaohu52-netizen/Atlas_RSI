//! 证据能力：可回答性一族（需求 / 谓词 / 精度 / 截断 / any）。

use super::*;


#[test]
fn answerable_passes_declared_requirement_and_predicate() {
    let report = assess_answerability(&answerable_request(has("nll"), evidence("ok", Some(NEXT_TOKEN))))
        .expect("声明与证据一致时应给出判定");
    assert_eq!(report.status, EvidenceStatus::Answerable);
    assert_eq!(report.satisfied, vec!["nll".to_string()]);
    assert!(report.missing.is_empty() && report.blocked.is_empty());
    assert_eq!((report.id.as_str(), report.envelope.as_str()), ("request.nll.assessment", "scope.nll"));
    assert_eq!(report.predicate_trace.last().unwrap().result, "true");
    assert!(report.caveat.contains("统计充分性"));

    // 生产载荷逐字读进契约：字段名或形状一变，这里就失败。
    let request: AnswerableRequest = serde_json::from_str(CLOVER_PAYLOAD).expect("clover 生产载荷必须能读进契约");
    assert_eq!((request.id.as_str(), request.envelope.problem_family.as_str()), ("clover.ppl", "ppl"));
    assert_eq!(request.envelope.target_question.id, "q");
    let declared = &request.envelope.requirements[0];
    assert_eq!((declared.id.as_str(), declared.role.as_str()), ("ppl", "measurement"));
    assert!(declared.required);
    assert_eq!(declared.accepted_statuses, vec!["ok".to_string()]);
    assert_eq!(declared.identity.quantity, "model.perplexity");
    assert_eq!(declared.identity.unit.as_deref(), Some("ratio"));
    assert_eq!(declared.identity.estimator.as_deref(), Some("llama.cpp perplexity"));
    assert_eq!(declared.identity.scope.as_deref(), Some("context-64-last-half"));
    assert_eq!(declared.identity.model.as_ref().expect("声明了模型内容").kind, "weights_sha256");
    assert!(matches!(&request.envelope.predicate, Predicate::Has { statistic } if statistic == "ppl"));
    let reading = &request.evidence.statistics[0];
    assert_eq!((reading.status.as_str(), reading.value), ("ok", Some(4.5459)));
    let reference = reading.evidence.as_ref().expect("读数必须带产物引用");
    assert_eq!(reference.schema, "atlas.backend_result/1");
    assert_eq!(
        reference.digest.as_deref(),
        Some("sha256:c459491c234be36a8de59e7eceebf425f0847d0f8a1e5e65f170306771cb5cf5")
    );
    let round_trip: AnswerableRequest = serde_json::from_value(serde_json::to_value(&request).unwrap()).unwrap();
    assert_eq!(round_trip, request);
    let report = assess_answerability(&request).expect("clover 声明应可判定");
    assert_eq!(report.status, EvidenceStatus::Answerable);
    assert_eq!(report.satisfied, vec!["ppl".to_string()]);
    assert_eq!(report.envelope, "clover.scope");
}

#[test]
fn missing_required_statistic_is_insufficient() {
    let empty = EvidenceSummary {
        schema: "atlas.evidence_summary/1".into(),
        id: "evidence.empty".into(),
        model: content("weights_sha256", FROM),
        statistics: Vec::new(),
    };
    let report = assess_answerability(&answerable_request(has("nll"), empty)).expect("缺席是判定结果，不是错误");
    assert_eq!(report.status, EvidenceStatus::Insufficient);
    assert_eq!(report.missing, vec!["nll".to_string()]);
    assert!(report.satisfied.is_empty());
    let step = report.predicate_trace.last().expect("谓词轨迹必须留下");
    assert_eq!(step.result, "unknown");
    assert!(step.detail.as_deref().unwrap_or_default().contains("没有统计量"), "缺席要写出原因：{:?}", step.detail);
}

#[test]
fn status_and_truncation_mismatch_are_blocked() {
    let wrong_status = assess_answerability(&answerable_request(has("nll"), evidence("needs_backend", Some(NEXT_TOKEN))))
        .expect("状态不符是判定结果");
    assert_eq!(wrong_status.status, EvidenceStatus::Insufficient);
    assert_eq!(wrong_status.blocked, vec!["nll".to_string()]);
    assert!(wrong_status.missing.is_empty());

    let mut request = answerable_request(has("nll"), evidence("ok", Some(NEXT_TOKEN)));
    request.envelope.requirements[0].truncation = Some("last-half".into());
    let undeclared = assess_answerability(&request).expect("证据没声明截断也是判定结果");
    assert_eq!(undeclared.blocked, vec!["nll".to_string()]);

    request.evidence.statistics[0].truncation = Some("full".into());
    let mismatched = assess_answerability(&request).expect("截断不符是判定结果");
    assert_eq!(mismatched.blocked, vec!["nll".to_string()]);
    assert_ne!(mismatched.status, EvidenceStatus::Answerable);

    request.evidence.statistics[0].truncation = Some("last-half".into());
    let matched = assess_answerability(&request).expect("截断一致时应可通过");
    assert_eq!(matched.status, EvidenceStatus::Answerable);
    assert_eq!(matched.satisfied, vec!["nll".to_string()]);
}

#[test]
fn min_precision_requires_declared_comparable_uncertainty() {
    let mut request = answerable_request(has("nll"), evidence("ok", Some(NEXT_TOKEN)));
    request.envelope.requirements[0].min_precision = Some(number(0.01, Some("nll")));
    let undeclared = assess_answerability(&request).expect("缺不确定度是判定结果");
    assert_eq!(undeclared.blocked, vec!["nll".to_string()]);

    request.evidence.statistics[0].uncertainty = Some(0.02);
    assert_eq!(assess_answerability(&request).unwrap().status, EvidenceStatus::Insufficient);

    request.evidence.statistics[0].uncertainty = Some(0.005);
    assert_eq!(assess_answerability(&request).unwrap().status, EvidenceStatus::Answerable);

    request.envelope.requirements[0].min_precision = Some(number(0.01, Some("count")));
    let incomparable = assess_answerability(&request).expect("单位不可比是判定结果");
    assert_eq!(incomparable.status, EvidenceStatus::Insufficient);
    assert_eq!(incomparable.blocked, vec!["nll".to_string()]);
}

#[test]
fn optional_requirement_missing_does_not_gate() {
    let mut request = answerable_request(
        Predicate::All { items: vec![has("nll")] },
        evidence("ok", Some(NEXT_TOKEN)),
    );
    let mut optional = requirement_with("cov", "cov_bb", "coupling.cov_bb", "count");
    optional.required = false;
    request.envelope.requirements.push(optional);
    let report = assess_answerability(&request).expect("可选需求缺失不应报错");
    assert_eq!(report.status, EvidenceStatus::Answerable);
    assert_eq!(report.satisfied, vec!["nll".to_string()]);
    assert_eq!(report.optional_missing, vec!["cov".to_string()]);
    assert!(report.missing.is_empty() && report.blocked.is_empty());
    assert_eq!(report.predicate_trace.last().unwrap().result, "true");

    let mut blocked = request;
    blocked.evidence.statistics.push(statistic_with("cov_bb", "coupling.cov_bb", "count", "needs_backend", Some(1.0)));
    let report = assess_answerability(&blocked).expect("可选需求不符也不应降级");
    assert_eq!(report.status, EvidenceStatus::Answerable);
    assert_eq!(report.optional_blocked, vec!["cov".to_string()]);
    assert!(report.optional_missing.is_empty());
}

#[test]
fn rejected_optional_statistic_cannot_satisfy_comparison() {
    let mut request = answerable_request(
        compare("cov_bb", CompareOp::Gt, number(0.0, Some("count"))),
        summary(vec![statistic_with("cov_bb", "coupling.cov_bb", "count", "needs_backend", Some(2.0))]),
    );
    let mut optional = requirement_with("cov", "cov_bb", "coupling.cov_bb", "count");
    optional.required = false;
    request.envelope.requirements = vec![optional];
    let result = assess_answerability(&request).expect("未通过要求的读数应落到延迟状态");
    assert_eq!(result.status, EvidenceStatus::Undetermined);
    assert_eq!(result.optional_blocked, vec!["cov".to_string()]);
    let step = result.predicate_trace.last().expect("比较必须留下轨迹");
    assert_eq!(step.result, "unknown");
    assert_eq!(step.detail.as_deref(), Some("统计量缺失或未通过要求，不能用于比较"));
}

#[test]
fn predicate_must_reference_declared_statistics() {
    let report = assess_answerability(&answerable_request(any(vec![has("nll"), has("ghost")]), evidence("ok", Some(NEXT_TOKEN))))
        .expect("引用未声明统计量要落到 invalid 判定，而不是报错或放行");
    assert_eq!(report.status, EvidenceStatus::Invalid);
    assert!(report.satisfied.is_empty() && report.missing.is_empty() && report.blocked.is_empty(), "声明错误不能伪装成部分成功");
    let step = &report.predicate_trace[0];
    assert_eq!((step.node.as_str(), step.result.as_str()), ("declared_statistics", "invalid"));
    assert!(step.detail.as_deref().unwrap_or_default().contains("ghost"));
    assert!(report.caveat.contains("未声明的引用是声明错误"));
}

#[test]
fn unit_mismatch_in_predicate_is_invalid_not_coerced() {
    let mismatched = assess_answerability(&answerable_request(
        compare("nll", CompareOp::Lt, number(4.0, Some("count"))),
        evidence("ok", Some(NEXT_TOKEN)),
    ))
    .expect("单位不符是声明错误，要给出 invalid");
    assert_eq!(mismatched.status, EvidenceStatus::Invalid);
    assert_eq!(mismatched.satisfied, vec!["nll".to_string()]);
    let step = mismatched.predicate_trace.last().expect("比较必须留下轨迹");
    assert_eq!(step.result, "invalid");
    assert_eq!(step.detail.as_deref(), Some("单位不匹配：nll vs count"));

    // 同一个量、不同写法：可比性由 atlas-formula 的单位代数判，不做字节相等。
    let mut algebra = answerable_request(
        compare("cov", CompareOp::Ge, number(1.0, Some("count*seconds"))),
        summary(vec![statistic_with("cov", "coupling.cov", "seconds*count", "ok", Some(2.0))]),
    );
    algebra.envelope.requirements = vec![requirement_with("cov", "cov", "coupling.cov", "seconds*count")];
    let report = assess_answerability(&algebra).expect("代数等价单位应可比");
    assert_eq!(report.status, EvidenceStatus::Answerable);
    assert_eq!(report.satisfied, vec!["cov".to_string()]);
}

#[test]
fn any_with_unknown_branch_is_undetermined() {
    let mut request = answerable_request(
        any(vec![status_is("nll", "cached"), has("cov_bb")]),
        evidence("ok", Some(NEXT_TOKEN)),
    );
    let mut optional = requirement_with("cov", "cov_bb", "coupling.cov_bb", "count");
    optional.required = false;
    request.envelope.requirements.push(optional);
    let report = assess_answerability(&request).expect("无法判定必须落进 undetermined");
    assert_eq!(report.satisfied, vec!["nll".to_string()]);
    assert_eq!(report.optional_missing, vec!["cov".to_string()]);
    assert_eq!(report.status, EvidenceStatus::Undetermined);
    let step = report.predicate_trace.last().expect("any 必须留下轨迹");
    assert_eq!((step.node.as_str(), step.result.as_str()), ("any", "unknown"));
    assert!(step.detail.is_none(), "组合节点的原因在叶子上，不重复一份");
}

#[test]
fn one_evidence_summary_answers_two_questions() {
    let shared = summary(vec![
        statistic_with("nll", "intervene.nll", "nll", "ok", Some(NEXT_TOKEN)),
        statistic_with("entropy", "intervene.entropy", "nll", "ok", Some(4.015_309_333_801_269_5)),
    ]);
    let perplexity = answerable_request(has("nll"), shared.clone());
    let mut scope = envelope(
        vec![requirement_with("entropy", "entropy", "intervene.entropy", "nll")],
        has("entropy"),
    );
    scope.id = "scope.entropy".into();
    scope.problem_family = "entropy".into();
    scope.target_question = TargetQuestion { id: "q2".into(), statement: "is the declared entropy reading measured?".into() };
    let entropy = AnswerableRequest { schema: SCHEMA_ANSWERABLE_REQUEST.into(), id: "request.entropy".into(), envelope: scope, evidence: shared.clone() };

    let first = assess_answerability(&perplexity).expect("第一问应可回答");
    let second = assess_answerability(&entropy).expect("同一份证据应能回答第二问");
    assert_eq!(first.status, EvidenceStatus::Answerable);
    assert_eq!(first.satisfied, vec!["nll".to_string()]);
    assert_eq!(second.status, EvidenceStatus::Answerable);
    assert_eq!(second.satisfied, vec!["entropy".to_string()]);
    assert_eq!((first.envelope.as_str(), second.envelope.as_str()), ("scope.nll", "scope.entropy"));
    // 判定不改变证据本身。
    assert_eq!(perplexity.evidence, shared);
    assert_eq!(entropy.evidence, shared);
}

#[test]
fn duplicate_ids_and_empty_declaration_are_rejected() {
    let mut request = answerable_request(has("nll"), evidence("ok", Some(NEXT_TOKEN)));
    request.envelope.requirements.push(requirement("nll", "other"));
    assert!(assess_answerability(&request).expect_err("requirement id 重复是声明错误").contains("requirement id 重复"));

    request.envelope.requirements[1] = requirement("other_req", "nll");
    assert!(assess_answerability(&request).expect_err("统计量 id 重复是声明错误").contains("统计量 id 重复"));

    request.envelope.requirements[1] = requirement("other_req", "other");
    request.evidence.statistics.push(statistic("nll", "ok", Some(1.0)));
    assert!(assess_answerability(&request).expect_err("同一条读数出现两次是声明错误").contains("证据里的统计量 id 重复"));

    request.evidence.statistics.truncate(1);
    request.envelope.requirements.clear();
    assert!(assess_answerability(&request).expect_err("空声明不能给出判定").contains("没有任何 requirement"));

    let mut wrong_schema = answerable_request(has("nll"), evidence("ok", Some(NEXT_TOKEN)));
    wrong_schema.schema = "atlas.answerable_request/2".into();
    assert!(assess_answerability(&wrong_schema).expect_err("契约 id 不符必须拒绝").contains("request schema"));
}

