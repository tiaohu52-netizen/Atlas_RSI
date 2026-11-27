//! 四项证据能力的单元语义。
//!
//! 覆盖口径来自 `STATUS_EVIDENCE_ENVELOPE_20261030.md` §1/§3：谓词引用未声明统计量、
//! 可选需求、精度 / 截断、重复 id、`any` 带 unknown 分支、一份证据回答两个问题，
//! 加上更新有效性的相交与有界复用、见证求值走 `atlas-formula`、敏感性只看声明标签。
//! 每个测试都同时检查「判定」与「为什么」，不接受只有状态没有原因的结论。

use crate::contract::*;
use crate::schema::{
    self, SCHEMA_ANSWERABLE_REQUEST, SCHEMA_SENSITIVITY_REQUEST, SCHEMA_WITNESS_REQUEST,
};
use crate::{assess_answerability, assess_sensitivity, assess_validity, search_witness};
use serde_json::Value;

/// 当日真跑过的 `envelope.assess` 请求载荷（`work/models_review_20261030/clover_envelope_request.json`
/// 里的 `inputs.request.value.value`）。字段名逐字来自生产载荷，本文件用它锁住契约的 wire 形状。
const CLOVER_PAYLOAD: &str = r#"{
  "schema": "atlas.answerable_request/1", "id": "clover.ppl",
  "envelope": { "schema": "atlas.answerable_envelope/1", "id": "clover.scope",
    "problem_family": "ppl",
    "target_question": { "id": "q", "statement": "is the declared context-window perplexity measured?" },
    "requirements": [{ "id": "ppl", "role": "measurement", "required": true,
      "identity": { "id": "ppl", "quantity": "model.perplexity", "unit": "ratio",
        "estimator": "llama.cpp perplexity", "scope": "context-64-last-half",
        "model": { "kind": "weights_sha256", "value": "4d43" } },
      "accepted_statuses": ["ok"] }],
    "predicate": { "has": { "statistic": "ppl" } } },
  "evidence": { "schema": "atlas.evidence_summary/1", "id": "clover.evidence",
    "model": { "kind": "weights_sha256", "value": "4d43" },
    "statistics": [{
      "identity": { "id": "ppl", "quantity": "model.perplexity", "unit": "ratio",
        "estimator": "llama.cpp perplexity", "scope": "context-64-last-half",
        "model": { "kind": "weights_sha256", "value": "4d43" } },
      "status": "ok", "value": 4.5459,
      "evidence": { "id": "work/models_review_20261030/clover_atlas_ppl_retry.json",
        "schema": "atlas.backend_result/1",
        "digest": "sha256:c459491c234be36a8de59e7eceebf425f0847d0f8a1e5e65f170306771cb5cf5" } }] }}"#;

/// 变更前的模型内容身份；`model_facet()` 与 `model_change()` 共用它。
const FROM: &str = "aaaa";
/// 变更后的模型内容身份。
const TO: &str = "bbbb";
const NEXT_TOKEN: f64 = 4.133_929_252_624_512;
const DOUBLE_SHIFT: f64 = 4.105_050_563_812_256;
const CONTROL: &str = "same_weights_sha256";

fn content(kind: &str, value: &str) -> ContentRef {
    ContentRef { kind: kind.into(), value: value.into() }
}

fn identity(id: &str, quantity: &str, unit: &str) -> StatisticIdentity {
    StatisticIdentity {
        id: id.into(),
        quantity: quantity.into(),
        unit: Some(unit.into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    }
}

fn requirement_with(id: &str, statistic: &str, quantity: &str, unit: &str) -> StatisticRequirement {
    StatisticRequirement {
        id: id.into(),
        role: "measurement".into(),
        required: true,
        identity: identity(statistic, quantity, unit),
        accepted_statuses: vec!["ok".into()],
        min_precision: None,
        truncation: None,
    }
}

fn requirement(id: &str, statistic: &str) -> StatisticRequirement {
    requirement_with(id, statistic, "intervene.nll", "nll")
}

fn statistic_with(id: &str, quantity: &str, unit: &str, status: &str, value: Option<f64>) -> StatisticValue {
    StatisticValue {
        identity: identity(id, quantity, unit),
        status: status.into(),
        value,
        uncertainty: None,
        truncation: None,
        evidence: Some(EvidenceRef {
            id: "work/e2e/backend.json".into(),
            schema: "atlas.backend_result/1".into(),
            digest: Some("sha256:abc".into()),
        }),
    }
}

fn statistic(id: &str, status: &str, value: Option<f64>) -> StatisticValue {
    statistic_with(id, "intervene.nll", "nll", status, value)
}

fn summary(readings: Vec<StatisticValue>) -> EvidenceSummary {
    EvidenceSummary {
        schema: "atlas.evidence_summary/1".into(),
        id: "evidence.nll".into(),
        model: content("weights_sha256", FROM),
        statistics: readings,
    }
}

fn evidence(status: &str, value: Option<f64>) -> EvidenceSummary {
    summary(vec![statistic("nll", status, value)])
}

fn envelope(requirements: Vec<StatisticRequirement>, predicate: Predicate) -> AnswerableEnvelope {
    AnswerableEnvelope {
        schema: "atlas.answerable_envelope/1".into(),
        id: "scope.nll".into(),
        problem_family: "nll".into(),
        target_question: TargetQuestion {
            id: "q".into(),
            statement: "is the declared nll reading measured?".into(),
        },
        requirements,
        assumptions: vec!["same tokenizer caliber".into()],
        predicate,
        invalidation: vec![DependencyFacet { kind: "model".into(), id: "m".into(), content: None }],
    }
}

fn answerable_request(predicate: Predicate, readings: EvidenceSummary) -> AnswerableRequest {
    AnswerableRequest {
        schema: SCHEMA_ANSWERABLE_REQUEST.into(),
        id: "request.nll".into(),
        envelope: envelope(vec![requirement("nll", "nll")], predicate),
        evidence: readings,
    }
}

fn has(statistic: &str) -> Predicate {
    Predicate::Has { statistic: statistic.into() }
}

fn status_is(statistic: &str, status: &str) -> Predicate {
    Predicate::StatusIs { statistic: statistic.into(), status: status.into() }
}

fn compare(statistic: &str, op: CompareOp, bound: NumberRef) -> Predicate {
    Predicate::Compare { statistic: statistic.into(), op, bound }
}

fn any(items: Vec<Predicate>) -> Predicate {
    Predicate::Any { items }
}

fn number(value: f64, unit: Option<&str>) -> NumberRef {
    NumberRef {
        value,
        unit: unit.map(str::to_string),
        reference: Some("work/e2e/margin.json".into()),
        declared_by: Some("fixture".into()),
    }
}

fn model_facet() -> DependencyFacet {
    DependencyFacet { kind: "model".into(), id: "m".into(), content: Some(content("weights_sha256", FROM)) }
}

fn corpus_facet() -> DependencyFacet {
    DependencyFacet { kind: "corpus".into(), id: "d1".into(), content: Some(content("fs_digest", "d1-digest")) }
}

fn conclusion(dependencies: Vec<DependencyFacet>, complete: bool) -> ConclusionRecord {
    ConclusionRecord {
        schema: "atlas.conclusion_record/1".into(),
        id: "conclusion.nll-drop".into(),
        statement: "nll drops after the intervention".into(),
        level: "observation".into(),
        margin: Some(number(0.5, Some("ratio"))),
        dependencies,
        dependencies_complete: complete,
        evidence: vec![EvidenceRef {
            id: "work/e2e/conclusion.json".into(),
            schema: "atlas.backend_result/1".into(),
            digest: None,
        }],
    }
}

fn model_change(bound: Option<f64>, changed: Vec<DependencyFacet>) -> ModelChange {
    ModelChange {
        schema: "atlas.model_change/1".into(),
        id: "change.step-1000".into(),
        change_kind: "parameter_update".into(),
        from: content("weights_sha256", FROM),
        to: content("weights_sha256", TO),
        changed,
        declared_bound: bound.map(|value| number(value, Some("ratio"))),
    }
}

fn revalidation_request(record: ConclusionRecord, bound: Option<f64>, changed: Vec<DependencyFacet>) -> RevalidationRequest {
    RevalidationRequest {
        schema: "atlas.revalidation_request/1".into(),
        id: "request.revalidate".into(),
        conclusion: record,
        change: model_change(bound, changed),
    }
}

fn revalidation(bound: Option<f64>, changed: Vec<DependencyFacet>) -> RevalidationRequest {
    revalidation_request(conclusion(vec![model_facet()], true), bound, changed)
}

fn candidate(id: &str, name: &str, source: &str) -> WitnessCandidate {
    WitnessCandidate { id: id.into(), name: name.into(), formula: source.into() }
}

fn witness_request(candidates: Vec<WitnessCandidate>) -> WitnessRequest {
    WitnessRequest {
        schema: SCHEMA_WITNESS_REQUEST.into(),
        id: "request.witness".into(),
        hypothesis: HypothesisClass {
            id: "h.linear-plus-quadratic".into(),
            candidates,
            assumptions: vec!["候选都是标量函数".into()],
        },
        observations: vec![
            ObservationConstraint { id: "o0".into(), input: 0.0, expected: 0.0, tolerance: 0.0 },
            ObservationConstraint { id: "o1".into(), input: 1.0, expected: 1.0, tolerance: 0.0 },
        ],
        target: WitnessTarget { id: "q2".into(), input: 2.0 },
        mismatch_tolerance: 0.5,
    }
}

fn dimension(name: &str, variants: &[&str]) -> MethodDimension {
    MethodDimension { name: name.into(), variants: variants.iter().map(|value| (*value).to_string()).collect() }
}

fn method_protocol() -> MethodProtocol {
    MethodProtocol {
        schema: "atlas.method_protocol/1".into(),
        id: "protocol.alignment".into(),
        dimensions: vec![
            dimension("alignment", &["next_token", "double_shift"]),
            dimension("window", &["full", "last_half"]),
        ],
        required_controls: vec![CONTROL.into()],
        declared_tolerance: Some(number(0.01, None)),
    }
}

/// 端到端夹具里的两个对齐口径读数（真实 torch 前向的 next-token 与旧双移位）。
/// 阈值 4.12 只存在于夹具自己声明的结论标签里，不属于 Atlas。
fn observation(id: &str, alignment: &str, window: &str, value: f64, conclusion: Option<&str>, controls: &[&str]) -> MethodObservation {
    MethodObservation {
        id: id.into(),
        variant: vec![
            DimensionVariant { dimension: "alignment".into(), value: alignment.into() },
            DimensionVariant { dimension: "window".into(), value: window.into() },
        ],
        statistic: "intervene.nll".into(),
        value: Some(value),
        conclusion: conclusion.map(str::to_string),
        controls: controls.iter().map(|control| (*control).to_string()).collect(),
    }
}

fn sensitivity_request(observations: Vec<MethodObservation>) -> SensitivityRequest {
    SensitivityRequest {
        schema: SCHEMA_SENSITIVITY_REQUEST.into(),
        id: "request.sensitivity".into(),
        protocol: method_protocol(),
        observations,
    }
}

/// 两个对齐口径 × 两个观察窗口的完整网格；对齐维度翻转，窗口维度不翻转。
fn full_grid() -> Vec<MethodObservation> {
    vec![
        observation("o1", "next_token", "full", NEXT_TOKEN, Some("exceeds"), &[CONTROL]),
        observation("o2", "double_shift", "full", DOUBLE_SHIFT, Some("within"), &[CONTROL]),
        observation("o3", "next_token", "last_half", NEXT_TOKEN, Some("exceeds"), &[CONTROL]),
        observation("o4", "double_shift", "last_half", DOUBLE_SHIFT, Some("within"), &[CONTROL]),
    ]
}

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

#[test]
fn validity_distinguishes_unaffected_bounded_and_remeasure() {
    let unaffected = assess_validity(&revalidation_request(conclusion(vec![corpus_facet()], true), None, vec![corpus_facet()]))
        .expect("变更与结论不相关是判定结果");
    assert_eq!(unaffected.status, ValidityStatus::Unaffected);
    assert!(unaffected.overlap.is_empty());
    assert_eq!(unaffected.conclusion, "conclusion.nll-drop");

    let bounded = assess_validity(&revalidation(Some(0.4), vec![model_facet()])).expect("有界复用是判定结果");
    assert_eq!(bounded.status, ValidityStatus::Bounded);
    assert_eq!(bounded.overlap, vec!["model:m".to_string()]);
    assert_eq!((bounded.bound.as_ref().unwrap().value, bounded.margin.as_ref().unwrap().value), (0.4, 0.5));

    let unbounded = assess_validity(&revalidation(None, vec![model_facet()])).expect("缺界必须重测");
    assert_eq!(unbounded.status, ValidityStatus::MustRemeasure);
    assert!(unbounded.bound.is_none());
    assert!(unbounded.reasons[0].contains("没有同时声明 bound 与 margin"));

    let exceeded = assess_validity(&revalidation(Some(0.6), vec![model_facet()])).expect("界超过 margin 必须重测");
    assert_eq!(exceeded.status, ValidityStatus::MustRemeasure);
    assert!(exceeded.reasons[0].contains("旧结论不能沿用"));

    let incomplete = assess_validity(&revalidation_request(conclusion(vec![model_facet()], false), Some(0.1), vec![model_facet()]))
        .expect("依赖不完整必须重测");
    assert_eq!(incomplete.status, ValidityStatus::MustRemeasure);
    assert!(incomplete.reasons[0].contains("dependencies_complete=false"));
    for report in [&unaffected, &bounded, &unbounded, &exceeded, &incomplete] {
        assert!(!report.reasons.is_empty(), "每条判定都要能读出为什么");
        assert_eq!(report.schema, "atlas.update_assessment/1");
    }
}

#[test]
fn negative_change_bound_cannot_prove_validity() {
    let report = assess_validity(&revalidation(Some(-1.0), vec![model_facet()])).expect("负界是判定结果");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("必须非负"));
    assert_eq!(report.overlap, vec!["model:m".to_string()]);
    assert_eq!(report.bound.unwrap().value, -1.0);

    let negative_margin = assess_validity(&revalidation_request(
        ConclusionRecord { margin: Some(number(-0.5, Some("ratio"))), ..conclusion(vec![model_facet()], true) },
        Some(0.1),
        vec![model_facet()],
    ))
    .expect("负 margin 也是判定结果");
    assert_eq!(negative_margin.status, ValidityStatus::Undetermined);
    assert_eq!(negative_margin.margin.unwrap().value, -0.5);
}

#[test]
fn model_content_change_intersects_even_without_facet() {
    let omitted = assess_validity(&revalidation(None, Vec::new())).expect("漏写 facet 也必须给出判定");
    assert_eq!(omitted.status, ValidityStatus::MustRemeasure);
    assert_eq!(omitted.overlap, vec!["model:m".to_string()]);
    assert!(omitted.reasons[0].contains("相交"));

    let unknown_content = revalidation_request(
        conclusion(vec![DependencyFacet { kind: "model".into(), id: "m".into(), content: None }], true),
        None,
        vec![model_facet()],
    );
    let report = assess_validity(&unknown_content).expect("依赖内容未知也要给出判定");
    assert_eq!(report.overlap, vec!["model:m".to_string()]);
    assert_eq!(report.status, ValidityStatus::MustRemeasure);
}

#[test]
fn undetermined_when_change_is_self_contradictory() {
    let incomparable = assess_validity(&revalidation_request(
        ConclusionRecord { margin: Some(number(0.5, Some("count"))), ..conclusion(vec![model_facet()], true) },
        Some(0.4),
        vec![model_facet()],
    ))
    .expect("单位不可比是判定结果");
    assert_eq!(incomparable.status, ValidityStatus::Undetermined);
    assert!(incomparable.reasons[0].contains("单位不可比"));
    assert_eq!(incomparable.overlap, vec!["model:m".to_string()]);

    let non_finite = assess_validity(&revalidation(Some(f64::NAN), vec![model_facet()])).expect("非有限值是判定结果");
    assert_eq!(non_finite.status, ValidityStatus::Undetermined);
    assert!(non_finite.reasons[0].contains("非有限值"));

    let unknown_identity = RevalidationRequest {
        change: ModelChange { from: content("weights_sha256", ContentRef::UNKNOWN), ..model_change(None, vec![model_facet()]) },
        ..revalidation_request(conclusion(vec![model_facet()], true), None, vec![model_facet()])
    };
    let report = assess_validity(&unknown_identity).expect("内容未知是判定结果");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("unknown"));

    let nothing_changed = RevalidationRequest {
        change: ModelChange { to: content("weights_sha256", FROM), ..model_change(None, Vec::new()) },
        ..revalidation_request(conclusion(vec![model_facet()], true), None, Vec::new())
    };
    let report = assess_validity(&nothing_changed).expect("没有变更时也要如实说不能判定");
    assert_eq!(report.status, ValidityStatus::Undetermined);
    assert!(report.reasons[0].contains("没有变更可判定"));
}

#[test]
fn witness_finds_declared_disagreement_by_evaluating_formulas() {
    let request = witness_request(vec![
        candidate("f", "f", "formula f(x: scalar) -> scalar = x"),
        candidate("g", "g", "formula g(x: scalar) -> scalar = x + x * (x - 1)"),
        candidate("shifted", "shifted", "formula shifted(x: scalar) -> scalar = x + 1"),
    ]);
    let witness = search_witness(&request).expect("候选是公式数据，不是 Rust 分支");
    assert_eq!(witness.status, WitnessStatus::Verified);
    assert_eq!(witness.admissible, vec!["f".to_string(), "g".to_string()]);
    assert_eq!(witness.rejected.len(), 1);
    assert_eq!((witness.rejected[0].id.as_str(), witness.constraints_checked.len()), ("shifted", 2));
    assert!(witness.rejected[0].reason.contains("观测 `o0` 不满足"));
    let split = witness.disagreement.expect("两个可采纳候选必须在目标点给出分歧");
    assert_eq!((split.left.as_str(), split.right.as_str(), split.at), ("f", "g", 2.0));
    // 2 与 4 由 atlas-formula 的通用求值器算出，不是这里写死的算术。
    assert_eq!((split.left_value, split.right_value, split.delta), (2.0, 4.0, 2.0));
    assert!(witness.caveat.contains("不证明真实模型属于其中任何一个"));
    assert_eq!(witness.id, "request.witness.witness");
}

#[test]
fn single_candidate_is_no_witness_and_broken_class_is_invalid() {
    let single = search_witness(&witness_request(vec![candidate("f", "f", "formula f(x: scalar) -> scalar = x")]))
        .expect("找不到见证是判定结果");
    assert_eq!(single.status, WitnessStatus::NoWitness);
    assert_eq!(single.admissible, vec!["f".to_string()]);
    assert!(single.disagreement.is_none());
    assert!(single.caveat.contains("不是可识别性证明"));

    let broken = search_witness(&witness_request(vec![candidate("bad", "bad", "formula bad(x: scalar) = x")]))
        .expect("候选类编译失败是判定结果");
    assert_eq!(broken.status, WitnessStatus::Invalid);
    assert!(broken.admissible.is_empty() && broken.disagreement.is_none() && broken.constraints_checked.is_empty());
    assert_eq!(broken.rejected[0].id, "h.linear-plus-quadratic");
    assert!(broken.rejected[0].reason.contains("公式类编译失败"));

    let mut without_observations = witness_request(vec![candidate("f", "f", "formula f(x: scalar) -> scalar = x")]);
    without_observations.observations.clear();
    assert!(search_witness(&without_observations).expect_err("没有观测约束就无从谈相容性").contains("至少一条观测约束"));
}

#[test]
fn sensitivity_reports_flips_from_declared_labels() {
    let report = assess_sensitivity(&sensitivity_request(full_grid())).expect("完整网格应给出判定");
    assert_eq!(report.status, SensitivityStatus::Sensitive);
    assert_eq!(report.flips, vec!["alignment".to_string()]);
    assert!(report.untested_dimensions.is_empty());
    assert!(report.missing_cells.is_empty() && report.control_gaps.is_empty());
    assert_eq!(report.protocol, "protocol.alignment");
    let alignment: Vec<&ComparisonGroup> = report.groups.iter().filter(|group| group.dimension == "alignment").collect();
    assert_eq!(alignment.len(), 2);
    for group in &alignment {
        assert!(group.flipped);
        assert_eq!(group.variants, vec!["double_shift".to_string(), "next_token".to_string()]);
        assert_eq!(group.labels, vec!["exceeds".to_string(), "within".to_string()]);
        assert_eq!(group.held.len(), 1);
    }
    assert!(report.groups.iter().filter(|group| group.dimension == "window").all(|group| !group.flipped));
    // 数值只报告：窗口维度的读数完全一样，跨度为 0。
    assert_eq!(report.spreads.len(), 4);
    for spread in &report.spreads {
        let expected = if spread.dimension == "window" { 0.0 } else { NEXT_TOKEN - DOUBLE_SHIFT };
        assert!((spread.range - expected).abs() < 1e-12, "跨度只报告：{spread:?}");
        assert_eq!(spread.beyond_declared_tolerance, Some(expected > 0.01));
    }
    assert!(report.caveat.contains("不用于下结论"));
    assert!(report.reasons[0].contains("结论翻转"));
}

#[test]
fn sensitivity_status_follows_comparability_and_gaps() {
    let mut untested = sensitivity_request(vec![observation("o1", "next_token", "full", NEXT_TOKEN, Some("exceeds"), &[CONTROL])]);
    untested.protocol.dimensions = vec![dimension("alignment", &["next_token"]), dimension("window", &["full"])];
    let report = assess_sensitivity(&untested).expect("不足两个 variant 也是判定结果");
    assert_eq!(report.status, SensitivityStatus::Untested);
    assert!(report.groups.is_empty() && report.flips.is_empty());
    assert_eq!(report.untested_dimensions, vec!["alignment".to_string(), "window".to_string()]);

    let mut singleton = sensitivity_request(vec![
        observation("o1", "next_token", "full", NEXT_TOKEN, Some("exceeds"), &[CONTROL]),
        observation("o2", "double_shift", "full", DOUBLE_SHIFT, Some("within"), &[CONTROL]),
    ]);
    singleton.protocol.dimensions[1] = dimension("window", &["full"]);
    let report = assess_sensitivity(&singleton).expect("singleton 维度是判定结果");
    assert_eq!(report.status, SensitivityStatus::Undetermined);
    assert_eq!(report.untested_dimensions, vec!["window".to_string()]);
    // 延迟状态保留已经算出来的部分。
    assert_eq!(report.flips, vec!["alignment".to_string()]);
    assert!(report.reasons.iter().any(|reason| reason.contains("singleton")));

    let mut no_label = sensitivity_request(full_grid());
    no_label.observations[3].conclusion = None;
    let report = assess_sensitivity(&no_label).expect("缺结论标签是判定结果");
    assert_eq!(report.status, SensitivityStatus::Undetermined);
    assert!(report.reasons[0].contains("没有声明结论标签"));
    assert!(report.flips.contains(&"alignment".to_string()));

    let mut no_control = sensitivity_request(full_grid());
    no_control.observations[0].controls.clear();
    let report = assess_sensitivity(&no_control).expect("缺必需控制是判定结果");
    assert_eq!(report.status, SensitivityStatus::Undetermined);
    assert_eq!(report.control_gaps, vec![ControlGap { observation: "o1".into(), control: CONTROL.into() }]);

    let mut missing_cell = sensitivity_request(full_grid());
    missing_cell.observations.retain(|item| item.id != "o3");
    let report = assess_sensitivity(&missing_cell).expect("缺 cell 是判定结果");
    assert_eq!(report.missing_cells.len(), 2, "缺 cell 报全部网格位：{:?}", report.missing_cells);
    assert_eq!(report.status, SensitivityStatus::Sensitive, "看到的翻转优先于缺 cell");
    assert!(report.missing_cells.iter().any(|cell| cell.dimension == "alignment" && cell.variant == "next_token"));
    assert!(report.missing_cells.iter().any(|cell| cell.dimension == "window" && cell.variant == "last_half"));

    let mut stable = sensitivity_request(full_grid());
    for item in &mut stable.observations {
        item.conclusion = Some("no-change".into());
    }
    let report = assess_sensitivity(&stable).expect("网格齐全且无翻转才是 stable");
    assert_eq!(report.status, SensitivityStatus::Stable);
    assert!(report.flips.is_empty());
    assert_eq!(report.groups.len(), 4);
    assert!(!report.reasons.is_empty());

    let mut off_grid = sensitivity_request(full_grid());
    off_grid.observations[0].variant.push(DimensionVariant { dimension: "probe".into(), value: "p1".into() });
    assert!(assess_sensitivity(&off_grid).expect_err("协议里没有的维度无法归组").contains("协议里没有的维度"));
}

#[test]
fn every_registered_kind_has_a_schema() {
    assert_eq!(schema::SCHEMA_KINDS.len(), 8);
    assert_eq!(schema::SCHEMA_IDS.len(), 8);
    for (kind, id) in schema::SCHEMA_IDS {
        assert!(schema::SCHEMA_KINDS.contains(&kind), "{kind} 在 SCHEMA_IDS 里但没登记");
        assert_eq!(id, &format!("atlas.{kind}/1"));
        assert_eq!(schema::kind_of_schema(id), Some(kind));
        let value: Value = schema::schema_of(kind).unwrap_or_else(|| panic!("{kind} 缺 schema"));
        assert_eq!(value["type"].as_str(), Some("object"), "{kind} 必须是对象契约");
        assert!(value["properties"].as_object().map(|properties| !properties.is_empty()).unwrap_or(false));
        assert_eq!(schema::file_name(kind), format!("atlas.{kind}.schema.json"));
    }
    assert!(schema::schema_of("answerable_request_v2").is_none());
    assert!(schema::kind_of_schema("atlas.nope/1").is_none());
    assert_eq!(schema::SCHEMA_ANSWERABLE_ENVELOPE, "atlas.answerable_envelope/1");
    assert_eq!(schema::SCHEMA_EVIDENCE_SUMMARY, "atlas.evidence_summary/1");
    assert_eq!(schema::SCHEMA_CONCLUSION_RECORD, "atlas.conclusion_record/1");
    assert_eq!(schema::SCHEMA_MODEL_CHANGE, "atlas.model_change/1");
    assert_eq!(schema::SCHEMA_METHOD_PROTOCOL, "atlas.method_protocol/1");
}
