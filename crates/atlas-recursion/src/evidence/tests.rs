//! 门控证据收集生产者的独立测试：三类上游产物各自的三态、篡改降级、聚合与复算。
//!
//! 夹具一律用**上游真实类型**构造（`AxisTwins` / `evaluate_divergence` /
//! `assess_answerability`），不手拼可能缺字段的 JSON；负例只坏一处，
//! 断言判定降级到 missing/refuted 且原因具名。

use super::*;
use crate::{
    GateProposalRequest, SCHEMA_IMPROVEMENT_PROPOSAL, TARGET_KERNEL, VERDICT_ACCEPTED_FOR_REVIEW,
    VERDICT_REJECTED, VERDICT_UNDETERMINED,
};
use atlas_envelope::{
    AnswerableEnvelope, AnswerableRequest, CompareOp, ContentRef, EvidenceSummary, NumberRef,
    Predicate, StatisticIdentity, StatisticRequirement, StatisticValue, TargetQuestion,
};
use atlas_equivalence::{
    evaluate_divergence, ImplementationEquivalence, LinearSystem, PathDeclaration,
    SCHEMA_IMPLEMENTATION_EQUIVALENCE,
};
use atlas_foundry::SCHEMA_FOUNDRY_AXIS_TWINS;
use serde_json::json;

// ---- 夹具：提案 ----

fn proposal(requirements: &[&str]) -> ImprovementProposal {
    ImprovementProposal {
        schema: SCHEMA_IMPROVEMENT_PROPOSAL.into(),
        id: "imp.gate.1".into(),
        target: "kernel:recursion".into(),
        target_kind: TARGET_KERNEL.into(),
        claimed_effect: "声明轴真的进入计算图且两条实现路径等价".into(),
        equivalence_risk: "可能改变既有读数".into(),
        evidence_requirements: requirements.iter().map(|item| item.to_string()).collect(),
        authority: IMPROVEMENT_AUTHORITY.into(),
        provenance: "test:evidence".into(),
    }
}

fn request(requirements: &[&str], sources: Vec<EvidenceSource>) -> GateEvidenceRequest {
    GateEvidenceRequest {
        schema: SCHEMA_GATE_EVIDENCE_REQUEST.into(),
        proposal: proposal(requirements),
        sources,
        provenance: "test:evidence".into(),
    }
}

fn collect(requirements: &[&str], sources: Vec<EvidenceSource>) -> GateEvidenceCollection {
    collect_gate_evidence(request(requirements, sources)).expect("收集应当成功")
}

fn line<'a>(collection: &'a GateEvidenceCollection, requirement: &str) -> &'a GateEvidence {
    collection
        .evidence
        .iter()
        .find(|item| item.requirement == requirement)
        .expect("每条需求都应当有判定")
}

fn reason_of(collection: &GateEvidenceCollection, requirement: &str) -> String {
    collection
        .uncollected
        .iter()
        .find(|item| item.requirement == requirement)
        .map(|item| item.reason.clone())
        .unwrap_or_default()
}

// ---- 夹具：foundry 单轴孪生 ----

fn twin(axis: &str, realized: bool) -> AxisTwin {
    AxisTwin {
        axis: axis.into(),
        left_spec: format!("fictional_left_{axis}"),
        right_spec: format!("fictional_right_{axis}"),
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

fn twins(axes: &[&str], pairs: Vec<AxisTwin>) -> AxisTwins {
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

fn twins_source(requirement: &str, axis: &str, reference: &str, doc: &AxisTwins) -> EvidenceSource {
    EvidenceSource {
        requirement: requirement.into(),
        kind: SOURCE_FOUNDRY_AXIS_TWINS.into(),
        reference: reference.into(),
        axis: Some(axis.into()),
        artifact: serde_json::to_value(doc).expect("孪生报告应能序列化"),
    }
}

fn realized_report() -> AxisTwins {
    twins(&["norm_kind"], vec![twin("norm_kind", true)])
}

fn unrealized_report() -> AxisTwins {
    twins(&["norm_kind"], vec![twin("norm_kind", false)])
}

// ---- 夹具：equivalence 前向分歧 ----

fn system(xp: Vec<f64>, xq: Vec<f64>) -> LinearSystem {
    LinearSystem {
        a: vec![vec![2.0, 0.0], vec![0.0, 2.0]],
        b: vec![2.0, 4.0],
        xp,
        xq,
        xstar: None,
    }
}

fn declaration(xp: Vec<f64>, xq: Vec<f64>, eps_eq: Option<f64>) -> ImplementationEquivalence {
    ImplementationEquivalence {
        schema: SCHEMA_IMPLEMENTATION_EQUIVALENCE.into(),
        definition: "argmin ||Ax-b||_2".into(),
        path_a: PathDeclaration {
            algorithm: "householder".into(),
            forms_gram: false,
            orthogonalization: "householder".into(),
        },
        path_b: PathDeclaration {
            algorithm: "normal_equations".into(),
            forms_gram: true,
            orthogonalization: "cholesky".into(),
        },
        input_set: vec![system(xp, xq); 20],
        reference_kind: "second_implementation".into(),
        reference_locator: None,
        tau_eta: Some(1e-6),
        tau_fd: Some(1e-6),
        eps_eq,
        alpha: Some(0.05),
        tol_relations: Some(1e-8),
        condition_manifest: None,
        vary_context: vec![],
        bootstrap: None,
    }
}

/// 两条路径输出逐位相同 ⇒ fd=0 ≤ eps_eq ⇒ 经验等价被支持（ready）。
fn equivalent_measurement() -> DivergenceMeasurement {
    evaluate_divergence(&declaration(vec![1.0, 2.0], vec![1.0, 2.0], Some(1e-3)))
        .expect("等价夹具应能求值")
}

/// 两条路径输出不同 ⇒ fd > eps_eq ⇒ non_equivalent（ready）。
fn divergent_measurement() -> DivergenceMeasurement {
    evaluate_divergence(&declaration(vec![1.0, 0.0], vec![1.0, 1.0], Some(1e-3)))
        .expect("分歧夹具应能求值")
}

/// 缺等价界 ⇒ undetermined，status 同步降级并带 reasons。
fn undetermined_measurement() -> DivergenceMeasurement {
    evaluate_divergence(&declaration(vec![1.0, 0.0], vec![1.0, 1.0], None))
        .expect("未判定夹具应能求值")
}

fn divergence_source(
    requirement: &str,
    reference: &str,
    m: &DivergenceMeasurement,
) -> EvidenceSource {
    EvidenceSource {
        requirement: requirement.into(),
        kind: SOURCE_EQUIVALENCE_DIVERGENCE.into(),
        reference: reference.into(),
        axis: None,
        artifact: serde_json::to_value(m).expect("分歧测量应能序列化"),
    }
}

// ---- 夹具：envelope.assess ----

fn identity(id: &str) -> StatisticIdentity {
    StatisticIdentity {
        id: id.into(),
        quantity: "intervene.nll".into(),
        unit: Some("nll".into()),
        estimator: Some("readout".into()),
        scope: None,
        pathway: None,
        condition: None,
        model: None,
    }
}

fn reading(value: Option<f64>) -> StatisticValue {
    StatisticValue {
        identity: identity("nll"),
        status: "ok".into(),
        value,
        uncertainty: None,
        truncation: None,
        evidence: None,
    }
}

fn envelope_request(statistics: Vec<StatisticValue>, predicate: Predicate) -> AnswerableRequest {
    AnswerableRequest {
        schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_REQUEST.into(),
        id: "request.nll".into(),
        envelope: AnswerableEnvelope {
            schema: atlas_envelope::schema::SCHEMA_ANSWERABLE_ENVELOPE.into(),
            id: "scope.nll".into(),
            problem_family: "nll".into(),
            target_question: TargetQuestion {
                id: "q".into(),
                statement: "is the declared nll reading measured?".into(),
            },
            requirements: vec![StatisticRequirement {
                id: "req_nll".into(),
                role: "measurement".into(),
                required: true,
                identity: identity("nll"),
                accepted_statuses: vec!["ok".into()],
                min_precision: None,
                truncation: None,
            }],
            assumptions: vec![],
            predicate,
            invalidation: vec![],
        },
        evidence: EvidenceSummary {
            schema: atlas_envelope::schema::SCHEMA_EVIDENCE_SUMMARY.into(),
            id: "evidence.nll".into(),
            model: ContentRef {
                kind: "weights_sha256".into(),
                value: "aaaa".into(),
            },
            statistics,
        },
    }
}

fn has_predicate() -> Predicate {
    Predicate::Has {
        statistic: "nll".into(),
    }
}

fn answerable_assessment() -> EvidenceAssessment {
    assess_answerability(&envelope_request(vec![reading(Some(4.5))], has_predicate()))
        .expect("可答夹具应能判定")
}

fn insufficient_assessment() -> EvidenceAssessment {
    assess_answerability(&envelope_request(vec![], has_predicate())).expect("缺证据夹具应能判定")
}

fn undetermined_assessment() -> EvidenceAssessment {
    let predicate = Predicate::Compare {
        statistic: "nll".into(),
        op: CompareOp::Ge,
        bound: NumberRef {
            value: 0.0,
            unit: Some("nll".into()),
            reference: None,
            declared_by: Some("fixture".into()),
        },
    };
    assess_answerability(&envelope_request(vec![reading(None)], predicate))
        .expect("未判定夹具应能判定")
}

fn invalid_assessment() -> EvidenceAssessment {
    let predicate = Predicate::Has {
        statistic: "not_declared".into(),
    };
    assess_answerability(&envelope_request(vec![reading(Some(4.5))], predicate))
        .expect("声明错误夹具应能判定")
}

fn assess_source(requirement: &str, reference: &str, a: &EvidenceAssessment) -> EvidenceSource {
    EvidenceSource {
        requirement: requirement.into(),
        kind: SOURCE_ENVELOPE_ASSESS.into(),
        reference: reference.into(),
        axis: None,
        artifact: serde_json::to_value(a).expect("信封判定应能序列化"),
    }
}

// ---- foundry.axis_twins 三态 ----

#[test]
fn realized_axis_is_satisfied() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let evidence = line(&collection, "axis.norm_kind");
    assert_eq!(evidence.status, EVIDENCE_SATISFIED);
    assert_eq!(evidence.reference, "artifact:twins.1");
    assert!(collection.uncollected.is_empty());
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn unrealized_axis_is_refuted_not_missing() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.2",
            &unrealized_report(),
        )],
    );
    let evidence = line(&collection, "axis.norm_kind");
    assert_eq!(evidence.status, EVIDENCE_REFUTED);
    assert!(reason_of(&collection, "axis.norm_kind").contains("未进入计算图"));
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn report_without_the_declared_axis_is_missing() {
    let collection = collect(
        &["axis.moe"],
        vec![twins_source(
            "axis.moe",
            "moe",
            "artifact:twins.3",
            &realized_report(),
        )],
    );
    assert_eq!(line(&collection, "axis.moe").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.moe").contains("孪生报告没有轴 moe 的对"));
}

#[test]
fn tampered_realized_flag_is_downgraded_to_missing() {
    let mut row = twin("norm_kind", false);
    row.realized = true; // 指纹相同却声称已实现
    let doc = twins(&["norm_kind"], vec![row]);
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.bad",
            &doc,
        )],
    );
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "axis.norm_kind");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("重算"), "{reason}");
}

#[test]
fn unrealized_report_with_broken_metadata_is_missing_not_refuted() {
    let mut doc = unrealized_report();
    doc.spec_digest = "  ".into();
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.bad",
            &doc,
        )],
    );
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.norm_kind").contains("spec_digest"));
}

#[test]
fn mixed_report_judges_each_declared_axis_on_its_own_pairs() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
        ],
    );
    assert_eq!(
        line(&collection, "axis.norm_kind").status,
        EVIDENCE_SATISFIED
    );
    assert_eq!(line(&collection, "axis.moe").status, EVIDENCE_REFUTED);
    assert_eq!(collection.counts.satisfied, 1);
    assert_eq!(collection.counts.refuted, 1);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn any_realized_pair_on_the_axis_satisfies_it() {
    let doc = twins(
        &["norm_kind"],
        vec![twin("norm_kind", true), {
            let mut second = twin("norm_kind", false);
            second.left_spec = "fictional_left_other".into();
            second.right_spec = "fictional_right_other".into();
            second
        }],
    );
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.5",
            &doc,
        )],
    );
    assert_eq!(
        line(&collection, "axis.norm_kind").status,
        EVIDENCE_SATISFIED
    );
}

#[test]
fn unparseable_twins_artifact_is_missing() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.bad",
        &realized_report(),
    );
    source.artifact = json!({"schema": SCHEMA_FOUNDRY_AXIS_TWINS});
    let collection = collect(&["axis.norm_kind"], vec![source]);
    assert_eq!(line(&collection, "axis.norm_kind").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "axis.norm_kind").contains("上游产物不自证"));
}

// ---- equivalence.divergence 三态 ----

#[test]
fn equivalent_divergence_is_satisfied() {
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.1",
            &equivalent_measurement(),
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_SATISFIED);
    assert_eq!(collection.verdict_preview, VERDICT_ACCEPTED_FOR_REVIEW);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn non_equivalent_divergence_is_refuted() {
    let measurement = divergent_measurement();
    assert_eq!(measurement.equivalence_verdict, DIVERGENCE_NON_EQUIVALENT);
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.2",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_REFUTED);
    assert!(reason_of(&collection, "equivalence").contains(DIVERGENCE_NON_EQUIVALENT));
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
}

#[test]
fn undetermined_divergence_is_missing() {
    let measurement = undetermined_measurement();
    assert_eq!(measurement.status, "undetermined");
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.3",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "equivalence");
    assert!(reason.contains("缺 eps_eq"), "{reason}");
}

#[test]
fn unknown_verdict_never_passes_as_equivalence() {
    let mut measurement = equivalent_measurement();
    measurement.equivalence_verdict = "equivalent".into(); // 上游词表里没有这个词
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("verdict 复算不一致"));
}

#[test]
fn ready_status_with_undetermined_verdict_is_not_self_attesting() {
    let mut measurement = undetermined_measurement();
    measurement.status = DIVERGENCE_READY.into(); // 只改状态，不改结论
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "equivalence");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("status 不得为 ready"), "{reason}");
}

#[test]
fn tampered_fd_mean_outside_the_sequence_range_is_missing() {
    let mut measurement = equivalent_measurement();
    measurement.fd_mean = 0.5; // 逐条 fd 全为 0
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("fd_mean"));
}

#[test]
fn unknown_divergence_status_is_missing() {
    let mut measurement = equivalent_measurement();
    measurement.status = "ok".into();
    measurement.reasons = vec!["自报状态".into()];
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.bad",
            &measurement,
        )],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "equivalence").contains("未知 status"));
}

// ---- envelope.assess 三态（永不 refuted）----

#[test]
fn answerable_envelope_is_satisfied() {
    let assessment = answerable_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Answerable);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.1", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_SATISFIED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn insufficient_envelope_is_missing_and_never_refuted() {
    let assessment = insufficient_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Insufficient);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.2", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("insufficient"));
    assert_eq!(collection.counts.refuted, 0);
}

#[test]
fn undetermined_envelope_is_missing() {
    let assessment = undetermined_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Undetermined);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.3", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("undetermined"));
}

#[test]
fn invalid_envelope_is_missing_not_refuted() {
    let assessment = invalid_assessment();
    assert_eq!(assessment.status, EvidenceStatus::Invalid);
    let collection = collect(
        &["envelope"],
        vec![assess_source("envelope", "artifact:assess.4", &assessment)],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("invalid"));
    assert_eq!(collection.counts.refuted, 0);
}

#[test]
fn envelope_status_tampering_is_downgraded_to_missing() {
    let mut assessment = answerable_assessment();
    assessment.satisfied.clear(); // 记录与内嵌声明脱节
    let collection = collect(
        &["envelope"],
        vec![assess_source(
            "envelope",
            "artifact:assess.bad",
            &assessment,
        )],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    let reason = reason_of(&collection, "envelope");
    assert!(reason.contains("上游产物不自证"), "{reason}");
    assert!(reason.contains("satisfied"), "{reason}");
}

#[test]
fn envelope_claiming_answerable_against_emptied_evidence_is_missing() {
    let mut assessment = answerable_assessment();
    assessment.request.evidence.statistics.clear();
    let collection = collect(
        &["envelope"],
        vec![assess_source(
            "envelope",
            "artifact:assess.bad",
            &assessment,
        )],
    );
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("复算为 `insufficient`"));
}

#[test]
fn envelope_artifact_without_embedded_request_is_missing() {
    let mut source = assess_source("envelope", "artifact:assess.bad", &answerable_assessment());
    source.artifact = json!({
        "schema": atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT,
        "id": "x.assessment",
        "envelope": "scope.nll",
        "status": "answerable",
        "caveat": "自述",
        "provenance": {}
    });
    let collection = collect(&["envelope"], vec![source]);
    assert_eq!(line(&collection, "envelope").status, EVIDENCE_MISSING);
    assert!(reason_of(&collection, "envelope").contains("上游产物不自证"));
}

// ---- 输入违例（具名拒绝，不是静默 missing）----

#[test]
fn unknown_kind_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.kind = "foundry.guess".into();
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("未知 kind 必须被拒");
    assert!(error.reason().contains("未知 kind"), "{}", error.reason());
}

#[test]
fn unknown_requirement_is_refused() {
    let source = twins_source(
        "axis.not_declared",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("未声明的需求必须被拒");
    assert!(
        error.reason().contains("evidence_requirements"),
        "{}",
        error.reason()
    );
}

#[test]
fn empty_reference_is_refused() {
    let source = twins_source("axis.norm_kind", "norm_kind", "  ", &realized_report());
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("空证据指针必须被拒");
    assert!(error.reason().contains("reference"), "{}", error.reason());
}

#[test]
fn twins_source_without_axis_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.axis = None;
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("孪生报告必须声明为哪个轴作证");
    assert!(error.reason().contains("axis"), "{}", error.reason());
}

#[test]
fn null_artifact_is_refused() {
    let mut source = twins_source(
        "axis.norm_kind",
        "norm_kind",
        "artifact:twins.1",
        &realized_report(),
    );
    source.artifact = Value::Null;
    let error = collect_gate_evidence(request(&["axis.norm_kind"], vec![source]))
        .expect_err("产物本体不能缺席");
    assert!(error.reason().contains("artifact"), "{}", error.reason());
}

#[test]
fn wrong_request_schema_is_refused() {
    let mut req = request(&["axis.norm_kind"], vec![]);
    req.schema = "atlas.gate_evidence_request/9".into();
    let error = collect_gate_evidence(req).expect_err("schema 必须即种类");
    assert!(error.reason().contains("schema"), "{}", error.reason());
}

// ---- 聚合与计数 ----

#[test]
fn requirement_without_sources_is_missing_with_empty_reference() {
    let collection = collect(&["axis.norm_kind", "equivalence"], vec![]);
    for requirement in ["axis.norm_kind", "equivalence"] {
        let evidence = line(&collection, requirement);
        assert_eq!(evidence.status, EVIDENCE_MISSING);
        assert_eq!(evidence.reference, "");
        assert_eq!(reason_of(&collection, requirement), "缺上游证据");
    }
    assert_eq!(collection.counts.missing, 2);
    assert_eq!(collection.verdict_preview, VERDICT_UNDETERMINED);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn any_refuted_source_wins_over_satisfied_ones() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.ok",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.bad",
                &divergent_measurement(),
            ),
        ],
    );
    let evidence = line(&collection, "equivalence");
    assert_eq!(evidence.status, EVIDENCE_REFUTED);
    assert_eq!(collection.counts.refuted, 1);
    assert_eq!(collection.counts.satisfied, 0);
    assert_eq!(collection.verdict_preview, VERDICT_REJECTED);
    assert!(reason_of(&collection, "equivalence").contains(DIVERGENCE_NON_EQUIVALENT));
}

#[test]
fn all_satisfied_sources_aggregate_to_satisfied() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_SATISFIED);
    assert!(collection.uncollected.is_empty());
}

#[test]
fn satisfied_plus_missing_aggregates_to_missing() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &undetermined_measurement(),
            ),
        ],
    );
    assert_eq!(line(&collection, "equivalence").status, EVIDENCE_MISSING);
    assert_eq!(collection.counts.missing, 1);
    assert_eq!(collection.verdict_preview, VERDICT_UNDETERMINED);
}

#[test]
fn references_are_sorted_deduped_and_joined() {
    let collection = collect(
        &["equivalence"],
        vec![
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.a",
                &equivalent_measurement(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.b",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(
        line(&collection, "equivalence").reference,
        "artifact:divergence.a;artifact:divergence.b"
    );
}

#[test]
fn missing_with_sources_keeps_their_references() {
    let collection = collect(
        &["equivalence"],
        vec![divergence_source(
            "equivalence",
            "artifact:divergence.3",
            &undetermined_measurement(),
        )],
    );
    assert_eq!(
        line(&collection, "equivalence").reference,
        "artifact:divergence.3"
    );
}

#[test]
fn counts_are_conserved_and_match_the_partition() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe", "equivalence", "envelope"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    );
    assert_eq!(collection.counts.requirements, 4);
    assert_eq!(collection.counts.satisfied, 2);
    assert_eq!(collection.counts.refuted, 1);
    assert_eq!(collection.counts.missing, 1);
    assert_eq!(
        collection.counts.satisfied + collection.counts.refuted + collection.counts.missing,
        collection.counts.requirements
    );
    assert_eq!(collection.evidence.len(), collection.counts.requirements);
    assert!(gate_evidence_collection_violations(&collection).is_empty());
}

#[test]
fn evidence_follows_the_proposal_requirement_order() {
    let collection = collect(
        &["envelope", "equivalence", "axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let order: Vec<&str> = collection
        .evidence
        .iter()
        .map(|item| item.requirement.as_str())
        .collect();
    assert_eq!(order, vec!["envelope", "equivalence", "axis.norm_kind"]);
}

#[test]
fn uncollected_lists_every_non_satisfied_requirement_in_order() {
    let doc = twins(
        &["norm_kind", "moe"],
        vec![twin("norm_kind", true), twin("moe", false)],
    );
    let collection = collect(
        &["axis.norm_kind", "axis.moe", "equivalence"],
        vec![
            twins_source("axis.norm_kind", "norm_kind", "artifact:twins.4", &doc),
            twins_source("axis.moe", "moe", "artifact:twins.4", &doc),
        ],
    );
    let uncollected: Vec<&str> = collection
        .uncollected
        .iter()
        .map(|item| item.requirement.as_str())
        .collect();
    assert_eq!(uncollected, vec!["axis.moe", "equivalence"]);
    assert!(collection
        .uncollected
        .iter()
        .all(|item| !item.reason.is_empty()));
}

#[test]
fn verdict_preview_matches_recompute_verdict_value() {
    for (sources, expected) in [
        (
            vec![twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.1",
                &realized_report(),
            )],
            VERDICT_ACCEPTED_FOR_REVIEW,
        ),
        (
            vec![twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.2",
                &unrealized_report(),
            )],
            VERDICT_REJECTED,
        ),
        (vec![], VERDICT_UNDETERMINED),
    ] {
        let collection = collect(&["axis.norm_kind"], sources);
        let satisfied: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_SATISFIED)
            .map(|item| item.requirement.clone())
            .collect();
        let refuted: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_REFUTED)
            .map(|item| item.requirement.clone())
            .collect();
        let missing: Vec<String> = collection
            .evidence
            .iter()
            .filter(|item| item.status == EVIDENCE_MISSING)
            .map(|item| item.requirement.clone())
            .collect();
        assert_eq!(
            collection.verdict_preview,
            recompute_verdict_value(&satisfied, &refuted, &missing)
        );
        assert_eq!(collection.verdict_preview, expected);
    }
}

#[test]
fn authority_is_always_proposal() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    assert_eq!(collection.authority, IMPROVEMENT_AUTHORITY);
    assert_eq!(collection.provenance, collection.request.provenance);
}

#[test]
fn collected_evidence_feeds_the_existing_gate() {
    let collection = collect(
        &["axis.norm_kind", "equivalence"],
        vec![
            twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.1",
                &realized_report(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    );
    let verdict = crate::gate_proposal(GateProposalRequest {
        proposal: collection.request.proposal.clone(),
        evidence: collection.evidence.clone(),
        judge_false_accept: None,
        provenance: "test:gate".into(),
    })
    .expect("收集到的证据应当能直接喂门控");
    assert_eq!(verdict.value, collection.verdict_preview);
    assert_eq!(verdict.authority, IMPROVEMENT_AUTHORITY);
}

#[test]
fn collection_round_trips_through_json() {
    let collection = collect(
        &["axis.norm_kind"],
        vec![twins_source(
            "axis.norm_kind",
            "norm_kind",
            "artifact:twins.1",
            &realized_report(),
        )],
    );
    let value = serde_json::to_value(&collection).expect("产物应能序列化");
    let back: GateEvidenceCollection = serde_json::from_value(value).expect("产物应能读回");
    assert_eq!(back, collection);
    assert!(gate_evidence_collection_violations(&back).is_empty());
}

// ---- 违例核：篡改产物任一字段必违例 ----

fn tamper_fixture() -> GateEvidenceCollection {
    collect(
        &["axis.norm_kind", "equivalence"],
        vec![
            twins_source(
                "axis.norm_kind",
                "norm_kind",
                "artifact:twins.2",
                &unrealized_report(),
            ),
            divergence_source(
                "equivalence",
                "artifact:divergence.1",
                &equivalent_measurement(),
            ),
        ],
    )
}

#[test]
fn tampered_evidence_status_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[0].status = EVIDENCE_SATISFIED.into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[0].status")));
}

#[test]
fn tampered_evidence_reference_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[1].reference = "artifact:forged".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[1].reference")));
}

#[test]
fn tampered_evidence_requirement_order_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence.swap(0, 1);
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("evidence[0].requirement")));
}

#[test]
fn dropped_evidence_line_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence.pop();
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("evidence 条数")));
}

#[test]
fn tampered_uncollected_reason_is_violation() {
    let mut collection = tamper_fixture();
    collection.uncollected[0].reason = "证据充分".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("uncollected[0].reason")));
}

#[test]
fn hidden_uncollected_requirement_is_violation() {
    let mut collection = tamper_fixture();
    collection.uncollected.clear();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("uncollected 条数")));
}

#[test]
fn tampered_counts_are_violations() {
    let mut collection = tamper_fixture();
    collection.counts.satisfied = 2;
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations
        .iter()
        .any(|item| item.contains("counts.satisfied")));
    assert!(violations.iter().any(|item| item.contains("不守恒")));
}

#[test]
fn tampered_verdict_preview_is_violation() {
    let mut collection = tamper_fixture();
    collection.verdict_preview = VERDICT_ACCEPTED_FOR_REVIEW.into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("verdict_preview")));
}

#[test]
fn escalated_authority_is_violation() {
    let mut collection = tamper_fixture();
    collection.authority = "user_ratified".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("authority")));
}

#[test]
fn provenance_detached_from_the_request_is_violation() {
    let mut collection = tamper_fixture();
    collection.provenance = "test:other".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("provenance")));
}

#[test]
fn tampered_embedded_artifact_is_violation() {
    let mut collection = tamper_fixture();
    // 只改内嵌请求里的孪生指纹：判定必须随之复算，记录的 refuted 立刻对不上。
    collection.request.sources[0].artifact["pairs"][0]["right_fingerprint"] = json!("sha256:right");
    let violations = gate_evidence_collection_violations(&collection);
    assert!(
        violations
            .iter()
            .any(|item| item.contains("evidence[0].status")),
        "{violations:?}"
    );
}

#[test]
fn tampered_collection_schema_is_violation() {
    let mut collection = tamper_fixture();
    collection.schema = "atlas.gate_evidence_collection/9".into();
    assert!(gate_evidence_collection_violations(&collection)
        .iter()
        .any(|item| item.contains("schema")));
}

#[test]
fn unknown_evidence_status_is_violation() {
    let mut collection = tamper_fixture();
    collection.evidence[1].status = "probably".into();
    let violations = gate_evidence_collection_violations(&collection);
    assert!(violations.iter().any(|item| item.contains("未知")));
}
