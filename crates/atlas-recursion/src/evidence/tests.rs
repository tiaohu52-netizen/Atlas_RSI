//! 门控证据收集的单元测试。
//!
//! 按被测职责拆成若干子模块：共享夹具在根部，foundry 单轴孪生判据在 axis_twins，
//! equivalence 前向分歧判据在 divergence，envelope 声明级可答性判据在 envelope，
//! 输入违例在 input_refusals，逐需求聚合在 aggregation，
//! 裁定预览与权威在 verdict_and_authority，篡改核在 tamper。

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

mod aggregation;
mod axis_twins;
mod divergence;
mod envelope;
mod input_refusals;
mod tamper;
mod verdict_and_authority;
