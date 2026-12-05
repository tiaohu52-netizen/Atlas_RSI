//! 逐 source 判定与逐需求聚合（`evidence.rs` 的判定内核）。
//!
//! 只读声明证据：缺输入记 missing、自相矛盾记 refuted，不发明读数。

use super::*;


/// 一条 source 的三态判定与具名原因（satisfied 时原因为空）。
struct Judgement {
    status: &'static str,
    reason: String,
}

fn satisfied() -> Judgement {
    Judgement {
        status: EVIDENCE_SATISFIED,
        reason: String::new(),
    }
}

fn missing(reason: impl Into<String>) -> Judgement {
    Judgement {
        status: EVIDENCE_MISSING,
        reason: reason.into(),
    }
}

fn refuted(reason: impl Into<String>) -> Judgement {
    Judgement {
        status: EVIDENCE_REFUTED,
        reason: reason.into(),
    }
}

/// 上游违例的首条（自证失败时具名引用 owning crate 自己的话）。
fn first_violation(violations: &[String]) -> String {
    match violations.first() {
        Some(message) => message.clone(),
        None => "上游核判定不自证但未给出明细".into(),
    }
}

/// 输入违例（生产者与规则共用，单一实现）。
pub(super) fn evidence_input_violations(request: &GateEvidenceRequest) -> Vec<String> {
    let mut out = Vec::new();
    if request.schema != SCHEMA_GATE_EVIDENCE_REQUEST {
        out.push(format!(
            "schema 必须是 `{SCHEMA_GATE_EVIDENCE_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    out.extend(improvement_proposal_violations(&request.proposal));
    if request.provenance.trim().is_empty() {
        out.push("provenance 不能为空".into());
    }
    for (index, source) in request.sources.iter().enumerate() {
        let path = format!("sources[{index}]");
        if !request
            .proposal
            .evidence_requirements
            .contains(&source.requirement)
        {
            out.push(format!(
                "{path}: requirement `{}` 不在提案的 evidence_requirements 里（不许为没声明的需求造证据）",
                source.requirement
            ));
        }
        if !EVIDENCE_SOURCE_KINDS.contains(&source.kind.as_str()) {
            out.push(format!(
                "{path}: 未知 kind `{}`（只允许 {}）",
                source.kind,
                EVIDENCE_SOURCE_KINDS.join(" / ")
            ));
        }
        if source.reference.trim().is_empty() {
            out.push(format!("{path}: reference 不能为空（证据指针）"));
        }
        if source.kind == SOURCE_FOUNDRY_AXIS_TWINS
            && source
                .axis
                .as_deref()
                .map(str::trim)
                .filter(|axis| !axis.is_empty())
                .is_none()
        {
            out.push(format!(
                "{path}: kind=`{SOURCE_FOUNDRY_AXIS_TWINS}` 必须声明 axis（这份孪生报告为哪个轴作证）"
            ));
        }
        if source.artifact.is_null() {
            out.push(format!(
                "{path}: artifact 不能为空（必须内嵌上游产物本体，规则才能独立复算）"
            ));
        }
    }
    out
}

/// 把「未实现对」剔除后的投影：只保留指纹重算已实现的对，轴声明随之收窄（保留原顺序与重数）。
///
/// 投影只删「未实现」这一事实及其后果，不改任何指纹、规格或元数据；
/// 因此原报告违例 ∩ 投影违例 = 与「未实现」无关的口径/结构违例。
fn realized_projection(twins: &AxisTwins) -> AxisTwins {
    let mut projection = twins.clone();
    projection.pairs.retain(|pair| pair.recomputed_realized());
    let witnessed: Vec<&str> = projection
        .pairs
        .iter()
        .map(|pair| pair.axis.as_str())
        .collect();
    projection
        .axes
        .retain(|axis| witnessed.contains(&axis.as_str()));
    projection
}

/// `foundry.axis_twins`：声明轴是否真的进入计算图（复用上游判定核）。
fn judge_axis_twins(source: &EvidenceSource) -> Judgement {
    let twins: AxisTwins = match serde_json::from_value(source.artifact.clone()) {
        Ok(twins) => twins,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {} 解析：{error}",
                atlas_foundry::SCHEMA_FOUNDRY_AXIS_TWINS
            ))
        }
    };
    let Some(axis) = source
        .axis
        .as_deref()
        .map(str::trim)
        .filter(|axis| !axis.is_empty())
    else {
        return missing(format!(
            "kind=`{SOURCE_FOUNDRY_AXIS_TWINS}` 缺 axis 声明，不知道这份报告为哪个轴作证"
        ));
    };
    let upstream = axis_twin_violations(&twins);
    // 篡改检测：声明的 realized 必须等于上游指纹重算（不等即产物不自证）。
    if twins
        .pairs
        .iter()
        .any(|pair| pair.realized != pair.recomputed_realized())
    {
        return missing(format!("上游产物不自证：{}", first_violation(&upstream)));
    }
    // 口径/结构自证：与「未实现」无关的违例（见模块文档的交集口径）。
    let projected = axis_twin_violations(&realized_projection(&twins));
    if let Some(message) = upstream.iter().find(|item| projected.contains(*item)) {
        return missing(format!("上游产物不自证：{message}"));
    }
    let pairs: Vec<&AxisTwin> = twins
        .pairs
        .iter()
        .filter(|pair| pair.axis == axis)
        .collect();
    if pairs.is_empty() {
        return missing(format!("孪生报告没有轴 {axis} 的对"));
    }
    if pairs.iter().any(|pair| pair.realized) {
        return satisfied();
    }
    refuted(format!(
        "轴 {axis} 的孪生指纹相同 ⇒ 该轴未进入计算图（声明的机制被反驳）"
    ))
}

/// 分歧测量的公开不变量（atlas-equivalence 未暴露 violations 核，见模块文档）。
fn divergence_self_violations(measurement: &DivergenceMeasurement) -> Vec<String> {
    let mut out = Vec::new();
    if measurement.schema != SCHEMA_DIVERGENCE_MEASUREMENT {
        out.push(format!(
            "schema 必须是 `{SCHEMA_DIVERGENCE_MEASUREMENT}`，得到 `{}`",
            measurement.schema
        ));
    }
    if !DIVERGENCE_STATUSES.contains(&measurement.status.as_str()) {
        out.push(format!(
            "未知 status `{}`（只允许 {}）",
            measurement.status,
            DIVERGENCE_STATUSES.join(" / ")
        ));
    }
    if measurement.equivalence_verdict == DIVERGENCE_UNDETERMINED
        && measurement.status == DIVERGENCE_READY
    {
        out.push(
            "equivalence_verdict=undetermined 时 status 不得为 ready（上游核把结论不成立同步降级）"
                .into(),
        );
    }
    if measurement.status != DIVERGENCE_READY && measurement.reasons.is_empty() {
        out.push("非 ready 的分歧测量必须带 reasons（降级原因不能缺席）".into());
    }
    if !measurement.fd_mean.is_finite() {
        out.push("fd_mean 必须是有限读数".into());
    }
    if measurement.fd_sequence.is_empty() {
        out.push("fd_sequence 为空：没有逐条分歧就没有 fd_mean".into());
    } else {
        let mut lower = f64::INFINITY;
        let mut upper = f64::NEG_INFINITY;
        for fd in &measurement.fd_sequence {
            if !fd.is_finite() {
                out.push("fd_sequence 含非有限读数".into());
            }
            lower = lower.min(*fd);
            upper = upper.max(*fd);
        }
        // The producer sums non-negative f64 distances in order, then divides.
        // gamma_n bounds the relative error of those n rounded operations.
        let n_u = measurement.fd_sequence.len() as f64 * (f64::EPSILON / 2.0);
        let rounding_bound = upper.abs().max(lower.abs()) * (n_u / (1.0 - n_u));
        if measurement.fd_mean < lower - rounding_bound
            || measurement.fd_mean > upper + rounding_bound
        {
            out.push(format!(
                "fd_mean={} 不在逐条分歧的 min..max（{lower}..{upper}）之间",
                measurement.fd_mean
            ));
        }
    }
    for (name, sequence) in [
        ("fe_sequence_a", &measurement.fe_sequence_a),
        ("fe_sequence_b", &measurement.fe_sequence_b),
        ("eta_sequence_a", &measurement.eta_sequence_a),
        ("eta_sequence_b", &measurement.eta_sequence_b),
    ] {
        if sequence.iter().any(|value| !value.is_finite()) {
            out.push(format!("{name} 含非有限读数"));
        }
    }
    out
}

/// `equivalence.divergence`：ready 时按上游 verdict 词表映射三态。
fn judge_divergence(source: &EvidenceSource) -> Judgement {
    let measurement: DivergenceMeasurement = match serde_json::from_value(source.artifact.clone()) {
        Ok(measurement) => measurement,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {SCHEMA_DIVERGENCE_MEASUREMENT} 解析：{error}"
            ))
        }
    };
    let violations = divergence_self_violations(&measurement);
    if !violations.is_empty() {
        return missing(format!("上游产物不自证：{}", first_violation(&violations)));
    }
    // verdict 独立复算：eps_eq 在场时 verdict 由 (fd_mean, eps_eq, bootstrap_ci)
    // 完整决定（单一实现 = atlas-equivalence 的复算核）；缺省 ⇒ 无法复算，
    // 如实降级 missing，不把声明式判定冒充已复算。
    let verdict_violations = divergence_verdict_violations(&measurement);
    if !verdict_violations.is_empty() {
        return missing(format!(
            "上游产物不自证：verdict 复算不一致 —— {}",
            first_violation(&verdict_violations)
        ));
    }
    if measurement.eps_eq.is_none() {
        return missing(String::from(
            "上游分歧测量缺 eps_eq：等价判定无法由 (fd_mean, eps_eq, bootstrap_ci) 独立复算；\
             请在 equivalence 声明里给出 eps_eq 后重跑 divergence",
        ));
    }
    if measurement.status != DIVERGENCE_READY {
        return missing(format!(
            "上游分歧测量 status=`{}` 非 ready：{}",
            measurement.status,
            measurement.reasons.join("; ")
        ));
    }
    match measurement.equivalence_verdict.as_str() {
        DIVERGENCE_EQUIVALENT => satisfied(),
        DIVERGENCE_NON_EQUIVALENT => refuted(format!(
            "分歧测量判定 `{DIVERGENCE_NON_EQUIVALENT}`：两条实现路径不等价，声明的等价性被反驳"
        )),
        DIVERGENCE_UNDETERMINED => missing(format!(
            "分歧测量判定 `{DIVERGENCE_UNDETERMINED}`：等价性未判定，不冒充等价"
        )),
        other => missing(format!(
            "分歧测量给出未知 equivalence_verdict `{other}`：未知判定不得冒充等价"
        )),
    }
}

/// envelope 的 status 词表 → 三态（**永不 refuted**：它只说证据够不够，不反驳主张）。
///
/// 直接对上游枚举穷尽匹配：上游新增状态时这里编译期报错，不会静默落进某一态。
fn envelope_three_state(status: EvidenceStatus) -> (&'static str, &'static str) {
    match status {
        EvidenceStatus::Answerable => (EVIDENCE_SATISFIED, "answerable"),
        EvidenceStatus::Insufficient => (EVIDENCE_MISSING, "insufficient"),
        EvidenceStatus::Undetermined => (EVIDENCE_MISSING, "undetermined"),
        EvidenceStatus::Invalid => (EVIDENCE_MISSING, "invalid"),
    }
}

/// 记录产物与按内嵌 request 重放结果的逐字段差异（首条具名）。
fn assessment_drift(
    recorded: &EvidenceAssessment,
    recomputed: &EvidenceAssessment,
) -> Option<String> {
    if recorded.status != recomputed.status {
        return Some(format!(
            "status 记录为 `{}`，按内嵌 request 复算为 `{}`",
            envelope_three_state(recorded.status).1,
            envelope_three_state(recomputed.status).1
        ));
    }
    for (field, got, want) in [
        ("satisfied", &recorded.satisfied, &recomputed.satisfied),
        ("missing", &recorded.missing, &recomputed.missing),
        ("blocked", &recorded.blocked, &recomputed.blocked),
        (
            "optional_missing",
            &recorded.optional_missing,
            &recomputed.optional_missing,
        ),
        (
            "optional_blocked",
            &recorded.optional_blocked,
            &recomputed.optional_blocked,
        ),
    ] {
        if got != want {
            return Some(format!(
                "{field} 记录为 {got:?}，按内嵌 request 复算为 {want:?}"
            ));
        }
    }
    if recorded.predicate_trace != recomputed.predicate_trace {
        return Some("predicate_trace 与按内嵌 request 复算不一致".into());
    }
    None
}

/// `envelope.assess`：用 owning crate 的判定入口重放内嵌请求，再按 status 词表映射。
fn judge_assessment(source: &EvidenceSource) -> Judgement {
    let recorded: EvidenceAssessment = match serde_json::from_value(source.artifact.clone()) {
        Ok(recorded) => recorded,
        Err(error) => {
            return missing(format!(
                "上游产物不自证：无法按 {} 解析：{error}",
                atlas_envelope::schema::SCHEMA_EVIDENCE_ASSESSMENT
            ))
        }
    };
    let recomputed = match assess_answerability(&recorded.request) {
        Ok(recomputed) => recomputed,
        Err(problem) => {
            return missing(format!(
                "上游产物不自证：按内嵌 request 重放 envelope.assess 失败：{problem}"
            ))
        }
    };
    if let Some(drift) = assessment_drift(&recorded, &recomputed) {
        return missing(format!("上游产物不自证：{drift}"));
    }
    let (status, label) = envelope_three_state(recorded.status);
    if status == EVIDENCE_SATISFIED {
        return satisfied();
    }
    missing(format!(
        "证据信封判定 `{label}`：它只说证据够不够，不反驳主张（missing={:?}、blocked={:?}）",
        recorded.missing, recorded.blocked
    ))
}

/// 逐 source 判定（未知 kind 在输入违例里已被拒；这里仍 fail-closed 到 missing）。
fn judge_source(source: &EvidenceSource) -> Judgement {
    match source.kind.as_str() {
        SOURCE_FOUNDRY_AXIS_TWINS => judge_axis_twins(source),
        SOURCE_EQUIVALENCE_DIVERGENCE => judge_divergence(source),
        SOURCE_ENVELOPE_ASSESS => judge_assessment(source),
        other => missing(format!("未知 kind `{other}`：不得冒充证据")),
    }
}

/// 一条需求的多条 source 聚合：任一 refuted ⇒ refuted；否则全 satisfied ⇒ satisfied；否则 missing。
fn aggregate(contributions: &[&Judgement]) -> (&'static str, String) {
    if contributions.is_empty() {
        return (EVIDENCE_MISSING, "缺上游证据".into());
    }
    let reasons: Vec<&str> = contributions
        .iter()
        .filter(|judgement| judgement.status == EVIDENCE_REFUTED)
        .map(|judgement| judgement.reason.as_str())
        .collect();
    if !reasons.is_empty() {
        return (EVIDENCE_REFUTED, reasons.join("; "));
    }
    if contributions
        .iter()
        .all(|judgement| judgement.status == EVIDENCE_SATISFIED)
    {
        return (EVIDENCE_SATISFIED, String::new());
    }
    let reasons: Vec<&str> = contributions
        .iter()
        .filter(|judgement| judgement.status != EVIDENCE_SATISFIED)
        .map(|judgement| judgement.reason.as_str())
        .collect();
    (EVIDENCE_MISSING, reasons.join("; "))
}

/// 复算结果（生产者与规则共用）。
pub(super) struct Computed {
    pub(super) evidence: Vec<GateEvidence>,
    pub(super) uncollected: Vec<UncollectedRequirement>,
    pub(super) counts: EvidenceCounts,
    pub(super) verdict_preview: String,
}

/// 收集复算：逐 source 判定 + 逐需求聚合（单一实现）。
pub(super) fn compute(request: &GateEvidenceRequest) -> Computed {
    let judgements: Vec<Judgement> = request.sources.iter().map(judge_source).collect();
    let mut evidence = Vec::new();
    let mut uncollected = Vec::new();
    let mut satisfied = Vec::new();
    let mut refuted = Vec::new();
    let mut missing = Vec::new();
    for requirement in &request.proposal.evidence_requirements {
        let mut contributions = Vec::new();
        let mut references: Vec<&str> = Vec::new();
        for (source, judgement) in request.sources.iter().zip(&judgements) {
            if &source.requirement == requirement {
                contributions.push(judgement);
                references.push(source.reference.as_str());
            }
        }
        let (status, reason) = aggregate(&contributions);
        references.sort_unstable();
        references.dedup();
        evidence.push(GateEvidence {
            requirement: requirement.clone(),
            status: status.into(),
            reference: references.join(";"),
        });
        match status {
            EVIDENCE_SATISFIED => satisfied.push(requirement.clone()),
            EVIDENCE_REFUTED => refuted.push(requirement.clone()),
            _ => missing.push(requirement.clone()),
        }
        if status != EVIDENCE_SATISFIED {
            uncollected.push(UncollectedRequirement {
                requirement: requirement.clone(),
                reason,
            });
        }
    }
    let counts = EvidenceCounts {
        requirements: request.proposal.evidence_requirements.len(),
        satisfied: satisfied.len(),
        refuted: refuted.len(),
        missing: missing.len(),
    };
    Computed {
        evidence,
        uncollected,
        counts,
        verdict_preview: recompute_verdict_value(&satisfied, &refuted, &missing).into(),
    }
}
