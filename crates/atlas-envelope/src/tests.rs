//! 四项证据能力的单元语义。
//!
//! 覆盖口径：谓词引用未声明统计量、可选需求、精度 / 截断、重复 id、`any` 带 unknown
//! 分支、一份证据回答两个问题，加上更新有效性的相交与有界复用、见证求值走
//! `atlas-formula`、敏感性只看声明标签。
//! 每个测试都同时检查「判定」与「为什么」，不接受只有状态没有原因的结论。

use crate::contract::*;
use crate::schema::{
    self, SCHEMA_ANSWERABLE_REQUEST, SCHEMA_SENSITIVITY_REQUEST, SCHEMA_WITNESS_REQUEST,
};
use crate::{assess_answerability, assess_sensitivity, assess_validity, search_witness};
use serde_json::Value;

mod answerable;
mod validity;

/// `envelope.assess` 请求载荷的仓内基准样本。字段名与嵌套形状逐字写在这里，本文件用它
/// 锁住契约的 wire 形状：`tests/answerable.rs` 把它解析进 `AnswerableRequest`，解析不了即红。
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
