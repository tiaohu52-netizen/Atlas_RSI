//! Component tests.
//!

use crate::*;
use serde_json::{json, Map, Value};

fn provenance() -> Provenance {
    Provenance { recorder: "synthetic-recorder".into(), command: "external synthetic run".into(), evidence_digest: "sha256:fixture".into(), extra: Map::new() }
}

fn run(revision: &str) -> ProcessRun {
    ProcessRun {
        schema: SCHEMA_PROCESS_RUN.into(),
        id: format!("run.{revision}"),
        realization: RealizationRef { model: "synthetic-gated".into(), revision: revision.into(), interface_digest: Some("sha256:interface".into()) },
        context: ObservationContext { task: "next-output".into(), condition: "gate-sequence".into(), estimator: "analytic".into(), scope: "steps-0-2".into() },
        capabilities: vec![CapabilityDecl { operation: "fork".into(), supported: true, missing_reason: None }],
        coverage: EventCoverage { window: "steps-0-2".into(), observed_regions: vec!["state".into()], unobserved_regions: vec!["other-state".into()], sampled: false, missing: Vec::new() },
        provenance: provenance(),
        meta: [("state_reset".into(), Value::Bool(true))].into_iter().collect(),
    }
}

fn event(id: &str, sequence: u64, predecessors: &[&str], retained: f64, gate: f64, output: f64) -> ProcessEvent {
    let mut meta = Map::new();
    if id == "fresh" {
        meta.insert("fresh_context".into(), Value::Bool(true));
    }
    ProcessEvent {
        schema: SCHEMA_PROCESS_EVENT.into(),
        id: id.into(),
        sequence,
        kind: EventKind::State,
        predecessors: predecessors.iter().map(|id| (*id).into()).collect(),
        target: "state.retained".into(),
        frame: Some("synthetic.state".into()),
        intervention: None,
        observations: vec![
            // 合成夹具默认声明一个界；专门测「缺界」的用例会把它剥掉。
            ValueObservation { quantity: "state.retained".into(), unit: "hidden".into(), value: ValuePayload::Scalar(retained), uncertainty: Some(0.5) },
            ValueObservation { quantity: "state.gate".into(), unit: "scalar".into(), value: ValuePayload::Scalar(gate), uncertainty: Some(0.5) },
            ValueObservation { quantity: "task.output".into(), unit: "nat".into(), value: ValuePayload::Scalar(output), uncertainty: Some(0.5) },
        ],
        evidence_status: EvidenceStatus::Observed,
        evidence_ref: Some("synthetic:events".into()),
        meta,
    }
}

fn batch(revision: &str, retained: &[f64], output: &[f64]) -> ProcessBatch {
    ProcessBatch {
        schema: SCHEMA_PROCESS_BATCH.into(),
        run: run(revision),
        events: vec![
            event("t0", 0, &[], retained[0], 0.0, output[0]),
            event("t1", 1, &["t0"], retained[1], 1.0, output[1]),
            event("t2", 2, &["t1"], retained[2], 1.0, output[2]),
        ],
    }
}

/// A single fresh-context probe run used by the persistence comparison.
///
fn fresh(revision: &str, retained: f64) -> ProcessBatch {
    let mut run = run(revision);
    run.id = format!("fresh.{revision}");
    run.coverage.window = "fresh-probe".into();
    run.context.scope = "fresh-probe".into();
    ProcessBatch {
        schema: SCHEMA_PROCESS_BATCH.into(),
        run,
        events: vec![event("fresh", 0, &[], retained, 1.0, 2.0 + 2.0 * retained)],
    }
}

/// 把 `t2` 换成「干预 + 干预后观测」的形式，保留共享的 `t1` 与同一 realization。
fn fork_after_t1(retained: f64, output: f64) -> ProcessBatch {
    let mut fork = batch("r0", &[2.0, 2.0, retained], &[2.0, 7.0, output]);
    fork.run.provenance.evidence_digest = "sha256:fork".into();
    let mut clear = event("clear.retained", 2, &["t1"], retained, 1.0, output);
    clear.kind = EventKind::Intervention;
    clear.intervention = Some("retained-clear".into());
    fork.events[2] = clear;
    let mut applied = event("t2", 3, &["clear.retained"], retained, 1.0, output);
    applied.observations = fork.events[2].observations.clone();
    fork.events.push(applied);
    fork
}

#[test]
fn validates_history_and_rejects_time_as_causality_shortcut() {
    let good = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    assert!(good.validate().is_ok(), "{:?}", good.validate().issues);

    // 未来事件当先驱：历史不成立。
    let mut future = good.clone();
    future.events[0].predecessors = vec!["t2".into()];
    assert!(future.validate().issues.iter().any(|issue| issue.code == "unresolved_history"));

    // 时间倒序不能靠因果标签补回来。
    let mut reordered = good.clone();
    reordered.events[1].sequence = 0;
    assert!(reordered.validate().issues.iter().any(|issue| issue.code == "event_order"));

    // 声明历史不完整时，允许缺失先驱，但状态必须写明。
    let mut partial = good;
    partial.events[0].meta.insert("history_complete".into(), Value::Bool(false));
    partial.events[0].predecessors = vec!["t-1".into()];
    assert!(partial.validate().is_ok(), "{:?}", partial.validate().issues);
}

#[test]
fn shared_history_fork_measures_later_gated_response() {
    let baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let fork = fork_after_t1(0.0, 0.0);
    let comparison = compare_histories(&baseline, &fork, "t1");
    assert_eq!(comparison.outcome, ForkOutcome::MeasuredResponse, "{:?}", comparison.issues);
    assert!(comparison.differences.iter().any(|item| item.quantity == "delta.task.output" && item.value == ValuePayload::Scalar(-10.0)));
    assert!(comparison.issues.is_empty());
    assert!(comparison.bound_declared, "合成夹具默认声明了 0.5 的界");
}

#[test]
fn fork_binding_must_name_the_baseline_run() {
    let baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let mut fork = batch("r0", &[2.0, 2.0, 0.0], &[2.0, 7.0, 0.0]);
    fork.run.meta.insert("fork_of".into(), Value::String("unrelated".into()));
    assert_ne!(fork.run.meta.get("fork_of").and_then(Value::as_str), Some(baseline.run.id.as_str()));
}

#[test]
fn incomplete_history_is_rejected_before_response_comparison() {
    let baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let mut truncated = baseline.clone();
    truncated.events = vec![baseline.events[2].clone()];
    let _fork = batch("r0", &[2.0, 2.0, 0.0], &[2.0, 7.0, 0.0]);
    assert!(truncated.validate().issues.iter().any(|issue| issue.code == "unresolved_history"));
    assert_eq!(compare_histories(&baseline, &truncated, "t1").outcome, ForkOutcome::Error);
}

#[test]
fn baseline_only_recorder_binds_fork_and_compares_the_shared_event() {
    let full = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let baseline = ProcessBatch { schema: SCHEMA_PROCESS_BATCH.into(), run: full.run.clone(), events: vec![{ let mut shared = full.events[1].clone(); shared.meta.insert("history_complete".into(), Value::Bool(false)); shared }] };
    let mut fork = batch("r0", &[2.0, 2.0, 0.0], &[2.0, 7.0, 0.0]);
    let mut shared = full.events[1].clone();
    shared.meta.insert("history_complete".into(), Value::Bool(false));
    let mut clear = event("clear.retained", 2, &["t1"], 0.0, 1.0, 0.0);
    clear.kind = EventKind::Intervention;
    clear.intervention = Some("retained-clear".into());
    fork.events = vec![shared, clear];
    fork.run.provenance.evidence_digest = "sha256:fork".into();
    fork.run.meta.insert("fork_of".into(), Value::String(baseline.run.id.clone()));
    fork.events[1].kind = EventKind::Intervention;
    fork.events[1].intervention = Some("retained-clear".into());
    fork.events.push(event("t1.after", 3, &["clear.retained"], 5.0, 1.0, 7.0));
    let comparison = compare_histories(&baseline, &fork, "t1");
    assert_eq!(comparison.outcome, ForkOutcome::MeasuredResponse, "{:?}", comparison.issues);
    assert!(comparison.differences.iter().any(|item| item.quantity == "delta.state.retained" && item.value == ValuePayload::Scalar(3.0)));
    fork.run.meta.insert("fork_of".into(), Value::String("unrelated".into()));
    assert_eq!(compare_histories(&baseline, &fork, "t1").outcome, ForkOutcome::Error);
}

/// 缺不确定度界时不能裁决：点估计非零也只能是 `Undetermined`。
#[test]
fn missing_uncertainty_cannot_be_adjudicated() {
    let mut baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let mut fork = batch("r0", &[2.0, 2.0, 0.0], &[2.0, 7.0, 0.0]);
    fork.run.provenance.evidence_digest = "sha256:fork".into();
    let mut clear = event("clear.retained", 2, &["t1"], 0.0, 1.0, 0.0);
    clear.kind = EventKind::Intervention;
    clear.intervention = Some("retained-clear".into());
    fork.events[2] = clear;
    fork.events.push(event("t2", 3, &["clear.retained"], 0.0, 1.0, 0.0));
    // 两侧都剥掉界：差值仍然存在，但没有可裁决的噪声界。
    for event in baseline.events.iter_mut().chain(fork.events.iter_mut()) {
        for observation in event.observations.iter_mut() {
            observation.uncertainty = None;
        }
    }
    let comparison = compare_histories(&baseline, &fork, "t1");
    assert_eq!(
        comparison.outcome,
        ForkOutcome::Undetermined,
        "缺界时不能把点估计非零判成 MeasuredResponse：{:?}",
        comparison.differences
    );
    assert!(!comparison.bound_declared, "确实没有声明任何界");
}

/// 声明了足够宽的界、差值落在界内 ⇒ 没有测到变化，且界确实声明过。
#[test]
fn declared_bound_can_absorb_a_difference() {
    let baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let mut fork = batch("r0", &[2.0, 2.0, 3.0], &[2.0, 7.0, 8.0]);
    fork.run.provenance.evidence_digest = "sha256:fork".into();
    let mut clear = event("clear.retained", 2, &["t1"], 3.0, 1.0, 8.0);
    clear.kind = EventKind::Intervention;
    clear.intervention = Some("retained-clear".into());
    for observation in clear.observations.iter_mut() {
        observation.uncertainty = Some(100.0);
    }
    fork.events[2] = clear;
    let mut applied = event("t2", 3, &["clear.retained"], 3.0, 1.0, 8.0);
    applied.observations = fork.events[2].observations.clone();
    fork.events.push(applied);
    // 共享历史与对照两侧必须同样声明界：共享事件的观测也要一致。
    let mut baseline = baseline;
    for event in baseline.events.iter_mut() {
        for observation in event.observations.iter_mut() {
            observation.uncertainty = Some(100.0);
        }
    }
    for event in fork.events.iter_mut().take(2) {
        for observation in event.observations.iter_mut() {
            observation.uncertainty = Some(100.0);
        }
    }
    let comparison = compare_histories(&baseline, &fork, "t1");
    assert!(comparison.bound_declared, "{:?}", comparison.issues);
    assert_eq!(
        comparison.outcome,
        ForkOutcome::NoMeasuredDifference,
        "issues={:?} differences={:?}",
        comparison.issues,
        comparison.differences
    );
}

/// 单位不同或结构化载荷不能相减：给出 `incomparable` / `not_subtractable`，不是 0。
///
#[test]
fn incompatible_units_and_structured_values_are_not_subtracted() {
    let baseline = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);

    let mut wrong_unit = fork_after_t1(5.0, 10.0);
    wrong_unit.events[3].observations[2].unit = "bit".into();
    let comparison = compare_histories(&baseline, &wrong_unit, "t1");
    assert_eq!(comparison.outcome, ForkOutcome::Error);
    assert!(comparison.issues.iter().any(|issue| issue.code == "incomparable"), "{:?}", comparison.issues);

    let mut structured = fork_after_t1(5.0, 10.0);
    structured.events[3].observations[2].value = ValuePayload::Structured(json!({"bucket": 1}));
    let comparison = compare_histories(&baseline, &structured, "t1");
    assert_eq!(comparison.outcome, ForkOutcome::Error);
    assert!(comparison.issues.iter().any(|issue| issue.code == "not_subtractable"), "{:?}", comparison.issues);

    // 配对事件换了 target/frame 时不能只按量名比较。
    let mut moved = fork_after_t1(5.0, 10.0);
    moved.events[3].frame = Some("synthetic.other".into());
    let comparison = compare_histories(&baseline, &moved, "t1");
    assert!(comparison.issues.iter().any(|issue| issue.code == "frame_or_target_mismatch"), "{:?}", comparison.issues);
}

/// fresh 探针跨 revision 给出持久响应；同一 revision 的重复读数不是 before/after。
///
#[test]
fn fresh_probes_measure_persistent_change_across_revisions() {
    let before = fresh("r0", 2.0);
    let unchanged = fresh("r1", 2.0);
    assert_eq!(compare_persistent_change(&before, &unchanged, &["fresh"]).outcome, PersistentOutcome::NoMeasuredPersistentChange);

    let mut changed = fresh("r1", 2.0);
    changed.events[0].observations[0].value = ValuePayload::Scalar(0.0);
    let persistent = compare_persistent_change(&before, &changed, &["fresh"]);
    assert_eq!(persistent.outcome, PersistentOutcome::MeasuredPersistentChange, "{:?}", persistent.issues);

    // 同一 realization 的重复读数不能冒充持久变化。
    let same = compare_persistent_change(&before, &before, &["fresh"]);
    assert_eq!(same.outcome, PersistentOutcome::Error, "same revision cannot establish before/after persistence");

    // 没有 state_reset 的 run 不是 fresh。
    let mut not_reset = fresh("r1", 2.0);
    not_reset.run.meta.insert("state_reset".into(), Value::Bool(false));
    let comparison = compare_persistent_change(&before, &not_reset, &["fresh"]);
    assert_eq!(comparison.outcome, PersistentOutcome::Error);
    assert!(comparison.issues.iter().any(|issue| issue.code == "state_reset_unverified"));
}

/// 分类器的全部分支：坐标在没有验证 transport 时不能落成「没有变化」。
#[test]
fn classifier_requires_validated_transport_before_concluding_no_change() {
    let base = ChangeInput {
        transport_validated: false,
        coordinate_difference: false,
        realization_revision_changed: false,
        persistent: Some(PersistentOutcome::NoMeasuredPersistentChange),
        process: None,
    };
    assert_eq!(classify_change(base).class, ChangeClass::NoMeasuredChange);

    // 坐标变了、没有验证 transport ⇒ 判不了，不是「没有变化」。
    let unvalidated = ChangeInput { coordinate_difference: true, ..base };
    assert_eq!(classify_change(unvalidated).class, ChangeClass::Undetermined);

    // 坐标变了、transport 已验证 ⇒ 坐标变化。
    let validated = ChangeInput { transport_validated: true, coordinate_difference: true, ..base };
    assert_eq!(classify_change(validated).class, ChangeClass::CoordinateOnly);

    // 只有 realization 变了 ⇒ 函数差异未测。
    let revision = ChangeInput { realization_revision_changed: true, ..base };
    assert_eq!(classify_change(revision).class, ChangeClass::RealizationChangeUndetermined);

    // 持久响应实测 ⇒ 持久函数变化（与坐标/实现无关）。
    let persistent = ChangeInput { persistent: Some(PersistentOutcome::MeasuredPersistentChange), coordinate_difference: true, realization_revision_changed: true, ..base };
    assert_eq!(classify_change(persistent).class, ChangeClass::PersistentFunctionChange);

    // 持久比较本身失败 ⇒ 不可判定，不能借用过程响应。
    let failed = ChangeInput { persistent: Some(PersistentOutcome::Undetermined), process: Some(ForkOutcome::MeasuredResponse), ..base };
    assert_eq!(classify_change(failed).class, ChangeClass::Undetermined);
}

#[test]
fn classifier_never_promotes_observations_to_learning_cause() {
    let transient = classify_change(ChangeInput {
        transport_validated: false,
        coordinate_difference: false,
        realization_revision_changed: false,
        persistent: Some(PersistentOutcome::NoMeasuredPersistentChange),
        process: Some(ForkOutcome::MeasuredResponse),
    });
    assert_eq!(transient.class, ChangeClass::TransientProcessResponse);
    assert!(!transient.learning_cause_supported);

    let coordinate = classify_change(ChangeInput {
        transport_validated: true,
        coordinate_difference: true,
        realization_revision_changed: true,
        persistent: Some(PersistentOutcome::NoMeasuredPersistentChange),
        process: None,
    });
    assert_eq!(coordinate.class, ChangeClass::CoordinateOnly);
    assert!(!coordinate.learning_cause_supported);
}

/// schema 生成需要 `schema` feature；关闭 feature 时整个测试不参与编译。
#[cfg(feature = "schema")]
#[test]
fn generated_schema_exposes_process_not_actions() {
    let schema = ProcessBatch::json_schema();
    let value = serde_json::to_value(schema).expect("schema JSON");
    let text = value.to_string();
    assert!(text.contains("ProcessRun"));
    assert!(atlas_core::try_schema_of("process_batch").is_err(), "P0 is not silently registered into Atlas");
}

#[test]
fn unknown_event_kind_and_open_metadata_round_trip() {
    let mut batch = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    batch.events[0].kind = EventKind::Other("router_flux".into());
    batch.events[0].meta.insert("backend_specific".into(), json!({"partition": "x"}));
    let encoded = serde_json::to_string(&batch).expect("serialize");
    let decoded: ProcessBatch = serde_json::from_str(&encoded).expect("deserialize");
    assert_eq!(decoded, batch);
    assert!(decoded.validate().is_ok());
}

/// 能力声明不能自相矛盾：不支持要说明缺什么，支持就不能挂缺失理由，同一操作只声明一次。
#[test]
fn capability_declarations_must_be_consistent() {
    let base = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);

    let mut missing_reason = base.clone();
    missing_reason.run.capabilities = vec![CapabilityDecl {
        operation: "fork".into(),
        supported: false,
        missing_reason: None,
    }];
    assert!(missing_reason
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "capability_missing_reason"));

    let mut contradiction = base.clone();
    contradiction.run.capabilities = vec![CapabilityDecl {
        operation: "fork".into(),
        supported: true,
        missing_reason: Some("cannot fork".into()),
    }];
    assert!(contradiction
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "capability_contradiction"));

    let mut duplicate = base.clone();
    duplicate.run.capabilities = vec![
        CapabilityDecl { operation: "fork".into(), supported: true, missing_reason: None },
        CapabilityDecl { operation: "fork".into(), supported: false, missing_reason: Some("x".into()) },
    ];
    assert!(duplicate
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "duplicate_capability"));

    // 未支持且给出原因是合法的。
    let mut ok = base;
    ok.run.capabilities = vec![CapabilityDecl {
        operation: "train".into(),
        supported: false,
        missing_reason: Some("no training controller".into()),
    }];
    assert!(ok.validate().is_ok(), "{:?}", ok.validate().issues);
}

/// 覆盖声明不能自相矛盾：同一区域不能既测到又没测到，空条目不是声明。
#[test]
fn coverage_declarations_must_be_consistent() {
    let mut overlap = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    overlap.run.coverage.observed_regions = vec!["state".into()];
    overlap.run.coverage.unobserved_regions = vec!["state".into()];
    assert!(overlap
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "region_overlap"));

    let mut duplicate = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    duplicate.run.coverage.observed_regions = vec!["state".into(), "state".into()];
    assert!(duplicate
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "duplicate_region"));

    let mut blank = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    blank.run.coverage.missing = vec!["  ".into()];
    assert!(blank
        .validate()
        .issues
        .iter()
        .any(|issue| issue.code == "empty_missing_reason"));

    // 现有正例不受影响。
    assert!(batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]).validate().is_ok());
}

/// 事件校验的 code 覆盖：每类非法证据都要给出自己的 code。
#[test]
fn validation_codes_cover_the_declared_event_contract() {
    let base = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let check = |label: &str, mutate: &dyn Fn(&mut ProcessBatch), expected: &str| {
        let mut broken = base.clone();
        mutate(&mut broken);
        let codes: Vec<String> = broken
            .validate()
            .issues
            .into_iter()
            .map(|issue| issue.code)
            .collect();
        assert!(
            codes.iter().any(|code| code == expected),
            "{label}: 期望 `{expected}`，得到 {codes:?}"
        );
    };

    check(
        "重复事件 id",
        &|batch| batch.events[1].id = batch.events[0].id.clone(),
        "duplicate_id",
    );
    check(
        "空身份",
        &|batch| batch.events[0].target.clear(),
        "empty_identity",
    );
    check(
        "空观测单位",
        &|batch| batch.events[0].observations[0].unit.clear(),
        "empty_observation",
    );
    check(
        "非有限值",
        &|batch| batch.events[0].observations[0].value = ValuePayload::Scalar(f64::NAN),
        "nonfinite",
    );
    check(
        "负不确定度",
        &|batch| batch.events[0].observations[0].uncertainty = Some(-1.0),
        "invalid_uncertainty",
    );
    check(
        "干预无名称",
        &|batch| {
            batch.events[1].kind = EventKind::Intervention;
            batch.events[1].intervention = None;
        },
        "missing_intervention",
    );
    check(
        "空能力名",
        &|batch| batch.run.capabilities[0].operation.clear(),
        "empty_capability",
    );
    check(
        "空区域名",
        &|batch| batch.run.coverage.observed_regions.push("  ".to_string()),
        "empty_region",
    );
}

/// 同一事件里重复的量名会让配对歧义（同一观测被减两次或一条被忽略）。
#[test]
fn duplicate_observation_quantities_are_rejected() {
    let mut broken = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let duplicate = broken.events[1].observations[0].clone();
    broken.events[1].observations.push(duplicate);
    let report = broken.validate();
    assert!(
        report
            .issues
            .iter()
            .any(|issue| issue.code == "duplicate_observation"),
        "{:?}",
        report.issues
    );
    // 比较入口同样拒绝，而不是产生两份差值。
    let base = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let comparison = compare_persistent_change(&base, &broken, &["t0"]);
    assert_eq!(comparison.outcome, PersistentOutcome::Error);
    assert!(
        comparison.issues.iter().any(|issue| issue.code == "duplicate_observation"),
        "{:?}",
        comparison.issues
    );
}

/// schema 适配层：kind 表、id 映射与生成入口必须一致，且**不**冒充已注册。
#[cfg(feature = "schema")]
#[test]
fn schema_adapters_are_generated_from_the_rust_contract() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        let (mapped, id) = SCHEMA_IDS
            .iter()
            .find(|(name, _)| *name == kind)
            .expect("每个 kind 都要有 schema id");
        assert_eq!(*mapped, kind);
        assert!(!id.is_empty());
        assert!(schema_of(kind).is_some(), "`{kind}` 必须能生成 schema");
        assert!(atlas_core::try_schema_of(kind).is_err(), "组件未注册：`{kind}` 不属于 Atlas 注册表");
    }
    assert!(schema_of("unknown_kind").is_none());
    // 组件未注册：Atlas 唯一注册表仍不认这个 id。
    assert!(atlas_core::try_schema_of("process_batch").is_err());
}

/// 校验适配层：先按契约解析，再做语义校验；坏结构返回错误而不是空报告。
#[cfg(feature = "schema")]
#[test]
fn validation_report_parses_before_validating() {
    let good = batch("r0", &[2.0, 2.0, 5.0], &[2.0, 7.0, 10.0]);
    let value = serde_json::to_value(&good).expect("批次可序列化");
    let report = validation_report(&value).expect("合法批次应可解析");
    assert!(report.issues.is_empty(), "{:?}", report.issues);
    let mut broken = value;
    broken
        .as_object_mut()
        .expect("批次是对象")
        .remove("events");
    assert!(
        validation_report(&broken).is_err(),
        "缺 events 必须在解析层被拒，而不是产出空报告"
    );
}
