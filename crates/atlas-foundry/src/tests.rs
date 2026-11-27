use crate::*;

fn row(quantity: &str, measured: Option<f64>, expected: Option<f64>, tolerance: Option<f64>, status: &str) -> RecoveryRow {
    RecoveryRow {
        quantity: quantity.into(),
        location: "layer0.head0".into(),
        measured,
        expected,
        tolerance,
        tolerance_source: Some("float32 serial reduction bound".into()),
        status: status.into(),
        truth_ref: Some("fixtures/foundry/planted_truth.json#/rows/0".into()),
        provenance: "session:sha256:abc".into(),
        evidence_surface: "worker_capture".into(),
        session: Some("session:sha256:abc".into()),
    }
}

fn case(case_id: &str, mode: &str, null_of: Option<&str>, rows: Vec<RecoveryRow>) -> FoundryCase {
    FoundryCase {
        case_id: case_id.into(),
        mode: mode.into(),
        null_of: null_of.map(str::to_string),
        relationship: "ablation_zero".into(),
        sessions: vec!["session:sha256:abc".into()],
        assessment: if mode == MODE_PLANTED {
            Some(CaseAssessment {
                request_id: format!("{case_id}.request"),
                envelope: format!("{case_id}.envelope"),
                id: format!("{case_id}.assessment"),
                status: "answerable".into(),
                satisfied: vec!["req".into()],
                missing: vec![],
                blocked: vec![],
            })
        } else {
            None
        },
        rows,
    }
}

fn report(cases: Vec<FoundryCase>) -> FoundryReport {
    let counts = report_counts(&cases);
    FoundryReport {
        schema: SCHEMA_FOUNDRY_REPORT.into(),
        generator: "model_foundry.py".into(),
        generator_version: "1".into(),
        created_at: None,
        spec_digest: "sha256:spec".into(),
        truth_digest: "sha256:truth".into(),
        cases,
        counts,
        note: None,
    }
}

#[test]
fn recovered_within_tolerance_passes_and_null_stays_undetermined() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![
            row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED),
            row("head1_output_norm", Some(0.0), Some(0.0), Some(1e-6), STATUS_RECOVERED),
        ],
    );
    let null = case(
        "causal_head_null",
        MODE_NULL,
        Some("causal_head"),
        vec![row("head0_output_norm", Some(0.0), None, None, STATUS_UNDETERMINED)],
    );
    let violations = recovery_violations(&report(vec![planted, null]));
    assert!(violations.is_empty(), "{violations:?}");
}

#[test]
fn recovered_outside_tolerance_is_rejected() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.7), Some(0.5), Some(1e-3), STATUS_RECOVERED)],
    );
    let violations = recovery_violations(&report(vec![planted]));
    assert!(violations.iter().any(|v| v.contains("与三要素重算")), "{violations:?}");
}

#[test]
fn null_case_cannot_claim_an_effect() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    let null = case(
        "causal_head_null",
        MODE_NULL,
        Some("causal_head"),
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    let violations = recovery_violations(&report(vec![planted, null]));
    assert!(violations.iter().any(|v| v.contains("null 对照不得产生效应结论")), "{violations:?}");
}

#[test]
fn mismatch_inside_tolerance_is_rejected() {
    let planted = case(
        "task_vector",
        MODE_PLANTED,
        None,
        vec![row("function_vector_norm", Some(1.0), Some(1.0), Some(1e-3), STATUS_MISMATCH)],
    );
    let violations = recovery_violations(&report(vec![planted]));
    assert!(violations.iter().any(|v| v.contains("与三要素重算")), "{violations:?}");
}

#[test]
fn recovered_without_tolerance_is_rejected() {
    let planted = case(
        "known_spectrum",
        MODE_PLANTED,
        None,
        vec![row("top_singular_value", Some(2.0), Some(2.0), None, STATUS_RECOVERED)],
    );
    let violations = recovery_violations(&report(vec![planted]));
    assert!(violations.iter().any(|v| v.contains("必须同时给出")), "{violations:?}");
    assert!(violations.iter().any(|v| v.contains("与三要素重算")), "{violations:?}");
}

#[test]
fn undetermined_that_actually_passes_tolerance_is_rejected() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_UNDETERMINED)],
    );
    let violations = recovery_violations(&report(vec![planted]));
    assert!(violations.iter().any(|v| v.contains("静默放过")), "{violations:?}");
}

#[test]
fn counts_must_match_row_recomputation() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    let mut report = report(vec![planted]);
    report.counts.recovered = 2;
    let violations = recovery_violations(&report);
    assert!(violations.iter().any(|v| v.contains("counts 与逐行重算不一致")), "{violations:?}");
}

#[test]
fn duplicate_case_and_row_are_rejected() {
    let rows = vec![
        row("head0_output_norm", Some(0.0), Some(0.0), Some(1e-9), STATUS_RECOVERED),
        row("head0_output_norm", Some(0.0), Some(0.0), Some(1e-9), STATUS_RECOVERED),
    ];
    let planted = case("causal_head", MODE_PLANTED, None, rows.clone());
    let duplicate = case("causal_head", MODE_PLANTED, None, rows);
    let violations = recovery_violations(&report(vec![planted, duplicate]));
    assert!(violations.iter().any(|v| v.contains("用例 id `causal_head` 重复")), "{violations:?}");
    assert!(violations.iter().any(|v| v.contains("(quantity, location) 重复")), "{violations:?}");
}

#[test]
fn null_without_a_target_planted_case_is_rejected() {
    let null = case("causal_head_null", MODE_NULL, Some("missing"), vec![row("x", None, None, None, STATUS_UNDETERMINED)]);
    let violations = recovery_violations(&report(vec![null]));
    assert!(violations.iter().any(|v| v.contains("不是种植用例")), "{violations:?}");
}

#[test]
fn status_helpers_follow_the_three_witnesses() {
    assert_eq!(recovery_status(Some(1.0), Some(1.0), Some(0.1)), STATUS_RECOVERED);
    assert_eq!(recovery_status(Some(1.0), Some(0.8), Some(0.1)), STATUS_MISMATCH);
    assert_eq!(recovery_status(Some(1.0), Some(1.0), None), STATUS_UNDETERMINED);
    assert_eq!(recovery_status(Some(1.0), Some(1.0), Some(0.0)), STATUS_UNDETERMINED);
    assert_eq!(recovery_status(Some(f64::NAN), Some(1.0), Some(0.1)), STATUS_UNDETERMINED);
}

#[test]
fn planted_case_without_assessment_is_rejected() {
    let mut planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    planted.assessment = None;
    let violations = recovery_violations(&report(vec![planted]));
    assert!(violations.iter().any(|v| v.contains("必须携带 envelope.assess")), "{violations:?}");
}

#[test]
fn answerable_assessment_with_unrecovered_row_is_rejected() {
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.9), Some(0.5), Some(1e-3), STATUS_MISMATCH)],
    );
    let violations = recovery_violations(&report(vec![planted]));
    assert!(
        violations.iter().any(|v| v.contains("assessment 判 answerable，但存在未回收")),
        "{violations:?}"
    );
}

#[test]
fn non_answerable_assessment_with_all_rows_recovered_is_rejected() {
    let mut planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    if let Some(assessment) = planted.assessment.as_mut() {
        assessment.status = "insufficient".into();
    }
    let violations = recovery_violations(&report(vec![planted]));
    assert!(
        violations.iter().any(|v| v.contains("未判 answerable，但全部可判定行都 recovered")),
        "{violations:?}"
    );
}

#[test]
fn null_case_cannot_carry_recovery_assessment() {
    let mut null = case(
        "causal_head_null",
        MODE_NULL,
        Some("causal_head"),
        vec![row("head0_output_norm", None, None, None, STATUS_UNDETERMINED)],
    );
    null.assessment = Some(CaseAssessment {
        request_id: "r".into(),
        envelope: "e".into(),
        id: "a".into(),
        status: "answerable".into(),
        satisfied: vec![],
        missing: vec![],
        blocked: vec![],
    });
    let planted = case(
        "causal_head",
        MODE_PLANTED,
        None,
        vec![row("head0_output_norm", Some(0.5), Some(0.5), Some(1e-6), STATUS_RECOVERED)],
    );
    let violations = recovery_violations(&report(vec![planted, null]));
    assert!(
        violations.iter().any(|v| v.contains("null 用例 `causal_head_null` 不得携带回收判定")),
        "{violations:?}"
    );
}

fn fuzz_case(
    sample_id: &str,
    outcome: &str,
    reason: Option<&str>,
    report_digest: Option<&str>,
) -> FuzzCase {
    FuzzCase {
        sample_id: sample_id.into(),
        axes: [
            ("attention_kind".to_string(), "mha".to_string()),
            ("tied_embeddings".to_string(), "true".to_string()),
        ]
        .into_iter()
        .collect(),
        outcome: outcome.into(),
        reason: reason.map(str::to_string),
        spec_digest: format!("sha256:{sample_id}"),
        report_digest: report_digest.map(str::to_string),
        duration_ms: 5,
    }
}

fn fuzz_report(cases: Vec<FuzzCase>) -> FuzzReport {
    let samples = cases.len() as u64;
    let elapsed_ms = 1000u64;
    FuzzReport {
        schema: SCHEMA_FUZZ_REPORT.into(),
        generator: "model_foundry.py".into(),
        generator_version: "1".into(),
        seed: 1109,
        counts: fuzz_counts(&cases),
        coverage: fuzz_coverage(&cases),
        cases,
        measured: FuzzMeasurement {
            elapsed_ms,
            samples,
            cases_per_hour: samples as f64 * 3_600_000.0 / elapsed_ms as f64,
        },
        note: "开放轴采样；未实现轴诚实拒绝".into(),
    }
}

#[test]
fn fuzz_report_with_all_rate_outcomes_passes() {
    let report = fuzz_report(vec![
        fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0")),
        fuzz_case("s1", OUTCOME_HONEST_REFUSAL, Some("moe 未实现"), None),
        fuzz_case("s2", OUTCOME_CRASH, Some("traceback"), None),
        fuzz_case("s3", OUTCOME_SILENT_WRONG, Some("mismatch 0.9 > 1e-6"), None),
        fuzz_case("s4", OUTCOME_ARCHITECTURE_GUESS, Some("quantization 被忽略"), None),
    ]);
    assert_eq!(fuzz_violations(&report), Vec::<String>::new());
}

#[test]
fn ok_without_report_digest_is_rejected() {
    let report = fuzz_report(vec![fuzz_case("s0", OUTCOME_OK, None, None)]);
    assert!(
        fuzz_violations(&report)
            .iter()
            .any(|v| v.contains("判 ok 必须附回收报告摘要")),
        "{:?}",
        fuzz_violations(&report)
    );
}

#[test]
fn honest_refusal_needs_reason_and_no_report() {
    let missing_reason = fuzz_report(vec![fuzz_case("s0", OUTCOME_HONEST_REFUSAL, None, None)]);
    assert!(fuzz_violations(&missing_reason)
        .iter()
        .any(|v| v.contains("必须给出拒绝原因")));
    let with_report = fuzz_report(vec![fuzz_case(
        "s0",
        OUTCOME_HONEST_REFUSAL,
        Some("moe 未实现"),
        Some("sha256:report"),
    )]);
    assert!(fuzz_violations(&with_report)
        .iter()
        .any(|v| v.contains("不应有回收报告")));
}

#[test]
fn tampered_counts_and_coverage_are_rejected() {
    let mut report = fuzz_report(vec![
        fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0")),
        fuzz_case("s1", OUTCOME_HONEST_REFUSAL, Some("moe 未实现"), None),
    ]);
    report.counts.ok = 2;
    assert!(fuzz_violations(&report)
        .iter()
        .any(|v| v.contains("counts 与逐例重算不一致")));
    report.counts = fuzz_counts(&report.cases);
    report
        .coverage
        .insert("attention_kind".into(), vec!["gqa".into()]);
    assert!(fuzz_violations(&report)
        .iter()
        .any(|v| v.contains("coverage 与逐例重算不一致")));
}

#[test]
fn measured_rate_must_recompute_from_elapsed() {
    let mut report = fuzz_report(vec![fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0"))]);
    report.measured.cases_per_hour *= 2.0;
    assert!(fuzz_violations(&report)
        .iter()
        .any(|v| v.contains("cases_per_hour")));
    report.measured.cases_per_hour =
        report.measured.samples as f64 * 3_600_000.0 / report.measured.elapsed_ms as f64;
    report.measured.elapsed_ms = 0;
    assert!(fuzz_violations(&report)
        .iter()
        .any(|v| v.contains("elapsed_ms 必须 > 0")));
}

#[test]
fn duplicate_sample_ids_and_unknown_outcomes_are_rejected() {
    let report = fuzz_report(vec![
        fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0")),
        fuzz_case("s0", "looks_fine", None, None),
    ]);
    let violations = fuzz_violations(&report);
    assert!(violations.iter().any(|v| v.contains("采样 id 重复")));
    assert!(violations.iter().any(|v| v.contains("不在白名单")));
}

#[test]
fn counts_split_forward_backed_rows_from_static_rows() {
    let mut static_row = row("spectrum_top", Some(3.0), Some(3.0), Some(1e-6), STATUS_RECOVERED);
    static_row.evidence_surface = "static_tensor".into();
    static_row.session = None;
    let report = report(vec![case("causal_head", MODE_PLANTED, None, vec![
        row("attn_norm", Some(0.0), Some(0.0), Some(1e-6), STATUS_RECOVERED),
        static_row,
    ])]);
    assert!(recovery_violations(&report).is_empty(), "{:?}", recovery_violations(&report));
    assert_eq!(report.counts.session_backed_rows, 1);
    assert_eq!(report.counts.no_session_rows, 1);
}

#[test]
fn an_undeclared_evidence_surface_is_rejected() {
    let mut blank = row("attn_norm", Some(0.0), Some(0.0), Some(1e-6), STATUS_RECOVERED);
    blank.evidence_surface = " ".into();
    let report = report(vec![case("causal_head", MODE_PLANTED, None, vec![blank])]);
    assert!(recovery_violations(&report)
        .iter()
        .any(|v| v.contains("evidence_surface")));
}

#[test]
fn a_session_pointer_must_be_declared_by_the_case() {
    let mut orphan = row("attn_norm", Some(0.0), Some(0.0), Some(1e-6), STATUS_RECOVERED);
    orphan.session = Some("session:sha256:ghost".into());
    let report = report(vec![case("causal_head", MODE_PLANTED, None, vec![orphan])]);
    assert!(recovery_violations(&report)
        .iter()
        .any(|v| v.contains("没登记在用例 sessions 里")));
}

#[test]
fn declared_counts_cannot_hide_a_missing_session_split() {
    let mut report = report(vec![case("causal_head", MODE_PLANTED, None, vec![
        row("attn_norm", Some(0.0), Some(0.0), Some(1e-6), STATUS_RECOVERED),
    ])]);
    report.counts.session_backed_rows = 0;
    report.counts.no_session_rows = 1;
    assert!(recovery_violations(&report)
        .iter()
        .any(|v| v.contains("session_backed_rows")));
}
