use super::*;
use atlas_foundry::{
    calibrate_judge, certify_substitution, fuzz_counts, fuzz_coverage, report_counts,
    CalibrationCase, CalibrationRequest, CaseAssessment, FoundryCase, FuzzCase, FuzzMeasurement,
    FuzzReport, Identifiability, RecoveryRow, ReportCounts, StructureCertificate, SubstitutionRequest,
    SubstitutionRow, CASE_SHOULD_ACCEPT, CASE_SHOULD_REJECT, MODE_NULL, MODE_PLANTED,
    OUTCOME_HONEST_REFUSAL, OUTCOME_OK, SCHEMA_FOUNDRY_REPORT, SCHEMA_FUZZ_REPORT,
    SCHEMA_IDENTIFIABILITY, STATUS_GAUGE_ONLY, STATUS_IDENTIFIABLE, STATUS_RECOVERED,
    STATUS_UNDETERMINED, VERDICT_ACCEPTED, VERDICT_REJECTED,
};

fn row(quantity: &str, measured: f64, expected: f64, tolerance: f64, status: &str) -> RecoveryRow {
    RecoveryRow {
        quantity: quantity.into(),
        location: "layer0.self_attn.o_proj/input".into(),
        measured: Some(measured),
        expected: Some(expected),
        tolerance: Some(tolerance),
        tolerance_source: Some("causal_head#/meta/tolerances/zero_abs".into()),
        status: status.into(),
        truth_ref: Some("fixtures/foundry/causal_head/truth.json#/rows/0".into()),
        provenance: "measurement:session#artifacts/attn0".into(),
        evidence_surface: "worker_capture".into(),
        session: Some("session".into()),
    }
}

fn case(case_id: &str, mode: &str, null_of: Option<&str>, rows: Vec<RecoveryRow>) -> FoundryCase {
    FoundryCase {
        case_id: case_id.into(),
        mode: mode.into(),
        null_of: null_of.map(str::to_string),
        relationship: "planted_structure_recovery".into(),
        sessions: vec!["session".into()],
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

fn report_value(cases: Vec<FoundryCase>, counts: Option<ReportCounts>) -> Value {
    let counts = counts.unwrap_or_else(|| report_counts(&cases));
    serde_json::to_value(FoundryReport {
        schema: SCHEMA_FOUNDRY_REPORT.into(),
        generator: "model_foundry.py".into(),
        generator_version: "1".into(),
        created_at: None,
        spec_digest: "sha256:spec".into(),
        truth_digest: "sha256:truth".into(),
        cases,
        counts,
        note: None,
    })
    .expect("report serializes")
}

fn valid_cases() -> Vec<FoundryCase> {
    vec![
        case(
            "causal_head",
            MODE_PLANTED,
            None,
            vec![row("layer0_attn_input_norm", 0.0, 0.0, 1e-6, STATUS_RECOVERED)],
        ),
        case(
            "causal_head_null",
            MODE_NULL,
            Some("causal_head"),
            vec![row("layer0_attn_input_norm", 0.02, 0.0, 1e-6, STATUS_UNDETERMINED)],
        ),
    ]
}

#[test]
fn intact_report_passes() {
    assert!(check_foundry_truth_recovery(&report_value(valid_cases(), None)).is_empty());
}

#[test]
fn tampered_status_is_rejected() {
    let mut cases = valid_cases();
    cases[0].rows[0].status = "mismatch".into();
    let violations = check_foundry_truth_recovery(&report_value(cases, None));
    assert!(violations.iter().any(|v| v.message.contains("与三要素重算")), "{violations:?}");
}

#[test]
fn null_case_with_effect_conclusion_is_rejected() {
    let mut cases = valid_cases();
    cases[1].rows[0] = row("layer0_attn_input_norm", 0.0, 0.0, 1e-6, STATUS_RECOVERED);
    let violations = check_foundry_truth_recovery(&report_value(cases, None));
    assert!(violations.iter().any(|v| v.message.contains("null 对照不得产生效应结论")), "{violations:?}");
}

#[test]
fn tampered_counts_are_rejected() {
    let cases = valid_cases();
    let mut counts = report_counts(&cases);
    counts.recovered = 0;
    let violations = check_foundry_truth_recovery(&report_value(cases, Some(counts)));
    assert!(violations.iter().any(|v| v.message.contains("counts 与逐行重算不一致")), "{violations:?}");
}

fn fuzz_case(sample_id: &str, outcome: &str, reason: Option<&str>, report_digest: Option<&str>) -> FuzzCase {
    FuzzCase {
        sample_id: sample_id.into(),
        axes: [("attention_kind".to_string(), "mha".to_string())]
            .into_iter()
            .collect(),
        outcome: outcome.into(),
        reason: reason.map(str::to_string),
        spec_digest: format!("sha256:{sample_id}"),
        report_digest: report_digest.map(str::to_string),
        duration_ms: 3,
    }
}

fn fuzz_value(cases: Vec<FuzzCase>) -> Value {
    let samples = cases.len() as u64;
    let elapsed_ms = 1000u64;
    serde_json::to_value(FuzzReport {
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
        note: "采样边界".into(),
    })
    .expect("fuzz report serializes")
}

#[test]
fn intact_fuzz_report_passes() {
    let value = fuzz_value(vec![
        fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0")),
        fuzz_case("s1", OUTCOME_HONEST_REFUSAL, Some("moe 未实现"), None),
    ]);
    assert!(check_foundry_fuzz_classification(&value).is_empty());
}

#[test]
fn fuzz_counts_tamper_is_rejected() {
    let mut value = fuzz_value(vec![fuzz_case("s0", OUTCOME_OK, None, Some("sha256:report0"))]);
    value["counts"]["ok"] = serde_json::json!(2);
    let violations = check_foundry_fuzz_classification(&value);
    assert!(violations.iter().any(|v| v.message.contains("counts 与逐例重算不一致")), "{violations:?}");
}

#[test]
fn fuzz_ok_without_report_or_refusal_with_report_is_rejected() {
    let ok = fuzz_value(vec![fuzz_case("s0", OUTCOME_OK, None, None)]);
    assert!(check_foundry_fuzz_classification(&ok)
        .iter()
        .any(|v| v.message.contains("判 ok 必须附回收报告摘要")));
    let refusal = fuzz_value(vec![fuzz_case(
        "s0",
        OUTCOME_HONEST_REFUSAL,
        Some("moe 未实现"),
        Some("sha256:report0"),
    )]);
    assert!(check_foundry_fuzz_classification(&refusal)
        .iter()
        .any(|v| v.message.contains("不应有回收报告")));
}

fn identifiability_value(
    ambient_dim: u64,
    gauge_dim: u64,
    measured_rank: u64,
    status: &str,
) -> Value {
    serde_json::to_value(Identifiability {
        schema: SCHEMA_IDENTIFIABILITY.into(),
        spec_id: "known_spectrum".into(),
        spec_digest: "sha256:spec".into(),
        structures: vec![StructureCertificate {
            structure: "planted.spectrum".into(),
            kind: "matrix".into(),
            invariant: "spectrum".into(),
            symmetry: "orthogonal".into(),
            ambient_dim,
            gauge_dim,
            measured_rank,
            status: status.into(),
            rank_source: None,
            rank_tolerance: None,
        }],
    })
    .expect("identifiability serializes")
}

#[test]
fn balanced_identifiability_certificate_passes() {
    // 4×4 谱：N=16，g=12，r=4 ⇒ 4+12=16。
    let value = identifiability_value(16, 12, 4, STATUS_IDENTIFIABLE);
    assert!(check_foundry_identifiability(&value).is_empty());
}

#[test]
fn unbalanceable_identifiability_certificate_is_rejected() {
    // rank + gauge = 17 > 16：规范方向与测量方向不独立。
    let over = identifiability_value(16, 12, 5, STATUS_IDENTIFIABLE);
    assert!(check_foundry_identifiability(&over)
        .iter()
        .any(|v| v.message.contains("超过 ambient_dim")));

    // 4×4 只测顶奇异值：r=1，g=12 ⇒ 3 维测不到；声明 identifiable 是撒谎。
    let lying = identifiability_value(16, 12, 1, STATUS_IDENTIFIABLE);
    assert!(check_foundry_identifiability(&lying)
        .iter()
        .any(|v| v.message.contains("重算")));

    // 如实声明 gauge_only 则通过。
    let honest = identifiability_value(16, 12, 1, STATUS_GAUGE_ONLY);
    assert!(check_foundry_identifiability(&honest).is_empty());
}

#[test]
fn identifiability_schema_mismatch_is_rejected() {
    let mut value = identifiability_value(4, 2, 2, STATUS_IDENTIFIABLE);
    value["schema"] = serde_json::json!("atlas.identifiability/2");
    assert!(check_foundry_identifiability(&value)
        .iter()
        .any(|v| v.message.contains("schema")));
}

fn axis_twins_value(realized: bool) -> Value {
    serde_json::json!({
        "schema": atlas_foundry::SCHEMA_FOUNDRY_AXIS_TWINS,
        "generator": "foundry_fictional.py",
        "generator_version": "1",
        "spec_digest": "sha256:specs",
        "axes": ["norm_kind"],
        "input_ids": [1, 2, 3, 4],
        "pairs": [{
            "axis": "norm_kind",
            "left_spec": "fictional_0000",
            "right_spec": "fictional_0032",
            "left_value": "rmsnorm",
            "right_value": "layernorm",
            "left_fingerprint": "sha256:a",
            "right_fingerprint": if realized { "sha256:b" } else { "sha256:a" },
            "realized": realized,
        }],
    })
}

#[test]
fn realized_axis_twins_pass() {
    assert!(check_foundry_axis_realized(&axis_twins_value(true)).is_empty());
}

#[test]
fn unrealized_axis_twins_are_rejected() {
    let violations = check_foundry_axis_realized(&axis_twins_value(false));
    assert!(violations
        .iter()
        .any(|v| v.message.contains("unrealized")));
}

#[test]
fn lying_realized_flag_is_rejected() {
    let mut value = axis_twins_value(false);
    value["pairs"][0]["realized"] = serde_json::json!(true);
    assert!(check_foundry_axis_realized(&value)
        .iter()
        .any(|v| v.message.contains("重算")));
}

fn killrate_value() -> Value {
    serde_json::json!({
        "schema": atlas_foundry::SCHEMA_KILLRATE,
        "generator": "foundry_fictional.py",
        "generator_version": "1",
        "reports": {"math": "reports/math_validation.json"},
        "counts": {"checks": 2, "killed": 1, "vacuous": 1, "skipped": 0},
        "checks": [
            {
                "check": "math.exact_row",
                "family": "math",
                "verdict": "killed",
                "mutation": "把 recovered 行推出容差",
                "evidence": "[fail] lint:foundry.math_validation_sound",
            },
            {
                "check": "math.counts",
                "family": "math",
                "verdict": "vacuous",
                "mutation": "把 counts.recovered 加 1",
                "evidence": "[ok] lint:foundry.math_validation_sound",
            },
        ],
        "vacuous": ["math.counts"],
    })
}

#[test]
fn consistent_killrate_passes() {
    assert!(check_foundry_killrate_sound(&killrate_value()).is_empty());
}

#[test]
fn killrate_with_lying_counts_is_rejected() {
    let mut value = killrate_value();
    value["counts"]["killed"] = serde_json::json!(2);
    assert!(check_foundry_killrate_sound(&value)
        .iter()
        .any(|v| v.message.contains("counts.killed")));
}

#[test]
fn killrate_with_hidden_vacuous_check_is_rejected() {
    let mut value = killrate_value();
    value["vacuous"] = serde_json::json!([]);
    assert!(check_foundry_killrate_sound(&value)
        .iter()
        .any(|v| v.message.contains("vacuous 列表")));
}

fn calibration_case(case_id: &str, kind: &str, verdict: &str) -> CalibrationCase {
    CalibrationCase {
        case_id: case_id.into(),
        kind: kind.into(),
        judge_verdict: verdict.into(),
        rule_family: "math".into(),
        evidence: format!("sealed/{case_id}.json#judge"),
    }
}

fn calibration_value() -> Value {
    let req = CalibrationRequest {
        code_version: "check@abc123".into(),
        z: 1.96,
        sealed_set_digest: "sha256:sealed".into(),
        generator: "foundry.calibrate_judge".into(),
        generator_version: "1".into(),
        cases: vec![
            calibration_case("bad0", CASE_SHOULD_REJECT, VERDICT_REJECTED),
            calibration_case("bad1", CASE_SHOULD_REJECT, VERDICT_ACCEPTED),
            calibration_case("good0", CASE_SHOULD_ACCEPT, VERDICT_ACCEPTED),
        ],
    };
    serde_json::to_value(calibrate_judge(&req).expect("calibration produces")).expect("serializes")
}

#[test]
fn intact_calibration_passes() {
    assert!(check_foundry_judge_calibration_sound(&calibration_value()).is_empty());
}

#[test]
fn calibration_with_tampered_rate_is_rejected() {
    let mut value = calibration_value();
    value["false_accept"]["rate"] = serde_json::json!(0.0);
    assert!(check_foundry_judge_calibration_sound(&value)
        .iter()
        .any(|v| v.message.contains("复算")));
}

#[test]
fn calibration_with_tampered_ci_is_rejected() {
    let mut value = calibration_value();
    value["false_reject"]["ci_high"] = serde_json::json!(0.0);
    assert!(check_foundry_judge_calibration_sound(&value)
        .iter()
        .any(|v| v.message.contains("ci_high")));
}

fn substitution_value() -> Value {
    let row = SubstitutionRow {
        quantity: "head0_output_norm".into(),
        location: "layer0.head0".into(),
        truth_ref: Some("fixtures/truth.json#/rows/0".into()),
        tolerance_source: Some("spec#/meta/tolerances/zero_abs".into()),
        axis: Some("norm_kind".into()),
        axis_realized: Some(true),
        anchor_measured: Some(1.0),
        anchor_expected: Some(1.0),
        anchor_tolerance: Some(0.125),
        domain: Some("d_model<=64".into()),
        in_domain: true,
        verdict: STATUS_RECOVERED.into(),
        provenance: "measurement:session#artifacts/head0".into(),
    };
    let req = SubstitutionRequest {
        generator: "foundry.substitute".into(),
        generator_version: "1".into(),
        spec_digest: "sha256:spec".into(),
        anchor_digest: "sha256:anchor".into(),
        rows: vec![row],
    };
    serde_json::to_value(certify_substitution(&req).expect("certificate produces")).expect("serializes")
}

#[test]
fn intact_substitution_certificate_passes() {
    assert!(check_foundry_substitution_sound(&substitution_value()).is_empty());
}

#[test]
fn substitution_extrapolation_is_rejected() {
    let mut value = substitution_value();
    value["rows"][0]["in_domain"] = serde_json::json!(false);
    value["rows"][0]["verdict"] = serde_json::json!(STATUS_RECOVERED);
    assert!(check_foundry_substitution_sound(&value)
        .iter()
        .any(|v| v.message.contains("判据复算")));
}

#[test]
fn substitution_tampered_counts_are_rejected() {
    let mut value = substitution_value();
    value["counts"]["recovered"] = serde_json::json!(0);
    assert!(check_foundry_substitution_sound(&value)
        .iter()
        .any(|v| v.message.contains("counts 与逐行重算不一致")));
}

fn killrate_ledger(family: &str, checks: &[(&str, &str)]) -> Value {
    let rows: Vec<Value> = checks
        .iter()
        .map(|(check, verdict)| {
            serde_json::json!({
                "check": check,
                "family": family,
                "verdict": verdict,
                "mutation": format!("把 {check} 的判据输入推出域"),
                "evidence": if *verdict == "killed" { "[fail] lint:rule" } else { "[ok] lint:rule" },
            })
        })
        .collect();
    let vacuous: Vec<&str> = checks
        .iter()
        .filter(|(_, verdict)| *verdict == "vacuous")
        .map(|(check, _)| *check)
        .collect();
    let killed = checks.iter().filter(|(_, verdict)| *verdict == "killed").count();
    let mut sources = serde_json::Map::new();
    sources.insert(
        family.to_string(),
        Value::String(format!("reports/{family}.json")),
    );
    serde_json::json!({
        "schema": atlas_foundry::SCHEMA_KILLRATE,
        "generator": "foundry_fictional.py",
        "generator_version": "1",
        "reports": Value::Object(sources),
        "counts": {"checks": checks.len(), "killed": killed, "vacuous": vacuous.len(), "skipped": 0},
        "checks": rows,
        "vacuous": vacuous,
    })
}

/// 全族被杀掉的手算汇总（独立 oracle：计数与判定逐条手数，不取自生产者）。
fn summary_all_killed() -> Value {
    serde_json::json!({
        "schema": atlas_foundry::SCHEMA_KILLRATE_SUMMARY,
        "provenance": "check 级手算夹具",
        "declared_families": ["math", "declare"],
        "families": [
            {"family": "math", "checks": 1, "killed": 1, "vacuous": 0, "skipped": 0,
             "vacuous_pointers": [], "reports": ["reports/math.json"]},
            {"family": "declare", "checks": 1, "killed": 1, "vacuous": 0, "skipped": 0,
             "vacuous_pointers": [], "reports": ["reports/declare.json"]}
        ],
        "uncovered_families": [],
        "all_vacuous_zero": true,
        "counts": {"families": 2, "reports": 2, "checks": 2, "killed": 2, "vacuous": 0, "skipped": 0},
        "request": {
            "schema": atlas_foundry::SCHEMA_KILLRATE_SUMMARY_REQUEST,
            "reports": [
                killrate_ledger("math", &[("math.exact_row", "killed")]),
                killrate_ledger("declare", &[("declare.faces", "killed")])
            ],
            "declared_families": ["math", "declare"],
            "provenance": "check 级手算夹具"
        }
    })
}

/// 一族空转的手算汇总：all_vacuous_zero 必须为 false。
fn summary_with_vacuous() -> Value {
    serde_json::json!({
        "schema": atlas_foundry::SCHEMA_KILLRATE_SUMMARY,
        "provenance": "check 级手算夹具",
        "declared_families": ["math", "declare"],
        "families": [
            {"family": "math", "checks": 2, "killed": 1, "vacuous": 1, "skipped": 0,
             "vacuous_pointers": ["math.counts"], "reports": ["reports/math.json"]},
            {"family": "declare", "checks": 1, "killed": 1, "vacuous": 0, "skipped": 0,
             "vacuous_pointers": [], "reports": ["reports/declare.json"]}
        ],
        "uncovered_families": [],
        "all_vacuous_zero": false,
        "counts": {"families": 2, "reports": 2, "checks": 3, "killed": 2, "vacuous": 1, "skipped": 0},
        "request": {
            "schema": atlas_foundry::SCHEMA_KILLRATE_SUMMARY_REQUEST,
            "reports": [
                killrate_ledger("math", &[("math.exact_row", "killed"), ("math.counts", "vacuous")]),
                killrate_ledger("declare", &[("declare.faces", "killed")])
            ],
            "declared_families": ["math", "declare"],
            "provenance": "check 级手算夹具"
        }
    })
}

#[test]
fn consistent_killrate_summary_passes() {
    assert!(check_foundry_killrate_summary_sound(&summary_all_killed()).is_empty());
    assert!(check_foundry_killrate_summary_sound(&summary_with_vacuous()).is_empty());
}

#[test]
fn summary_with_lying_family_count_is_rejected() {
    let mut value = summary_all_killed();
    value["families"][0]["killed"] = serde_json::json!(2);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("family[math].killed")));
}

#[test]
fn summary_with_hidden_vacuous_pointer_is_rejected() {
    let mut value = summary_with_vacuous();
    value["families"][0]["vacuous_pointers"] = serde_json::json!([]);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("vacuous_pointers")));
}

#[test]
fn summary_claiming_all_vacuous_zero_while_a_check_survives_is_rejected() {
    let mut value = summary_with_vacuous();
    value["all_vacuous_zero"] = serde_json::json!(true);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("all_vacuous_zero")));
}

#[test]
fn summary_with_lying_totals_is_rejected() {
    let mut value = summary_with_vacuous();
    value["counts"]["vacuous"] = serde_json::json!(0);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("counts.vacuous")));
}

#[test]
fn declared_family_without_a_ledger_is_named_not_passed() {
    let mut value = summary_all_killed();
    value["declared_families"] = serde_json::json!(["math", "declare", "emergent"]);
    value["request"]["declared_families"] = serde_json::json!(["math", "declare", "emergent"]);
    value["uncovered_families"] = serde_json::json!(["emergent"]);
    value["all_vacuous_zero"] = serde_json::json!(false);
    assert!(check_foundry_killrate_summary_sound(&value).is_empty());

    let mut hidden = value.clone();
    hidden["uncovered_families"] = serde_json::json!([]);
    assert!(check_foundry_killrate_summary_sound(&hidden)
        .iter()
        .any(|v| v.message.contains("uncovered_families")));

    let mut green = value;
    green["all_vacuous_zero"] = serde_json::json!(true);
    assert!(check_foundry_killrate_summary_sound(&green)
        .iter()
        .any(|v| v.message.contains("all_vacuous_zero")));
}

#[test]
fn summary_with_empty_declared_families_is_rejected() {
    let mut value = summary_all_killed();
    value["declared_families"] = serde_json::json!([]);
    value["request"]["declared_families"] = serde_json::json!([]);
    value["families"] = serde_json::json!([]);
    value["counts"] = serde_json::json!({"families": 0, "reports": 2, "checks": 0,
                                        "killed": 0, "vacuous": 0, "skipped": 0});
    value["all_vacuous_zero"] = serde_json::json!(false);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("declared_families 为空")));
}

#[test]
fn summary_with_duplicate_declared_family_is_rejected() {
    let mut value = summary_all_killed();
    value["declared_families"] = serde_json::json!(["math", "math"]);
    value["request"]["declared_families"] = serde_json::json!(["math", "math"]);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("重复声明族")));
}

#[test]
fn summary_with_a_lying_embedded_ledger_is_rejected() {
    let mut value = summary_all_killed();
    value["request"]["reports"][0]["counts"]["killed"] = serde_json::json!(2);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("request.reports[0]")));
}

#[test]
fn summary_with_reordered_families_is_rejected() {
    let mut value = summary_all_killed();
    let families = value["families"].as_array().unwrap().clone();
    value["families"] = serde_json::json!([families[1], families[0]]);
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("族名单")));
}

#[test]
fn summary_with_mismatched_provenance_is_rejected() {
    let mut value = summary_all_killed();
    value["provenance"] = serde_json::json!("别处的出处");
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("provenance")));
}

#[test]
fn summary_with_wrong_schema_is_rejected() {
    let mut value = summary_all_killed();
    value["schema"] = serde_json::json!("atlas.foundry_killrate/1");
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("schema")));
}

#[test]
fn unparseable_killrate_summary_is_rejected() {
    let value = serde_json::json!({"schema": atlas_foundry::SCHEMA_KILLRATE_SUMMARY});
    assert!(check_foundry_killrate_summary_sound(&value)
        .iter()
        .any(|v| v.message.contains("无法按 atlas.foundry_killrate_summary/1 解析")));
}
