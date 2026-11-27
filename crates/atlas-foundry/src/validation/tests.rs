//! 验证报告判定核测试：行状态与容差必须自洽，计数必须等于行统计。

use super::*;

fn row(status: &str, measured: f64, reference: f64, tolerance: f64) -> ValidationRow {
    ValidationRow {
        quantity: "q".into(),
        location: "fictional_0000".into(),
        measured: Some(Reading::Number(measured)),
        reference: Some(Reading::Number(reference)),
        tolerance: Some(tolerance),
        tolerance_source: Some("fictional_0000#/meta/tolerances/spectrum_abs".into()),
        comparison: "exact".into(),
        status: status.into(),
        reason: None,
        provenance: serde_json::json!({"spec_digest": "sha256:spec"}),
    }
}

fn counts(rows: &[ValidationRow]) -> ValidationCounts {
    let mut counts = ValidationCounts {
        models: 1,
        rows: rows.len() as u64,
        ..Default::default()
    };
    for row in rows {
        match row.status.as_str() {
            "recovered" => counts.recovered += 1,
            "mismatch" => counts.mismatch += 1,
            "undetermined" => counts.undetermined += 1,
            "needs_backend" => counts.needs_backend += 1,
            _ => {}
        }
    }
    counts
}

fn report(rows: Vec<ValidationRow>) -> ValidationReport {
    ValidationReport {
        schema: SCHEMA_MATH_VALIDATION.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        counts: counts(&rows),
        rows,
    }
}

#[test]
fn at_least_accepts_extra_matches() {
    let mut value = report(vec![row("recovered", 15.0, 3.0, 0.0)]);
    value.rows[0].comparison = "at_least".into();
    assert!(validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
    value.rows[0].measured = Some(Reading::Number(2.0));
    assert!(!validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
}

#[test]
fn identity_compares_text() {
    let mut value = report(vec![row("recovered", 0.0, 0.0, 0.0)]);
    value.rows[0].comparison = "identity".into();
    value.rows[0].measured = Some(Reading::Text("answerable".into()));
    value.rows[0].reference = Some(Reading::Text("answerable".into()));
    assert!(validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
    value.rows[0].reference = Some(Reading::Text("partial".into()));
    assert!(!validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
}

#[test]
fn consistent_report_passes() {
    let value = report(vec![
        row("recovered", 1.0 + 1e-9, 1.0, 1e-6),
        row("mismatch", 1.0, 2.0, 1e-6),
    ]);
    assert!(validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
}

#[test]
fn recovered_outside_tolerance_is_rejected() {
    let value = report(vec![row("recovered", 1.0, 2.0, 1e-6)]);
    let messages = validation_report_violations(SCHEMA_MATH_VALIDATION, &value).join("\n");
    assert!(messages.contains("recovered"), "{messages}");
}

#[test]
fn mismatch_inside_tolerance_is_rejected() {
    let value = report(vec![row("mismatch", 1.0, 1.0, 1e-6)]);
    let messages = validation_report_violations(SCHEMA_MATH_VALIDATION, &value).join("\n");
    assert!(messages.contains("mismatch"), "{messages}");
}

#[test]
fn counts_must_equal_row_tallies() {
    let mut value = report(vec![row("recovered", 1.0, 1.0, 1e-6)]);
    value.counts.recovered = 5;
    let messages = validation_report_violations(SCHEMA_MATH_VALIDATION, &value).join("\n");
    assert!(messages.contains("counts.recovered"), "{messages}");
}

#[test]
fn undetermined_needs_a_reason() {
    let mut value = report(vec![row("undetermined", 0.0, 0.0, 1e-6)]);
    let messages = validation_report_violations(SCHEMA_MATH_VALIDATION, &value).join("\n");
    assert!(messages.contains("reason"), "{messages}");
    value.rows[0].reason = Some("no reference".into());
    assert!(validation_report_violations(SCHEMA_MATH_VALIDATION, &value).is_empty());
}

#[test]
fn missing_spec_digest_is_rejected() {
    let mut value = report(vec![row("recovered", 1.0, 1.0, 1e-6)]);
    value.rows[0].provenance = serde_json::json!({});
    let messages = validation_report_violations(SCHEMA_MATH_VALIDATION, &value).join("\n");
    assert!(messages.contains("spec_digest"), "{messages}");
}

#[test]
fn schema_mismatch_is_rejected() {
    let value = report(vec![row("recovered", 1.0, 1.0, 1e-6)]);
    let messages = validation_report_violations(SCHEMA_DECLARE_VALIDATION, &value).join("\n");
    assert!(messages.contains("schema"), "{messages}");
}

#[test]
fn emergent_target_without_chain_is_rejected() {
    let value = EmergentValidationReport {
        schema: SCHEMA_EMERGENT_VALIDATION.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        targets: vec![EmergentTarget {
            target: "atlas.uncertainty_explanation/1".into(),
            chain: vec![],
            counts: counts(&[row("recovered", 1.0, 1.0, 1e-6)]),
            rows: vec![row("recovered", 1.0, 1.0, 1e-6)],
        }],
    };
    let messages = emergent_violations(&value).join("\n");
    assert!(messages.contains("chain"), "{messages}");
}

fn cast_result(spec_id: &str, verdict: &str) -> CastResult {
    CastResult {
        spec_id: spec_id.into(),
        verdict: verdict.into(),
        config_mismatches: vec![],
        artifact_dir: format!("artifacts/{spec_id}"),
        artifact_digest: "sha256:artifact".into(),
        model_generator_version: "2".into(),
        realized_axes: serde_json::json!({"norm_kind": "rmsnorm"}),
    }
}

#[test]
fn cast_report_with_consistent_counts_passes() {
    let value = CastReport {
        schema: SCHEMA_CAST_REPORT.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        counts: CastCounts { attempted: 2, cast: 2, honest_refusal: 0, failure: 0 },
        results: vec![cast_result("a", "cast"), cast_result("b", "cast")],
    };
    assert!(cast_violations(&value).is_empty());
}

#[test]
fn cast_with_config_mismatch_is_rejected() {
    let mut result = cast_result("a", "cast");
    result.config_mismatches = vec!["config.num_hidden_layers=2 与声明 1 不一致".into()];
    let value = CastReport {
        schema: SCHEMA_CAST_REPORT.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        counts: CastCounts { attempted: 1, cast: 1, honest_refusal: 0, failure: 0 },
        results: vec![result],
    };
    assert!(cast_violations(&value)
        .iter()
        .any(|message| message.contains("config_mismatches")));
}

#[test]
fn cast_without_realized_axes_is_rejected() {
    let mut result = cast_result("a", "cast");
    result.realized_axes = serde_json::json!({});
    let value = CastReport {
        schema: SCHEMA_CAST_REPORT.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        counts: CastCounts { attempted: 1, cast: 1, honest_refusal: 0, failure: 0 },
        results: vec![result],
    };
    assert!(cast_violations(&value)
        .iter()
        .any(|message| message.contains("realized_axes")));
}

fn killrate(verdicts: &[&str]) -> KillrateReport {
    let checks: Vec<KillrateCheck> = verdicts
        .iter()
        .enumerate()
        .map(|(index, verdict)| KillrateCheck {
            check: format!("family{index}.mutation"),
            family: "family".into(),
            verdict: (*verdict).into(),
            mutation: Some(format!("mutation-{index}")),
            detail: Some("fixture".into()),
            evidence: Some("[fail] lint:example".into()),
        })
        .collect();
    let mut counts = KillrateCounts {
        checks: checks.len() as u64,
        ..Default::default()
    };
    let mut vacuous = Vec::new();
    for check in &checks {
        match check.verdict.as_str() {
            "killed" => counts.killed += 1,
            "vacuous" => {
                counts.vacuous += 1;
                vacuous.push(check.check.clone());
            }
            "skipped" => counts.skipped += 1,
            _ => {}
        }
    }
    KillrateReport {
        schema: SCHEMA_KILLRATE.into(),
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        reports: BTreeMap::new(),
        counts,
        checks,
        vacuous,
    }
}

#[test]
fn killrate_with_matching_counts_passes() {
    assert!(killrate_violations(&killrate(&["killed", "killed", "skipped"])).is_empty());
}

#[test]
fn killrate_counts_must_match_verdicts() {
    let mut value = killrate(&["killed", "vacuous"]);
    value.counts.killed = 2;
    assert!(killrate_violations(&value)
        .iter()
        .any(|message| message.contains("counts.killed")));
}

#[test]
fn killrate_vacuous_list_must_be_exact() {
    let value = killrate(&["killed", "vacuous"]);
    let mut value = value;
    value.vacuous.clear();
    assert!(killrate_violations(&value)
        .iter()
        .any(|message| message.contains("vacuous 列表")));
}

#[test]
fn empty_killrate_is_rejected() {
    let value = killrate(&[]);
    assert!(killrate_violations(&value)
        .iter()
        .any(|message| message.contains("checks 为空")));
}

// ---- measure_killrate 生产者：数据驱动变异注入（核不硬编码变异）----

fn math_report_value() -> Value {
    serde_json::to_value(report(vec![row("recovered", 1.0, 1.0, 1e-6)])).unwrap()
}

fn killrate_request(mutations: Vec<KillrateMutation>) -> KillrateRequest {
    KillrateRequest {
        schema: SCHEMA_KILLRATE_REQUEST.into(),
        report: math_report_value(),
        report_id: "fictional_0000/math_validation.json".into(),
        mutations,
        generator: "foundry_fictional.py".into(),
        generator_version: "1".into(),
        provenance: "sha256:spec".into(),
    }
}

fn math_mutation(check: &str, pointer: &str, replacement: Value) -> KillrateMutation {
    KillrateMutation {
        check: check.into(),
        family: "math".into(),
        pointer: pointer.into(),
        replacement,
        mutation: format!("inject at {pointer}"),
    }
}

#[test]
fn measure_killrate_kills_tolerance_break() {
    let req = killrate_request(vec![math_mutation(
        "math.measured_off",
        "/rows/0/measured",
        serde_json::json!(99.0),
    )]);
    let report = measure_killrate(req).unwrap();
    assert_eq!(report.counts.killed, 1);
    assert_eq!(report.counts.vacuous, 0);
    assert!(report.vacuous.is_empty());
    let evidence = report.checks[0].evidence.as_deref().unwrap_or("");
    assert!(evidence.contains("recovered"), "{evidence}");
    assert!(killrate_violations(&report).is_empty());
}

#[test]
fn measure_killrate_flags_vacuous_label_change() {
    let req = killrate_request(vec![math_mutation(
        "math.quantity_rename",
        "/rows/0/quantity",
        serde_json::json!("q2"),
    )]);
    let report = measure_killrate(req).unwrap();
    assert_eq!(report.counts.vacuous, 1);
    assert_eq!(report.counts.killed, 0);
    assert_eq!(report.vacuous, vec!["math.quantity_rename".to_string()]);
    assert!(report.checks[0].mutation.is_some());
    assert!(killrate_violations(&report).is_empty());
}

#[test]
fn measure_killrate_skips_absent_pointer() {
    let req = killrate_request(vec![math_mutation(
        "math.absent",
        "/rows/0/nonexistent",
        serde_json::json!(1.0),
    )]);
    let report = measure_killrate(req).unwrap();
    assert_eq!(report.counts.skipped, 1);
    assert!(report.checks[0].detail.is_some());
    assert!(killrate_violations(&report).is_empty());
}

#[test]
fn measure_killrate_kills_parse_failure() {
    let req = killrate_request(vec![math_mutation(
        "math.measured_type",
        "/rows/0/measured",
        serde_json::json!({"not": "a reading"}),
    )]);
    let report = measure_killrate(req).unwrap();
    assert_eq!(report.counts.killed, 1);
    let evidence = report.checks[0].evidence.as_deref().unwrap_or("");
    assert!(evidence.contains("解析失败"), "{evidence}");
}

#[test]
fn measure_killrate_math_family_nonvacuous() {
    // vacuous=0 夹具：math 族对容差破坏变异确有杀伤力，不是空转。
    let req = killrate_request(vec![math_mutation(
        "math.measured_off",
        "/rows/0/measured",
        serde_json::json!(99.0),
    )]);
    let report = measure_killrate(req).unwrap();
    assert!(report.vacuous.is_empty(), "math 族不应空转：{:?}", report.vacuous);
    assert_eq!(report.counts.vacuous, 0);
    assert!(report.counts.killed >= 1);
}

#[test]
fn measure_killrate_aggregates_mixed_verdicts() {
    let req = killrate_request(vec![
        math_mutation("math.measured_off", "/rows/0/measured", serde_json::json!(99.0)),
        math_mutation("math.quantity_rename", "/rows/0/quantity", serde_json::json!("q2")),
        math_mutation("math.absent", "/rows/0/nonexistent", serde_json::json!(1.0)),
    ]);
    let report = measure_killrate(req).unwrap();
    assert_eq!(report.counts.checks, 3);
    assert_eq!(report.counts.killed, 1);
    assert_eq!(report.counts.vacuous, 1);
    assert_eq!(report.counts.skipped, 1);
    assert_eq!(
        report.reports.get("math").map(String::as_str),
        Some("fictional_0000/math_validation.json")
    );
    assert!(killrate_violations(&report).is_empty());
}

#[test]
fn measure_killrate_rejects_empty_mutations() {
    let err = measure_killrate(killrate_request(vec![])).unwrap_err();
    assert!(err.contains("mutations 为空"), "{err}");
}

#[test]
fn measure_killrate_rejects_duplicate_check() {
    let req = killrate_request(vec![
        math_mutation("math.dup", "/rows/0/measured", serde_json::json!(99.0)),
        math_mutation("math.dup", "/rows/0/quantity", serde_json::json!("q2")),
    ]);
    let err = measure_killrate(req).unwrap_err();
    assert!(err.contains("重复"), "{err}");
}

#[test]
fn measure_killrate_rejects_family_mismatch() {
    let mut mutation =
        math_mutation("math.wrong_family", "/rows/0/measured", serde_json::json!(99.0));
    mutation.family = "declare".into();
    let err = measure_killrate(killrate_request(vec![mutation])).unwrap_err();
    assert!(err.contains("不一致"), "{err}");
}

#[test]
fn measure_killrate_rejects_unknown_report_schema() {
    let mut req = killrate_request(vec![math_mutation(
        "math.x",
        "/rows/0/measured",
        serde_json::json!(99.0),
    )]);
    req.report = serde_json::json!({"schema": "atlas.not_a_foundry_family/1"});
    let err = measure_killrate(req).unwrap_err();
    assert!(err.contains("不是可测杀伤率"), "{err}");
}

#[test]
fn measure_killrate_rejects_wrong_request_schema() {
    let mut req = killrate_request(vec![math_mutation(
        "math.x",
        "/rows/0/measured",
        serde_json::json!(99.0),
    )]);
    req.schema = "atlas.wrong/1".into();
    let err = measure_killrate(req).unwrap_err();
    assert!(err.contains("request schema"), "{err}");
}

#[test]
fn measure_killrate_rejects_empty_pointer() {
    let req = killrate_request(vec![math_mutation(
        "math.empty_pointer",
        "",
        serde_json::json!(99.0),
    )]);
    let err = measure_killrate(req).unwrap_err();
    assert!(err.contains("pointer 不能为空"), "{err}");
}
