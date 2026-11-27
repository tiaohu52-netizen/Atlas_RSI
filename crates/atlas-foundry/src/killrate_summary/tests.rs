//! 逐族汇总核测试：干净汇总 / 空转点名 / 缺报告点名 / 篡改必违例 / 空声明不得假绿。
//!
//! 全部离线确定性：台账由本文件的构造器现算，计数与 vacuous 列表逐条派生，
//! 不手填；负例只坏一处，断言违例消息点名了被坏的字段。

use super::*;
use crate::{KillrateCheck, KillrateCounts, SCHEMA_KILLRATE, SCHEMA_KILLRATE_REQUEST};

/// 一份自洽台账：`verdicts` 是 (检查名后缀, verdict) 列表。
fn report(family: &str, verdicts: &[(&str, &str)]) -> KillrateReport {
    report_with_source(family, &format!("reports/{family}.json"), verdicts)
}

/// 指定报告来源标识的台账（同族多份报告时用）。
fn report_with_source(family: &str, source: &str, verdicts: &[(&str, &str)]) -> KillrateReport {
    let mut counts = KillrateCounts {
        checks: verdicts.len() as u64,
        ..Default::default()
    };
    let mut checks = Vec::new();
    let mut vacuous = Vec::new();
    for (name, verdict) in verdicts {
        let check = format!("{family}.{name}");
        match *verdict {
            "killed" => counts.killed += 1,
            "vacuous" => {
                counts.vacuous += 1;
                vacuous.push(check.clone());
            }
            "skipped" => counts.skipped += 1,
            _ => panic!("测试构造器只认三种 verdict"),
        }
        checks.push(KillrateCheck {
            check,
            family: family.into(),
            verdict: (*verdict).into(),
            mutation: Some(format!("inject {name}")),
            detail: Some("fixture".into()),
            evidence: Some("[fail] lint:example".into()),
        });
    }
    let mut reports = BTreeMap::new();
    reports.insert(family.to_string(), source.to_string());
    KillrateReport {
        schema: SCHEMA_KILLRATE.into(),
        generator: "foundry.measure_killrate".into(),
        generator_version: "1".into(),
        reports,
        counts,
        checks,
        vacuous,
    }
}

fn request(reports: Vec<KillrateReport>, declared: &[&str]) -> KillrateSummaryRequest {
    KillrateSummaryRequest {
        schema: SCHEMA_KILLRATE_SUMMARY_REQUEST.into(),
        reports,
        declared_families: declared.iter().map(|name| name.to_string()).collect(),
        provenance: "fixtures/killrate#p4".into(),
    }
}

fn clean() -> KillrateSummary {
    summarize_killrate(request(
        vec![
            report("math", &[("measured_off", "killed"), ("counts", "killed")]),
            report("declare", &[("status_lie", "killed")]),
        ],
        &["math", "declare"],
    ))
    .expect("干净台账应能汇总")
}

#[test]
fn clean_summary_reports_zero_vacuous_for_every_declared_family() {
    let summary = clean();
    assert!(summary.all_vacuous_zero);
    assert!(summary.uncovered_families.is_empty());
    assert_eq!(summary.families.len(), 2);
    assert_eq!(summary.counts.families, 2);
    assert_eq!(summary.counts.reports, 2);
    assert_eq!(summary.counts.checks, 3);
    assert_eq!(summary.counts.killed, 3);
    assert_eq!(summary.counts.vacuous, 0);
    assert_eq!(summary.counts.skipped, 0);
    for family in &summary.families {
        assert_eq!(family.vacuous, 0);
        assert!(family.vacuous_pointers.is_empty());
        assert_eq!(family.checks, family.killed + family.vacuous + family.skipped);
        assert_eq!(family.reports, vec![format!("reports/{}.json", family.family)]);
    }
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn vacuous_family_is_named_and_blocks_the_verdict() {
    let summary = summarize_killrate(request(
        vec![
            report("math", &[("measured_off", "killed")]),
            report("declare", &[("status_lie", "killed"), ("quantity_rename", "vacuous")]),
        ],
        &["math", "declare"],
    ))
    .expect("空转台账仍是自洽台账，应能汇总");
    assert!(!summary.all_vacuous_zero, "有一族空转就不算全族有杀伤力");
    let declare = summary
        .families
        .iter()
        .find(|family| family.family == "declare")
        .expect("declare 族应在汇总里");
    assert_eq!(declare.vacuous, 1);
    assert_eq!(declare.vacuous_pointers, vec!["declare.quantity_rename".to_string()]);
    assert_eq!(summary.counts.vacuous, 1);
    assert!(summary.uncovered_families.is_empty());
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn declared_family_without_a_report_is_uncovered_and_not_green() {
    let summary = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &["math", "declare", "emergent"],
    ))
    .expect("缺报告不是错误输入，是必须点名的缺口");
    assert!(!summary.all_vacuous_zero, "缺报告不得算通过");
    assert_eq!(summary.uncovered_families, vec!["declare".to_string(), "emergent".to_string()]);
    assert_eq!(summary.families.len(), 1);
    assert_eq!(summary.counts.families, 1);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn no_reports_names_every_declared_family() {
    let summary = summarize_killrate(request(vec![], &["math", "cast"]))
        .expect("零台账应产出全缺口的汇总，而不是假绿");
    assert!(!summary.all_vacuous_zero);
    assert!(summary.families.is_empty());
    assert_eq!(summary.uncovered_families, vec!["math".to_string(), "cast".to_string()]);
    assert_eq!(summary.counts.reports, 0);
    assert_eq!(summary.counts.checks, 0);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn tampered_total_counts_are_rejected() {
    let mut summary = clean();
    summary.counts.killed += 1;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("counts.killed")),
        "{violations:?}"
    );
}

#[test]
fn tampered_family_counts_are_rejected() {
    let mut summary = clean();
    summary.families[0].killed += 1;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("family[math].killed")),
        "{violations:?}"
    );
}

#[test]
fn family_checks_must_equal_the_verdict_sum() {
    let mut summary = clean();
    summary.families[0].checks += 1;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("checks=")),
        "{violations:?}"
    );
}

#[test]
fn hidden_vacuous_pointer_is_rejected() {
    let mut summary = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed"), ("quantity_rename", "vacuous")])],
        &["math"],
    ))
    .expect("汇总应产出");
    summary.families[0].vacuous_pointers.clear();
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("vacuous_pointers")),
        "{violations:?}"
    );
}

#[test]
fn hidden_uncovered_family_is_rejected() {
    let mut summary = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &["math", "declare"],
    ))
    .expect("汇总应产出");
    summary.uncovered_families.clear();
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("uncovered_families")),
        "{violations:?}"
    );
}

#[test]
fn flipped_verdict_is_rejected() {
    let mut summary = summarize_killrate(request(
        vec![report("math", &[("quantity_rename", "vacuous")])],
        &["math"],
    ))
    .expect("汇总应产出");
    assert!(!summary.all_vacuous_zero);
    summary.all_vacuous_zero = true;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("all_vacuous_zero=true")),
        "{violations:?}"
    );
}

#[test]
fn verdict_cannot_be_green_while_a_family_is_uncovered() {
    let mut summary = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &["math", "declare"],
    ))
    .expect("汇总应产出");
    summary.all_vacuous_zero = true;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("all_vacuous_zero=true")),
        "{violations:?}"
    );
}

#[test]
fn tampered_embedded_report_is_recomputed_and_rejected() {
    let mut summary = clean();
    summary.request.reports[0].counts.killed += 1;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("request.reports[0]")),
        "{violations:?}"
    );
}

#[test]
fn tampered_embedded_verdict_changes_the_recomputed_tally() {
    let mut summary = clean();
    summary.request.reports[0].checks[0].verdict = "vacuous".into();
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("family[math].vacuous")),
        "{violations:?}"
    );
    assert!(
        violations.iter().any(|message| message.contains("all_vacuous_zero")),
        "{violations:?}"
    );
}

#[test]
fn unsound_input_report_is_refused_not_repaired() {
    let mut lying = report("math", &[("measured_off", "killed")]);
    lying.counts.killed = 5;
    let error = summarize_killrate(request(vec![lying], &["math"])).unwrap_err();
    assert!(error.contains("reports[0]"), "{error}");
    assert!(error.contains("counts.killed"), "{error}");
}

#[test]
fn empty_declared_families_is_refused_by_the_producer() {
    let error = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &[],
    ))
    .unwrap_err();
    assert!(error.contains("declared_families 为空"), "{error}");
}

#[test]
fn empty_declared_families_cannot_claim_a_green_verdict() {
    // 手搓产物：没有声明族却自称全族 vacuous=0 —— 必须双重违例，不得假绿。
    let mut summary = build_summary(request(
        vec![report("math", &[("measured_off", "killed")])],
        &[],
    ));
    assert!(!summary.all_vacuous_zero, "空声明不得复算成 true");
    summary.all_vacuous_zero = true;
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("declared_families 为空")),
        "{violations:?}"
    );
    assert!(
        violations.iter().any(|message| message.contains("all_vacuous_zero=true")),
        "{violations:?}"
    );
}

#[test]
fn duplicate_declared_family_is_refused() {
    let error = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &["math", "math"],
    ))
    .unwrap_err();
    assert!(error.contains("重复声明族"), "{error}");
}

#[test]
fn blank_declared_family_is_refused() {
    let error = summarize_killrate(request(
        vec![report("math", &[("measured_off", "killed")])],
        &["math", "  "],
    ))
    .unwrap_err();
    assert!(error.contains("空族名"), "{error}");
}

#[test]
fn wrong_request_schema_is_refused() {
    let mut req = request(vec![report("math", &[("measured_off", "killed")])], &["math"]);
    req.schema = SCHEMA_KILLRATE_REQUEST.into();
    let error = summarize_killrate(req).unwrap_err();
    assert!(error.contains("request schema"), "{error}");
}

#[test]
fn empty_provenance_is_refused() {
    let mut req = request(vec![report("math", &[("measured_off", "killed")])], &["math"]);
    req.provenance = " ".into();
    let error = summarize_killrate(req).unwrap_err();
    assert!(error.contains("provenance"), "{error}");
}

#[test]
fn provenance_must_match_the_embedded_request() {
    let mut summary = clean();
    summary.provenance = "somewhere-else".into();
    let violations = killrate_summary_violations(&summary);
    assert!(
        violations.iter().any(|message| message.contains("provenance")),
        "{violations:?}"
    );
}

#[test]
fn skipped_only_family_has_zero_vacuous_but_no_kill() {
    // 口径钉子：skipped 是夹具不适用，不是规则空转；三计数都摊开，
    // 调用方看 killed=0 自己判杀伤力，核不替它把 skipped 算成 vacuous。
    let summary = summarize_killrate(request(
        vec![report("cast", &[("absent_pointer", "skipped")])],
        &["cast"],
    ))
    .expect("汇总应产出");
    let cast = &summary.families[0];
    assert_eq!(cast.checks, 1);
    assert_eq!(cast.killed, 0);
    assert_eq!(cast.vacuous, 0);
    assert_eq!(cast.skipped, 1);
    assert!(summary.all_vacuous_zero);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn family_order_follows_the_declaration() {
    let summary = summarize_killrate(request(
        vec![
            report("math", &[("measured_off", "killed")]),
            report("declare", &[("status_lie", "killed")]),
        ],
        &["declare", "math"],
    ))
    .expect("汇总应产出");
    let names: Vec<&str> = summary.families.iter().map(|family| family.family.as_str()).collect();
    assert_eq!(names, vec!["declare", "math"]);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn undeclared_family_is_out_of_scope() {
    let summary = summarize_killrate(request(
        vec![
            report("math", &[("measured_off", "killed")]),
            report("graph", &[("unit_lie", "vacuous")]),
        ],
        &["math"],
    ))
    .expect("汇总应产出");
    assert_eq!(summary.families.len(), 1);
    assert_eq!(summary.families[0].family, "math");
    assert!(summary.uncovered_families.is_empty());
    assert_eq!(summary.counts.checks, 1, "未声明族的变体不计入本轮守恒账");
    assert!(summary.all_vacuous_zero);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn multiple_reports_of_one_family_aggregate_sources_and_vacuous() {
    let summary = summarize_killrate(request(
        vec![
            report_with_source(
                "math",
                "reports/math_b.json",
                &[("counts", "vacuous"), ("absent", "skipped")],
            ),
            report_with_source(
                "math",
                "reports/math_a.json",
                &[("measured_off", "killed"), ("quantity_rename", "vacuous")],
            ),
        ],
        &["math"],
    ))
    .expect("汇总应产出");
    let math = &summary.families[0];
    assert_eq!(math.checks, 4);
    assert_eq!(math.killed, 1);
    assert_eq!(math.vacuous, 2);
    assert_eq!(math.skipped, 1);
    assert_eq!(
        math.vacuous_pointers,
        vec!["math.counts".to_string(), "math.quantity_rename".to_string()]
    );
    assert_eq!(
        math.reports,
        vec!["reports/math_a.json".to_string(), "reports/math_b.json".to_string()]
    );
    assert_eq!(summary.counts.reports, 2);
    assert!(!summary.all_vacuous_zero);
    assert!(killrate_summary_violations(&summary).is_empty());
}

#[test]
fn family_with_only_a_source_and_no_checks_is_uncovered() {
    // 台账里只挂了族名来源、却没有任何变体：0 个变体不构成证据，不得假绿。
    let mut empty = report("math", &[("measured_off", "killed")]);
    empty.checks.clear();
    empty.counts = KillrateCounts::default();
    empty.vacuous.clear();
    let error = summarize_killrate(request(vec![empty], &["math"])).unwrap_err();
    assert!(error.contains("checks 为空"), "{error}");

    let mut summary = build_summary(request(
        vec![report_with_source("math", "reports/math.json", &[])],
        &["math"],
    ));
    // 绕过生产者的手搓产物：族只有来源没有检查 ⇒ 必须点名缺报告。
    assert_eq!(summary.uncovered_families, vec!["math".to_string()]);
    assert!(!summary.all_vacuous_zero);
    summary.all_vacuous_zero = true;
    assert!(!killrate_summary_violations(&summary).is_empty());
}

#[test]
fn summary_round_trips_through_json() {
    let summary = clean();
    let value = serde_json::to_value(&summary).expect("汇总应能序列化");
    assert_eq!(value["schema"], serde_json::json!(SCHEMA_KILLRATE_SUMMARY));
    let back: KillrateSummary = serde_json::from_value(value).expect("汇总应能反序列化");
    assert_eq!(back, summary);
    assert!(killrate_summary_violations(&back).is_empty());
}

#[test]
fn summary_ids_are_new_and_do_not_reuse_the_single_report_ids() {
    assert_ne!(SCHEMA_KILLRATE_SUMMARY, SCHEMA_KILLRATE);
    assert_ne!(SCHEMA_KILLRATE_SUMMARY_REQUEST, SCHEMA_KILLRATE_REQUEST);
    assert_ne!(SCHEMA_KILLRATE_SUMMARY, SCHEMA_KILLRATE_SUMMARY_REQUEST);
    assert_eq!(SCHEMA_KILLRATE_SUMMARY, "atlas.foundry_killrate_summary/1");
    assert_eq!(
        SCHEMA_KILLRATE_SUMMARY_REQUEST,
        "atlas.foundry_killrate_summary_request/1"
    );
}