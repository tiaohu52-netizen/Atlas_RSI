//! 规则族杀伤率测试：真规则、真基线、手算计数；killed/vacuous/skipped 三态都要真出现。

use atlas_foundry::{killrate_violations, KillrateMutation, RuleKillrateRequest};
use serde_json::{json, Value};

use super::*;
use crate::rules::rule_by_id;

const RULE: &str = "foundry.killrate_sound";

/// 基线：一份自洽的台账（`foundry.killrate_sound` 的正例形状，手算计数）。
fn baseline() -> Value {
    json!({
        "schema": atlas_foundry::SCHEMA_KILLRATE,
        "generator": "foundry_fictional.py",
        "generator_version": "1",
        "reports": {"math": "reports/math_validation.json"},
        "counts": {"checks": 2, "killed": 1, "vacuous": 1, "skipped": 0},
        "checks": [
            {"check": "math.exact_row", "family": "math", "verdict": "killed",
             "mutation": "把 recovered 行推出容差", "evidence": "[fail] lint:foundry.math_validation_sound"},
            {"check": "math.counts", "family": "math", "verdict": "vacuous",
             "mutation": "把 counts.recovered 加 1", "evidence": "[ok] lint:foundry.math_validation_sound"}
        ],
        "vacuous": ["math.counts"]
    })
}

fn mutation(check: &str, pointer: &str, replacement: Value) -> KillrateMutation {
    KillrateMutation {
        check: check.to_string(),
        family: "math".to_string(),
        pointer: pointer.to_string(),
        mutation: format!("把 {pointer} 改成 {replacement}"),
        replacement,
    }
}

fn request(mutations: Vec<KillrateMutation>) -> RuleKillrateRequest {
    RuleKillrateRequest {
        schema: SCHEMA_RULE_KILLRATE_REQUEST.to_string(),
        family: "math".to_string(),
        rule_ids: vec![RULE.to_string()],
        artifact: baseline(),
        report_id: "fixtures/killrate/foundry.json".to_string(),
        mutations,
        generator: "atlas-check".to_string(),
        generator_version: "1".to_string(),
        provenance: "killrate 分派测试".to_string(),
    }
}

#[test]
fn the_three_verdicts_are_decided_by_the_real_rule() {
    let report = measure_rule_killrate(request(vec![
        mutation("math.lying_killed", "/counts/killed", json!(2)),
        mutation("math.hidden_vacuous", "/vacuous", json!([])),
        // 规则不校验 generator_version：这条必须如实记 vacuous，不能被算成 killed。
        mutation("math.generator_version", "/generator_version", json!("999")),
        mutation("math.absent_pointer", "/no_such_field", json!(1)),
    ]))
    .unwrap();
    assert_eq!(report.counts.checks, 4);
    assert_eq!(report.counts.killed, 2);
    assert_eq!(report.counts.vacuous, 1);
    assert_eq!(report.counts.skipped, 1);
    assert_eq!(report.vacuous, vec!["math.generator_version".to_string()]);
    assert_eq!(report.reports.get("math").unwrap(), "fixtures/killrate/foundry.json");
    let verdicts: Vec<&str> = report.checks.iter().map(|c| c.verdict.as_str()).collect();
    assert_eq!(verdicts, vec!["killed", "killed", "vacuous", "skipped"]);
    assert!(report.checks[0].evidence.as_ref().unwrap().contains(RULE));
    assert!(report.checks[3].detail.as_ref().unwrap().contains("/no_such_field"));
    assert!(killrate_violations(&report).is_empty());
}

#[test]
fn the_produced_ledger_passes_the_existing_killrate_rule() {
    let report = measure_rule_killrate(request(vec![mutation(
        "math.lying_killed",
        "/counts/killed",
        json!(2),
    )]))
    .unwrap();
    let value = serde_json::to_value(&report).unwrap();
    let rule = rule_by_id(RULE).expect("规则必须在表里");
    assert!((rule.check)(&value).is_empty(), "台账必须过既有 foundry.killrate_sound");
}

#[test]
fn an_all_vacuous_mutation_set_is_named_not_hidden() {
    let report = measure_rule_killrate(request(vec![mutation(
        "math.generator_version",
        "/generator_version",
        json!("999"),
    )]))
    .unwrap();
    assert_eq!(report.counts.killed, 0);
    assert_eq!(report.counts.vacuous, 1);
    assert_eq!(report.vacuous, vec!["math.generator_version".to_string()]);
}

#[test]
fn a_dirty_baseline_is_refused_instead_of_faking_a_killrate() {
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.artifact["counts"]["killed"] = json!(5);
    let error = measure_rule_killrate(req).unwrap_err();
    assert!(error.contains("基线产物本身不被声明规则集接受"), "{error}");
}

#[test]
fn an_unknown_rule_id_is_refused_not_silently_skipped() {
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.rule_ids.push("no.such_rule".to_string());
    let error = measure_rule_killrate(req).unwrap_err();
    assert!(error.contains("no.such_rule"), "{error}");
}

#[test]
fn empty_rule_ids_or_mutations_are_refused() {
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.rule_ids.clear();
    assert!(measure_rule_killrate(req).unwrap_err().contains("rule_ids 为空"));
    let error = measure_rule_killrate(request(vec![])).unwrap_err();
    assert!(error.contains("mutations 为空"), "{error}");
}

#[test]
fn duplicate_rule_ids_and_duplicate_checks_are_refused() {
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.rule_ids.push(RULE.to_string());
    assert!(measure_rule_killrate(req).unwrap_err().contains("重复声明规则"));
    let error = measure_rule_killrate(request(vec![
        mutation("math.same", "/counts/killed", json!(2)),
        mutation("math.same", "/vacuous", json!([])),
    ]))
    .unwrap_err();
    assert!(error.contains("mutation.check 重复"), "{error}");
}

#[test]
fn a_mutation_from_another_family_is_refused() {
    let mut bad = mutation("declare.lying", "/counts/killed", json!(2));
    bad.family = "declare".to_string();
    let error = measure_rule_killrate(request(vec![bad])).unwrap_err();
    assert!(error.contains("不一致"), "{error}");
}

#[test]
fn empty_names_and_null_artifact_are_refused() {
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.schema = "atlas.foundry_killrate_request/1".to_string();
    assert!(measure_rule_killrate(req).unwrap_err().contains("request schema"));

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.family = "  ".to_string();
    assert!(measure_rule_killrate(req).unwrap_err().contains("family 不能为空"));

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.artifact = Value::Null;
    assert!(measure_rule_killrate(req).unwrap_err().contains("artifact 不能为空"));

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.report_id = String::new();
    assert!(measure_rule_killrate(req).unwrap_err().contains("report_id"));

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.provenance = String::new();
    assert!(measure_rule_killrate(req).unwrap_err().contains("provenance"));

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.generator_version = String::new();
    assert!(measure_rule_killrate(req).unwrap_err().contains("generator"));

    let error = measure_rule_killrate(request(vec![mutation("math.x", "  ", json!(1))])).unwrap_err();
    assert!(error.contains("pointer 不能为空"), "{error}");

    let mut blank = mutation("math.y", "/counts/killed", json!(2));
    blank.mutation = "   ".to_string();
    let error = measure_rule_killrate(request(vec![blank])).unwrap_err();
    assert!(error.contains("说明不能为空"), "{error}");

    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.rule_ids = vec!["  ".to_string()];
    assert!(measure_rule_killrate(req).unwrap_err().contains("空规则 id"));

    let mut blank_check = mutation("  ", "/counts/killed", json!(2));
    blank_check.check = "  ".to_string();
    let error = measure_rule_killrate(request(vec![blank_check])).unwrap_err();
    assert!(error.contains("mutation.check 不能为空"), "{error}");
}

#[test]
fn a_rule_that_cannot_accept_the_baseline_is_refused() {
    // 一份请求只能带「适用于同一基线产物」的规则子集：把汇总规则混进台账基线，
    // 基线本身就不被接受 ⇒ 拒绝，而不是产出一份看起来有杀伤率的假台账。
    let mut req = request(vec![mutation("math.lying_killed", "/counts/killed", json!(2))]);
    req.rule_ids.push("foundry.killrate_summary_sound".to_string());
    let error = measure_rule_killrate(req).unwrap_err();
    assert!(error.contains("基线产物本身不被声明规则集接受"), "{error}");
}
