//! P4 收口件接入测试：`foundry.summarize_killrate` 走 Catalog → adapter → atlas-foundry。
//!
//! 链路是真的：先用 `foundry.measure_killrate` 对调用方声明的变异逐条注入被测报告产出
//! `atlas.foundry_killrate/1` 台账，再把台账交给汇总 operation。断言的是逐族计数、
//! 空转点名、缺报告点名与「缺报告不得假绿」，不复用汇总核自己的结论。
//! 本测试不加载模型、不执行前向、不跑裁判规则。

#![cfg(feature = "foundry_components")]

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use atlas_foundry::{
    killrate_summary_violations, KillrateSummary, SCHEMA_KILLRATE, SCHEMA_KILLRATE_REQUEST,
    SCHEMA_KILLRATE_SUMMARY, SCHEMA_KILLRATE_SUMMARY_REQUEST, SCHEMA_MATH_VALIDATION,
    SCHEMA_DECLARE_VALIDATION,
};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue {
    TypedValue { schema: schema.into(), value }
}

/// 一行 recovered 的验证报告（math / declare 共用形状，只有 schema 不同）。
fn validation_report(schema: &str) -> Value {
    json!({
        "schema": schema,
        "generator": "foundry_fictional.py",
        "generator_version": "1",
        "counts": {"models": 1, "rows": 1, "recovered": 1, "mismatch": 0, "undetermined": 0, "needs_backend": 0},
        "rows": [{
            "quantity": "q",
            "location": "fictional_0000",
            "measured": 1.0,
            "reference": 1.0,
            "tolerance": 1e-6,
            "tolerance_source": "fictional_0000#/meta/tolerances/spectrum_abs",
            "comparison": "exact",
            "status": "recovered",
            "provenance": {"spec_digest": "sha256:spec"}
        }]
    })
}

/// 调用方声明的变异（形状即 `KillrateMutation`）。
fn mutation(check: &str, family: &str, pointer: &str, replacement: Value, note: &str) -> Value {
    json!({
        "check": check, "family": family, "pointer": pointer,
        "replacement": replacement, "mutation": note
    })
}

/// 真实跑一遍杀伤率生产者，拿回台账 JSON。
fn measure(report: Value, report_id: &str, mutations: Vec<Value>) -> Value {
    let result = Catalog::discover().invoke(
        "foundry.measure_killrate",
        &BTreeMap::from([(
            "request".into(),
            direct(
                SCHEMA_KILLRATE_REQUEST,
                json!({
                    "schema": SCHEMA_KILLRATE_REQUEST,
                    "report": report,
                    "report_id": report_id,
                    "mutations": mutations,
                    "generator": "foundry.measure_killrate",
                    "generator_version": "1",
                    "provenance": "fixtures/killrate#assembly-test"
                }),
            ),
        )]),
    );
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.expect("台账应有输出");
    assert_eq!(output.schema, SCHEMA_KILLRATE);
    output.value
}

fn math_ledger(mutations: Vec<Value>) -> Value {
    measure(
        validation_report(SCHEMA_MATH_VALIDATION),
        "fictional_0000/math_validation.json",
        mutations,
    )
}

fn declare_ledger(mutations: Vec<Value>) -> Value {
    measure(
        validation_report(SCHEMA_DECLARE_VALIDATION),
        "fictional_0000/declare_validation.json",
        mutations,
    )
}

fn summarize(reports: Vec<Value>, declared: &[&str]) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "foundry.summarize_killrate",
        &BTreeMap::from([(
            "request".into(),
            direct(
                SCHEMA_KILLRATE_SUMMARY_REQUEST,
                json!({
                    "schema": SCHEMA_KILLRATE_SUMMARY_REQUEST,
                    "reports": reports,
                    "declared_families": declared,
                    "provenance": "fixtures/killrate#assembly-test"
                }),
            ),
        )]),
    )
}

fn summary_value(reports: Vec<Value>, declared: &[&str]) -> Value {
    let result = summarize(reports, declared);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.expect("汇总应有输出");
    assert_eq!(output.schema, SCHEMA_KILLRATE_SUMMARY);
    output.value
}

#[test]
fn operation_is_declared_with_registered_ports() {
    let catalog = Catalog::discover();
    let operation = catalog
        .operation("foundry.summarize_killrate")
        .expect("汇总 operation 必须经 Catalog::discover() 接入");
    assert_eq!(operation.component, "foundry");
    assert!(operation.read_only, "汇总只消费已产出的台账");
    assert!(operation.deterministic, "汇总是纯函数");
    assert_eq!(operation.inputs.len(), 1);
    assert_eq!(operation.inputs[0].name, "request");
    assert_eq!(operation.inputs[0].schema, SCHEMA_KILLRATE_SUMMARY_REQUEST);
    assert_eq!(operation.output.schema, SCHEMA_KILLRATE_SUMMARY);
    assert_ne!(SCHEMA_KILLRATE_SUMMARY, SCHEMA_KILLRATE);
    assert_ne!(SCHEMA_KILLRATE_SUMMARY_REQUEST, SCHEMA_KILLRATE_REQUEST);
}

#[test]
fn killed_ledgers_summarize_to_all_vacuous_zero() {
    let value = summary_value(
        vec![
            math_ledger(vec![mutation(
                "math.measured_off",
                "math",
                "/rows/0/measured",
                json!(99.0),
                "把 recovered 行推出容差",
            )]),
            declare_ledger(vec![mutation(
                "declare.status_lie",
                "declare",
                "/rows/0/status",
                json!("mismatch"),
                "把容差内的行谎报成 mismatch",
            )]),
        ],
        &["math", "declare"],
    );
    assert_eq!(value["all_vacuous_zero"], json!(true));
    assert_eq!(value["uncovered_families"], json!([]));
    assert_eq!(value["counts"]["families"], json!(2));
    assert_eq!(value["counts"]["reports"], json!(2));
    assert_eq!(value["counts"]["checks"], json!(2));
    assert_eq!(value["counts"]["killed"], json!(2));
    assert_eq!(value["counts"]["vacuous"], json!(0));
    let families = value["families"].as_array().expect("逐族汇总");
    assert_eq!(families.len(), 2);
    for family in families {
        assert_eq!(family["vacuous"], json!(0));
        assert_eq!(family["vacuous_pointers"], json!([]));
        assert_eq!(family["killed"], json!(1));
        assert_eq!(family["checks"], json!(1));
    }
    assert_eq!(families[0]["reports"], json!(["fictional_0000/math_validation.json"]));
    assert_eq!(families[1]["reports"], json!(["fictional_0000/declare_validation.json"]));
}

#[test]
fn vacuous_mutation_is_named_and_blocks_the_verdict() {
    // 这条变异是既有测试记录在案的空转：改行标签不影响任何判据。
    let value = summary_value(
        vec![math_ledger(vec![
            mutation(
                "math.measured_off",
                "math",
                "/rows/0/measured",
                json!(99.0),
                "把 recovered 行推出容差",
            ),
            mutation(
                "math.quantity_rename",
                "math",
                "/rows/0/quantity",
                json!("q2"),
                "只改行标签，不动读数",
            ),
        ])],
        &["math"],
    );
    assert_eq!(value["all_vacuous_zero"], json!(false));
    assert_eq!(value["families"][0]["vacuous"], json!(1));
    assert_eq!(value["families"][0]["vacuous_pointers"], json!(["math.quantity_rename"]));
    assert_eq!(value["counts"]["vacuous"], json!(1));
    assert_eq!(value["counts"]["killed"], json!(1));
}

#[test]
fn declared_family_without_a_ledger_is_named_and_not_green() {
    let value = summary_value(
        vec![math_ledger(vec![mutation(
            "math.measured_off",
            "math",
            "/rows/0/measured",
            json!(99.0),
            "把 recovered 行推出容差",
        )])],
        &["math", "declare", "emergent"],
    );
    assert_eq!(value["all_vacuous_zero"], json!(false), "缺报告不得算通过");
    assert_eq!(value["uncovered_families"], json!(["declare", "emergent"]));
    assert_eq!(value["families"].as_array().expect("逐族汇总").len(), 1);
    assert_eq!(value["counts"]["families"], json!(1));
}

#[test]
fn skipped_mutation_is_counted_apart_from_vacuous() {
    let value = summary_value(
        vec![math_ledger(vec![mutation(
            "math.absent",
            "math",
            "/rows/0/nonexistent",
            json!(1.0),
            "pointer 在被测报告里不存在",
        )])],
        &["math"],
    );
    assert_eq!(value["families"][0]["skipped"], json!(1));
    assert_eq!(value["families"][0]["killed"], json!(0));
    assert_eq!(value["families"][0]["vacuous"], json!(0));
    assert_eq!(value["counts"]["skipped"], json!(1));
}

#[test]
fn empty_declared_families_is_an_error_not_a_green() {
    let result = summarize(
        vec![math_ledger(vec![mutation(
            "math.measured_off",
            "math",
            "/rows/0/measured",
            json!(99.0),
            "把 recovered 行推出容差",
        )])],
        &[],
    );
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
    assert!(result.output.is_none(), "拒绝时不得产出汇总");
    let issues = json!(result.issues);
    assert!(issues.to_string().contains("declared_families"), "{issues}");
}

#[test]
fn unsound_ledger_is_refused_not_repaired() {
    let mut ledger = math_ledger(vec![mutation(
        "math.measured_off",
        "math",
        "/rows/0/measured",
        json!(99.0),
        "把 recovered 行推出容差",
    )]);
    ledger["counts"]["killed"] = json!(7);
    let result = summarize(vec![ledger], &["math"]);
    assert_eq!(result.status, ResultStatus::Error, "{result:#?}");
    assert!(json!(result.issues).to_string().contains("counts.killed"));
}

#[test]
fn summary_artifact_is_independently_recomputable() {
    let value = summary_value(
        vec![
            math_ledger(vec![mutation(
                "math.measured_off",
                "math",
                "/rows/0/measured",
                json!(99.0),
                "把 recovered 行推出容差",
            )]),
            declare_ledger(vec![mutation(
                "declare.status_lie",
                "declare",
                "/rows/0/status",
                json!("mismatch"),
                "把容差内的行谎报成 mismatch",
            )]),
        ],
        &["math", "declare"],
    );
    let summary: KillrateSummary = serde_json::from_value(value.clone()).expect("汇总应按契约解析");
    assert!(killrate_summary_violations(&summary).is_empty());
    assert_eq!(summary.request.reports.len(), 2);

    // 篡改总计数：违例核必须从内嵌请求复算并点名。
    let mut tampered = value;
    tampered["counts"]["killed"] = json!(9);
    let lying: KillrateSummary = serde_json::from_value(tampered).expect("篡改后仍应能解析");
    let violations = killrate_summary_violations(&lying);
    assert!(
        violations.iter().any(|message| message.contains("counts.killed")),
        "{violations:?}"
    );
}

// ---- 调用方变异声明语料 ↔ KillrateMutation 形状 ----

fn killrate_corpus_dir() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-assembly")
        .join("fixtures")
        .join("killrate")
}

#[test]
fn caller_declared_corpus_is_consumable_by_the_existing_mutation_shape() {
    let dir = killrate_corpus_dir();
    let mut files = 0;
    let mut mutations = 0;
    for entry in std::fs::read_dir(&dir).expect("fixtures/killrate 应存在") {
        let path = entry.expect("目录项").path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        if path.file_name().and_then(|name| name.to_str()) == Some("UNCOVERED.json") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("语料应可读");
        let document: Value = serde_json::from_str(&text).expect("语料应是合法 JSON");
        let declared = document["mutations"].as_array().expect("每份语料要有 mutations");
        assert!(!declared.is_empty(), "{path:?} 语料为空");
        // 既有形状直接消费：多余字段（rationale / source_test / baseline）是证据链，不影响解析。
        let parsed: Vec<atlas_foundry::KillrateMutation> =
            serde_json::from_value(Value::Array(declared.clone()))
                .unwrap_or_else(|error| panic!("{path:?} 不能被 KillrateMutation 消费：{error}"));
        let mut ids = std::collections::BTreeSet::new();
        for mutation in &parsed {
            assert!(!mutation.check.trim().is_empty(), "{path:?} check 为空");
            assert!(ids.insert(mutation.check.clone()), "{path:?} check 重复");
            assert!(!mutation.family.trim().is_empty(), "{path:?} family 为空");
            assert!(mutation.pointer.starts_with('/'), "{path:?} pointer 非法");
            assert!(!mutation.mutation.trim().is_empty(), "{path:?} 缺变异说明");
        }
        for raw in declared {
            for field in ["rationale", "source_test"] {
                assert!(
                    raw[field].as_str().map(|text| !text.trim().is_empty()).unwrap_or(false),
                    "{path:?} 的 {} 缺 {field} 证据链",
                    raw["check"]
                );
            }
        }
        files += 1;
        mutations += parsed.len();
    }
    assert!(files > 0, "语料目录为空");
    assert!(mutations > 0, "语料没有变异声明");
}

#[test]
fn uncovered_corpus_names_families_without_inventing_mutations() {
    let path = killrate_corpus_dir().join("UNCOVERED.json");
    let text = std::fs::read_to_string(&path).expect("UNCOVERED.json 应存在");
    let document: Value = serde_json::from_str(&text).expect("UNCOVERED 应是合法 JSON");
    let uncovered = document["uncovered"].as_array().expect("逐族点名");
    assert!(!uncovered.is_empty(), "没有缺口也要显式落盘");
    for family in uncovered {
        assert!(family["family"].as_str().map(|name| !name.is_empty()).unwrap_or(false));
        assert!(!family["rules"].as_array().expect("规则名单").is_empty());
        assert!(family["reason"].as_str().map(|text| text.contains("需调用方补充变异声明")).unwrap_or(false));
        assert!(family.get("mutations").is_none(), "未覆盖族不得编造变异");
    }
}