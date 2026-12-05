//! `atlas.model_manifest/1`：Draft 7 契约接受的整数写法，语义层不得因反序列化失败退回零违规。
//!
//! 同一处 `roles`/`role_params` 不一致，整数版必须命中；把计数写成 `3.0`
//! 后契约层仍然接受，语义层必须显式标出「未判定」，而不是把整份清单判成 ok。

use atlas_check::{check_artifact, CheckEntry, CheckReport, KIND_MODEL_MANIFEST};
use serde_json::{json, Value};

const RULE: &str = "lint:model_manifest.roles_and_counts_consistent";
const CONTRACT: &str = "contract:model_manifest";

fn manifest() -> Value {
    json!({
        "schema": "atlas.model_manifest/1",
        "name": "ProbeModel",
        "class": "LlamaForCausalLM",
        "n_params": 3,
        "n_modules": 1,
        "n_layers": 1,
        "roles": {"attn": ["layers.0.attn.weight"], "mlp": ["layers.0.mlp.weight"]},
        "role_params": {"attn": 3},
        "structure": {"layers": [{"index": 0, "params": 1}], "unmapped": [], "n_unmapped": 0}
    })
}

fn entry<'a>(report: &'a CheckReport, name: &str) -> &'a CheckEntry {
    report.checks.iter().find(|check| check.name == name)
        .unwrap_or_else(|| panic!("缺少检查项 {name}：{:?}", report.checks))
}

#[test]
fn integer_counts_report_the_roles_mismatch() {
    let artifact = manifest();
    let report = check_artifact(KIND_MODEL_MANIFEST, &artifact);
    assert!(!report.ok, "{:?}", report.checks);
    let lint = entry(&report, RULE);
    assert!(!lint.ok, "{:?}", lint.details);
    assert!(lint.details.iter().any(|detail| detail.contains("role_params 没有对应条目")),
            "{:?}", lint.details);
}

#[test]
fn float_counts_are_accepted_by_the_contract_but_not_folded_into_pass() {
    let mut artifact = manifest();
    artifact["n_params"] = json!(3.0);
    artifact["n_modules"] = json!(1.0);
    artifact["n_layers"] = json!(1.0);
    artifact["role_params"] = json!({"attn": 3.0});
    artifact["structure"]["layers"][0]["index"] = json!(0.0);
    artifact["structure"]["layers"][0]["params"] = json!(1.0);
    artifact["structure"]["n_unmapped"] = json!(0.0);

    let report = check_artifact(KIND_MODEL_MANIFEST, &artifact);
    let contract = entry(&report, CONTRACT);
    assert!(contract.ok, "Draft 7 的 integer 接受零小数浮点：{:?}", contract.details);
    assert!(!report.ok, "语义层不能把未判定折成 ok：{:?}", report.checks);
    let lint = entry(&report, RULE);
    assert!(!lint.ok, "反序列化失败必须报违规：{:?}", lint.details);
    assert!(lint.details.iter().any(|detail| detail.contains("未判定")),
            "{:?}", lint.details);
}

#[test]
fn integer_literal_beyond_u64_is_not_folded_into_pass() {
    let mut artifact = manifest();
    artifact["n_params"] = json!(1e20);
    let report = check_artifact(KIND_MODEL_MANIFEST, &artifact);
    assert!(!report.ok, "{:?}", report.checks);
    let lint = entry(&report, RULE);
    assert!(!lint.ok, "{:?}", lint.details);
}
