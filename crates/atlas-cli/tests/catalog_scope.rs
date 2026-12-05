//! 目录口径的接线契约：两条命令默认都不探测 worker。
//!
//! 判据只断言字段之间的关系，不写死目录里的具体数字：目录以后增减操作时，
//! 这条测试仍然只有「两边同一份数字、缺失给 null」这一件事要守。

use serde_json::{json, Value};
use std::process::Command;

fn run(args: &[&str]) -> (Value, std::process::Output) {
    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .args(args)
        .output()
        .unwrap_or_else(|error| panic!("起不来 atlas {args:?}: {error}"));
    let text = String::from_utf8_lossy(&output.stdout).to_string();
    let value = serde_json::from_str(&text)
        .unwrap_or_else(|error| panic!("atlas {args:?} 没有回 JSON: {text}（{error}）"));
    (value, output)
}

/// 契约：doctor 与 catalog 报同一份 native 数字，worker / manifest 字段是 null。
/// 把默认路径改回探测 worker、或把缺失折成 0，这条就红。
#[test]
fn both_commands_publish_the_same_native_scope_without_folding_worker() {
    let (doctor, doctor_output) = run(&["capability", "doctor", "--json"]);
    let (catalog, catalog_output) = run(&["component", "catalog", "--json"]);
    assert!(doctor_output.status.success(), "{doctor}");
    assert!(catalog_output.status.success(), "{catalog}");

    let scope = &doctor["catalog_scope"];
    let listing = &catalog["catalog_scope"];
    assert_eq!(scope["operations"], listing["operations"], "{doctor}");
    assert_eq!(scope["components"], listing["components"], "{doctor}");

    assert_eq!(scope["reconciled"], Value::Null, "{scope}");
    assert_eq!(scope["worker_mounted"], Value::Null, "{scope}");
    assert_eq!(scope["operations"]["worker"], Value::Null, "{scope}");
    assert_eq!(scope["operations"]["manifest"], Value::Null, "{scope}");
    assert_eq!(scope["components"]["worker"], Value::Null, "{scope}");
    assert_eq!(scope["covers"], json!(["native"]), "{scope}");
    assert_eq!(scope["excludes"], json!(["worker"]), "{scope}");
    assert_eq!(scope["fields"], json!(["operations", "components"]), "{scope}");
    let reason = scope["reason"].as_str().expect("reason 必须写明缺失");
    assert!(reason.contains("不探测 worker"), "{reason}");
    assert!(reason.contains("atlas agent coverage --json"), "{reason}");

    // native 数字必须来自这次发现：与清单里的 operations / components 数组同长。
    let operations = catalog["operations"].as_array().expect("operations 数组");
    let components = catalog["components"].as_array().expect("components 数组");
    assert_eq!(scope["operations"]["native"], json!(operations.len()));
    assert_eq!(scope["components"]["native"], json!(components.len()));

    // 对账是手里有挂载 manifest 的 MCP 那一面的检查：本命令的 checks 里没有它。
    let checks = doctor["checks"].as_array().expect("checks 数组");
    assert!(
        checks.iter().all(|check| check["name"] != "catalog_scope"),
        "本命令没探测 worker，就不该替对账下判定: {doctor}"
    );
    assert_eq!(doctor["ok"], json!(true), "{doctor}");
}
