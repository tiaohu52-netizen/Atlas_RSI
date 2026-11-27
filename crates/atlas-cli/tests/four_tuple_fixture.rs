//! 四元组产物闸的回归：带 reference / uncertainty 的 bundle 必须能过 `atlas check`。
//!
//! 夹具由 `atlas_runtime.contract.core.Bundle` + `worker_protocol.bundle_to_protocol`
//! 生成（模拟生产者；不加载模型），断言的是线格式 + 产物门，而不是测量数值。

mod common;

use common::workspace_root;
use serde_json::Value;
use std::process::Command;

#[test]
fn four_tuple_bundle_fixture_passes_the_artifact_gate() {
    let path = workspace_root().join("fixtures/bundle_four_tuple.json");
    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["check", path.to_str().expect("fixture path"), "--json"])
        .output()
        .expect("run atlas check");
    assert!(
        output.status.success(),
        "atlas check 拒绝了四元组夹具：stdout={} stderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).expect("check 必须输出 JSON");
    assert_eq!(report["ok"], Value::Bool(true));
}
