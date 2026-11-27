//! 张量引用输入的端到端闸：地址可声明、闸门可校验、载荷交给后端。
//!
//! Atlas 不解析 safetensors 等容器格式：带 `tensor`（容器内名字 `key`）的操作数在内部一律记
//! `needs_backend`，地址（source / key / dtype / shape / frame）随整包派发包一起出去。
//! 注意与 `ParameterSlice.store` + `digest` 区分：那是内容寻址 blob 地址，Atlas 自己取。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-compute-tensors-{tag}-{}-{}",
        std::process::id(),
        COUNTER.fetch_add(1, Ordering::Relaxed)
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

fn atlas(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(args)
        .output()
        .unwrap()
}

fn tensor(key: &str) -> Value {
    json!({
        "source": "work/run/directions.safetensors",
        "key": key,
        "digest": "sha256:abc",
        "dtype": "f32",
        "shape": [3072, 768],
        "frame": "model.layers.14.self_attn.o_proj.weight.native"
    })
}

/// 一个可算节点 + 一个只吃张量引用的节点。
fn computation() -> Value {
    json!({
        "schema": "atlas.computation/2",
        "id": "test.tensor-operands",
        "inputs": [
            {"id": "direction.a", "role": "direction", "unit": "scalar", "tensor": tensor("parameter.task")},
            {"id": "direction.b", "role": "direction", "unit": "scalar", "tensor": tensor("parameter.random")}
        ],
        "nodes": [
            {
                "id": "count", "op": "atlas.length", "level": "l2",
                "args": [{"port": "x", "input": "direction.a"}],
                "outputs": [{"name": "n", "identity": {"unit": "count", "estimator": "atlas.length"}}]
            },
            {
                "id": "diff", "op": "atlas.slice_diff", "level": "l2",
                "args": [
                    {"port": "x", "input": "direction.a"},
                    {"port": "y", "input": "direction.b"}
                ],
                "outputs": [{"name": "delta", "identity": {"unit": "scalar", "estimator": "atlas.slice_diff"}}]
            }
        ],
        "outputs": [
            {
                "id": "o.length", "node": "count", "port": "n",
                "quantity": "direction.element_count", "scope": "n/a",
                "unit": "count", "estimator": "atlas.length"
            },
            {
                "id": "o.diff", "node": "diff", "port": "delta",
                "quantity": "direction_difference", "scope": "n/a",
                "unit": "scalar", "estimator": "atlas.slice_diff"
            }
        ]
    })
}

#[test]
fn tensor_operands_are_declared_not_loaded() {
    let dir = temp_dir("run");
    let path = dir.join("computation.json");
    write_json(&path, &computation());
    let dispatch = dir.join("dispatch.json");

    let check = atlas(&["compute", "check", path.to_str().unwrap()]);
    assert!(
        check.status.success(),
        "{}{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );

    let run = atlas(&[
        "compute",
        "run",
        path.to_str().unwrap(),
        "--dispatch-out",
        dispatch.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let result: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(result["status"], "partial", "{result}");
    assert_eq!(result["outputs"][0]["status"], "ok");
    assert_eq!(result["outputs"][0]["value"], 3072 * 768);
    assert_eq!(result["outputs"][1]["status"], "needs_backend");

    let blocked: Vec<&Value> = result["provenance"]["needs_backend"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| item["node"] == "diff")
        .collect();
    assert_eq!(blocked.len(), 1);
    let reason = blocked[0]["reason"].as_str().unwrap();
    for expected in [
        "directions.safetensors",
        "parameter.task",
        "f32",
        "self_attn.o_proj.weight.native",
    ] {
        assert!(reason.contains(expected), "{reason}");
    }

    // 地址必须原样进入派发包，后端才可能去读它。
    let packet: Value =
        serde_json::from_str(&fs::read_to_string(&dispatch).unwrap()).unwrap();
    assert_eq!(packet["schema"], "atlas.computation_dispatch/2");
    assert_eq!(
        packet["computation"]["inputs"][0]["tensor"]["key"],
        "parameter.task"
    );
    assert_eq!(
        packet["computation"]["inputs"][0]["tensor"]["frame"],
        "model.layers.14.self_attn.o_proj.weight.native"
    );
}

#[test]
fn incomplete_tensor_addresses_are_rejected_by_the_gate() {
    let dir = temp_dir("bad-address");
    let path = dir.join("computation.json");
    let mut broken = computation();
    broken["inputs"][1]["tensor"]["frame"] = json!("");
    write_json(&path, &broken);

    let check = atlas(&["compute", "check", path.to_str().unwrap()]);
    assert_eq!(check.status.code(), Some(1));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&check.stdout),
        String::from_utf8_lossy(&check.stderr)
    );
    assert!(text.contains("inputs[1].tensor.frame"), "{text}");

    let gated = atlas(&["check", path.to_str().unwrap(), "--json"]);
    assert_eq!(gated.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&gated.stdout).unwrap();
    assert_eq!(report["ok"], json!(false));
}
