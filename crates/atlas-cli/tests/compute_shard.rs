//! `atlas compute run --backend id1,id2` 的分片端到端闸。
//!
//! 只测接线：`atlas.computation_shard/1` 是否真的被切出来、交给对的执行器、
//! 再按片合并；分片算法本身的边界由 `atlas-compute` 的单元测试守住。
//! 外部执行器用 `tests/fixtures/shard_fixture.py` 冒充另一个进程。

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

fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-compute-shard-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(dir.join("backends")).unwrap();
    dir
}

fn atlas(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(args)
        .output()
        .unwrap()
}

fn write_json(path: &Path, value: &Value) {
    fs::write(path, serde_json::to_string_pretty(value).unwrap()).unwrap();
}

/// 两个互不相连的待执行节点：内部都记 `needs_backend`，因此切出两片。
///
/// 用 `/1` 写，让迁移补端口身份（与 `tests/compute.rs` 的夹具一致）。
fn shard_computation() -> Value {
    json!({
        "schema": "atlas.computation/1",
        "id": "shard.e2e",
        "nodes": [
            {"id": "a", "op": "probe.a",
             "outputs": [{"name": "value", "unit": "count"}]},
            {"id": "b", "op": "probe.b",
             "outputs": [{"name": "value", "unit": "nat"}]}
        ],
        "outputs": [
            {"id": "o.a", "node": "a", "port": "value", "quantity": "probe.a",
             "pathway": "probe", "scope": "train", "unit": "count",
             "estimator": "fixture.shard"},
            {"id": "o.b", "node": "b", "port": "value", "quantity": "probe.b",
             "pathway": "probe", "scope": "train", "unit": "nat",
             "estimator": "fixture.shard"}
        ]
    })
}

fn write_backend(backends: &Path, id: &str, quantity: &str, unit: &str, omit: Option<&str>) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/shard_fixture.py");
    let mut transport = json!({
        "kind": "exec",
        "command": ["$ATLAS_PYTHON", fixture.to_string_lossy()],
        "env": {"ATLAS_SHARD_BACKEND": id}
    });
    if let Some(omit) = omit {
        transport["env"]["ATLAS_SHARD_OMIT"] = json!(omit);
    }
    write_json(
        &backends.join(format!("{id}.backend.json")),
        &json!({
            "schema": "atlas.backend/1",
            "id": id,
            "kind": "python",
            "transport": transport,
            "meta": {"dispatch_schemas": ["atlas.computation_shard/1"]},
            "capabilities": [{
                "quantity": quantity,
                "pathways": ["probe"],
                "units": [unit]
            }]
        }),
    );
}

fn write_computation(dir: &Path) -> PathBuf {
    let path = dir.join("computation.json");
    write_json(&path, &shard_computation());
    path
}

#[test]
fn shard_mode_dispatches_each_shard_to_its_own_backend() {
    let dir = temp_dir("ok");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    write_backend(&backends, "b-only", "probe.b", "nat", None);
    let computation = write_computation(&dir);
    let cache = dir.join("cache");

    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "a-only,b-only",
        "--dir",
        backends.to_str().unwrap(),
        "--cache",
        cache.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ok", "{result}");
    assert_eq!(result["outputs"][0]["value"], 7.0);
    assert_eq!(result["outputs"][1]["value"], 1.5);
    assert_eq!(result["provenance"]["needs_backend"], json!([]));
    assert_eq!(result["meta"]["backends"], json!(["a-only", "b-only"]));
    assert_eq!(result["meta"]["shards"].as_array().unwrap().len(), 2);
    assert_eq!(result["meta"]["shards"][0]["backend"], "a-only");
    assert_eq!(result["meta"]["shards"][1]["backend"], "b-only");
    // 第一次是 miss：每片一个缓存键。
    assert_eq!(result["provenance"]["meta"]["cache_hit"], false);
    assert_eq!(result["meta"]["cache"].as_array().unwrap().len(), 2);

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("[shard] shard.1 → a-only"), "{stderr}");
    assert!(stderr.contains("[shard] shard.2 → b-only"), "{stderr}");

    // 同一输入再跑一次：命中缓存，值不变。
    let again = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "a-only,b-only",
        "--dir",
        backends.to_str().unwrap(),
        "--cache",
        cache.to_str().unwrap(),
    ]);
    assert!(again.status.success());
    let cached: Value = serde_json::from_slice(&again.stdout).unwrap();
    assert_eq!(cached["provenance"]["meta"]["cache_hit"], true);
    assert_eq!(cached["outputs"][0]["value"], 7.0);
    assert_eq!(cached["outputs"][1]["value"], 1.5);
    assert_eq!(cached["meta"]["shards"][0]["cache_hit"], true);
}

#[test]
fn automatic_selection_dispatches_independent_shards_when_no_backend_covers_everything() {
    let dir = temp_dir("auto-shards");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    write_backend(&backends, "b-only", "probe.b", "nat", None);
    let computation = write_computation(&dir);
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "auto",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ok");
    assert_eq!(result["outputs"][0]["value"], 7.0);
    assert_eq!(result["outputs"][1]["value"], 1.5);
    assert_eq!(result["meta"]["backends"], json!(["a-only", "b-only"]));
}

#[test]
fn automatic_selection_distributes_independent_shards_across_equivalent_backends() {
    let dir = temp_dir("auto-equivalent");
    let backends = dir.join("backends");
    for id in ["backend-a", "backend-b"] {
        write_backend(&backends, id, "probe.a", "count", None);
        let path = backends.join(format!("{id}.backend.json"));
        let mut backend: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
        backend["capabilities"].as_array_mut().unwrap().push(json!({
            "quantity": "probe.b", "pathways": ["probe"], "units": ["nat"]
        }));
        write_json(&path, &backend);
    }
    let computation = write_computation(&dir);
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "auto",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ok");
    assert_eq!(result["meta"]["shards"][0]["backend"], "backend-a");
    assert_eq!(result["meta"]["shards"][1]["backend"], "backend-b");
    assert_eq!(result["outputs"][0]["value"], 7.0);
    assert_eq!(result["outputs"][1]["value"], 1.5);
}

#[test]
fn automatic_sharding_does_not_assume_undeclared_protocol_support() {
    let dir = temp_dir("auto-undeclared");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    write_backend(&backends, "b-only", "probe.b", "nat", None);
    let path = backends.join("b-only.backend.json");
    let mut backend: Value = serde_json::from_slice(&fs::read(&path).unwrap()).unwrap();
    backend.as_object_mut().unwrap().remove("meta");
    write_json(&path, &backend);
    let computation = write_computation(&dir);
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "auto",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains("atlas.computation_shard/1"), "{error}");
    assert!(
        !error.contains("[shard]"),
        "a backend started before all shards were eligible: {error}"
    );
}

#[test]
fn a_shard_that_omits_an_output_makes_the_whole_package_error() {
    let dir = temp_dir("omit");
    let backends = dir.join("backends");
    // a-only 故意不回传 o.a：协议要求「算不了也要显式回传」，省略即 error。
    write_backend(&backends, "a-only", "probe.a", "count", Some("o.a"));
    write_backend(&backends, "b-only", "probe.b", "nat", None);
    let computation = write_computation(&dir);

    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "a-only,b-only",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "error", "{result}");
    assert_eq!(result["outputs"][0]["id"], "o.a");
    assert_eq!(result["outputs"][0]["status"], "error");
    let reason = result["outputs"][0]["reason"].as_str().unwrap();
    assert!(reason.contains("o.a"), "{reason}");
    assert!(reason.contains("缺输出"), "{reason}");
    // 另一片自己成功了，但不能把整包洗成 ok。
    assert_eq!(result["outputs"][1]["status"], "ok");
    assert_eq!(result["outputs"][1]["value"], 1.5);
    assert_eq!(result["meta"]["missing_outputs"], json!(["o.a"]));
}

#[test]
fn single_backend_runs_keep_working_and_share_the_cache_path() {
    // 单后端（无逗号）仍是整包执行；`--cache` 语义与分片执行共用同一个
    // `exec_backend`，第二次必须命中。
    let dir = temp_dir("single-cache");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    let computation = write_computation(&dir);
    let cache = dir.join("cache");
    let args = [
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "a-only",
        "--dir",
        backends.to_str().unwrap(),
        "--cache",
        cache.to_str().unwrap(),
    ];
    let first = atlas(&args);
    assert!(first.status.success());
    let result: Value = serde_json::from_slice(&first.stdout).unwrap();
    assert_eq!(result["status"], "ok", "{result}");
    assert_eq!(result["outputs"][0]["value"], 7.0);
    assert_eq!(result["provenance"]["meta"]["cache_hit"], false);

    let second = atlas(&args);
    assert!(second.status.success());
    let cached: Value = serde_json::from_slice(&second.stdout).unwrap();
    assert_eq!(cached["provenance"]["meta"]["cache_hit"], true);
    assert_eq!(cached["outputs"][0]["value"], 7.0);
}

#[test]
fn a_shard_without_a_full_coverage_backend_is_reported_not_guessed() {
    let dir = temp_dir("gap");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    write_backend(&backends, "b-only", "probe.b", "nat", None);
    write_backend(&backends, "c-only", "probe.c", "count", None);
    let computation = write_computation(&dir);

    // 限定列表里没有后端能覆盖 probe.a：分片不能猜一个后端顶上。
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "b-only,c-only",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("没有后端能全覆盖"), "{stderr}");
    assert!(stderr.contains("shard.1"), "{stderr}");
    assert!(stderr.contains("o.a"), "{stderr}");
}

#[test]
fn all_shards_are_assigned_before_any_backend_is_started() {
    let dir = temp_dir("preflight");
    let backends = dir.join("backends");
    write_backend(&backends, "a-only", "probe.a", "count", None);
    write_backend(&backends, "c-only", "probe.c", "count", None);
    let marker = dir.join("backend-started.txt");
    let manifest = backends.join("a-only.backend.json");
    let mut backend: Value = serde_json::from_slice(&fs::read(&manifest).unwrap()).unwrap();
    backend["transport"]["env"] = json!({"ATLAS_SHARD_MARKER": marker.to_str().unwrap()});
    write_json(&manifest, &backend);
    let computation = write_computation(&dir);
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "a-only,c-only",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    assert!(
        !marker.exists(),
        "the first backend started before the uncovered second shard was detected"
    );
}
