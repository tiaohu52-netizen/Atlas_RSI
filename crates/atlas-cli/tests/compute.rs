//! `atlas compute` 的端到端闸：单一二进制 + 真实文件 + 真实结果。
//!
//! 这里只测语言层本身：算术包能否被校验、能否算出真实数字、未知 op 是否
//! 被诚实打包成 `needs_backend`、环是否被拒绝。不涉及任何模型或框架。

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
        "atlas-cli-compute-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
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

fn line_computation(uri: &str) -> Value {
    json!({
        "schema": "atlas.computation/1",
        "id": "test.lines",
        "inputs": [{
            "id": "c0", "role": "corpus", "uri": uri, "format": "text_utf8"
        }],
        "nodes": [
            {
                "id": "lines",
                "op": "corpus.line_count",
                "args": [{"port": "corpus", "input": "c0"}],
                "outputs": [{"name": "count", "unit": "count"}]
            },
            {
                "id": "two",
                "op": "atlas.const",
                "args": [],
                "params": {"value": 2},
                "outputs": [{"name": "value", "unit": "count"}]
            },
            {
                "id": "sum",
                "op": "atlas.add",
                "args": [
                    {"port": "x", "node": "lines", "output": "count"},
                    {"port": "y", "node": "two", "output": "value"}
                ],
                "outputs": [{"name": "sum", "unit": "count"}]
            }
        ],
        "outputs": [
            {
                "id": "o.lines", "node": "lines", "port": "count",
                "quantity": "corpus.line_count", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.internal.corpus.file", "corpus": "c0"
            },
            {
                "id": "o.sum", "node": "sum", "port": "sum",
                "quantity": "corpus.line_count_plus_two", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.compute.atlas.add", "corpus": "c0"
            }
        ],
        "provenance": {"authored_by": "test", "reason": "端到端"}
    })
}

#[test]
fn run_computes_real_numbers_and_writes_the_result() {
    let dir = temp_dir("ok");
    let corpus = dir.join("sample.txt");
    fs::write(&corpus, b"alpha\nbeta\ngamma").unwrap();
    let path = dir.join("computation.json");
    write_json(&path, &line_computation(corpus.to_str().unwrap()));
    let out = dir.join("result.json");

    let checked = atlas(&["compute", "check", path.to_str().unwrap()]);
    assert!(
        checked.status.success(),
        "check 失败：{}",
        String::from_utf8_lossy(&checked.stderr)
    );

    let output = atlas(&[
        "compute",
        "run",
        path.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "run 失败：{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(result["schema"], "atlas.computation_result/2");
    assert_eq!(result["status"], "ok");
    assert_eq!(result["outputs"][0]["value"], 3);
    assert_eq!(result["outputs"][1]["value"], 5.0);
    assert_eq!(result["provenance"]["nodes_evaluated"], 3);
}

#[test]
fn unknown_op_is_partial_not_a_failure() {
    let dir = temp_dir("needs");
    let corpus = dir.join("sample.txt");
    fs::write(&corpus, b"one\ntwo\n").unwrap();
    let mut computation = line_computation(corpus.to_str().unwrap());
    computation["id"] = json!("test.mixed");
    computation["nodes"].as_array_mut().unwrap().push(json!({
        "id": "entropy",
        "op": "model.attention_entropy",
        "args": [],
        "params": {"layers": [0]},
        "outputs": [{"name": "entropy", "unit": "nat"}]
    }));
    computation["outputs"].as_array_mut().unwrap().push(json!({
        "id": "o.entropy", "node": "entropy", "port": "entropy",
        "quantity": "model.attention_entropy", "pathway": "attention", "scope": "train",
        "unit": "nat", "estimator": "probe.attention_entropy"
    }));
    let path = dir.join("computation.json");
    write_json(&path, &computation);

    let output = atlas(&["compute", "run", path.to_str().unwrap()]);
    assert!(output.status.success(), "needs_backend 不是运行失败");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "partial");
    assert_eq!(
        result["provenance"]["needs_backend"][0]["op"],
        "model.attention_entropy"
    );
    assert_eq!(result["provenance"]["nodes_evaluated"], 3);
}

#[test]
fn cycles_are_rejected_before_evaluation() {
    let dir = temp_dir("cycle");
    let path = dir.join("computation.json");
    write_json(
        &path,
        &json!({
            "schema": "atlas.computation/1",
            "id": "test.cycle",
            "inputs": [],
            "nodes": [
                {
                    "id": "a", "op": "atlas.add",
                    "args": [{"port": "x", "node": "b", "output": "sum"}],
                    "outputs": [{"name": "sum", "unit": "count"}]
                },
                {
                    "id": "b", "op": "atlas.add",
                    "args": [{"port": "x", "node": "a", "output": "sum"}],
                    "outputs": [{"name": "sum", "unit": "count"}]
                }
            ],
            "outputs": [{
                "id": "o", "node": "a", "port": "sum", "quantity": "loop",
                "pathway": "file", "scope": "train", "unit": "count", "estimator": "test"
            }]
        }),
    );

    let output = atlas(&["compute", "check", path.to_str().unwrap()]);
    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("成环"), "实际输出：{stdout}");
}

fn probe_computation(uri: &str) -> Value {
    json!({
        "schema": "atlas.computation/1",
        "id": "test.dispatch",
        "inputs": [{
            "id": "c0", "role": "corpus", "uri": uri, "format": "text_utf8"
        }],
        "nodes": [
            {
                "id": "lines",
                "op": "corpus.line_count",
                "args": [{"port": "corpus", "input": "c0"}],
                "outputs": [{"name": "count", "unit": "count"}]
            },
            {
                "id": "entropy",
                "op": "probe.constant",
                "args": [],
                "params": {"value": 0.75},
                "outputs": [{"name": "entropy", "unit": "nat"}]
            }
        ],
        "outputs": [
            {
                "id": "o.lines", "node": "lines", "port": "count",
                "quantity": "corpus.line_count", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.internal.corpus.file", "corpus": "c0"
            },
            {
                "id": "o.entropy", "node": "entropy", "port": "entropy",
                "quantity": "probe.constant", "pathway": "probe", "scope": "train",
                "unit": "nat", "estimator": "fixture.probe.constant"
            }
        ]
    })
}

fn fixture_registry(dir: &Path, force_lines: Option<i32>) -> PathBuf {
    let backends = dir.join("backends");
    fs::create_dir_all(&backends).unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external_fixture.py");
    let mut transport = json!({
        "kind": "exec",
        "command": ["$ATLAS_PYTHON", fixture.to_string_lossy()],
        "env": {"ATLAS_EXTERNAL_BACKEND": "fixture"}
    });
    if let Some(lines) = force_lines {
        transport["env"]["ATLAS_FIXTURE_FORCE_LINES"] = json!(lines.to_string());
    }
    write_json(
        &backends.join("fixture.backend.json"),
        &json!({
            "schema": "atlas.backend/1",
            "id": "fixture",
            "kind": "python",
            "transport": transport,
            "capabilities": [
                {"quantity": "corpus.line_count", "pathways": ["file"], "units": ["count"]},
                {"quantity": "probe.constant", "pathways": ["probe"], "units": ["nat"]},
                {"quantity": "corpus.utf8_chars", "pathways": ["file"], "units": ["count"]},
                {"quantity": "corpus.distinct_lines", "pathways": ["file"], "units": ["count"]}
            ]
        }),
    );
    backends
}

#[test]
fn external_backend_fills_gaps_and_agrees_on_shared_values() {
    let dir = temp_dir("backend");
    let backends = fixture_registry(&dir, None);
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, "alpha\nbeta\ngamma\ndelta\n").unwrap();
    let computation = dir.join("computation.json");
    write_json(&computation, &probe_computation(&corpus.to_string_lossy()));
    let dispatch_out = dir.join("dispatch.json");

    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "fixture",
        "--dir",
        backends.to_str().unwrap(),
        "--dispatch-out",
        dispatch_out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ok", "{result}");
    assert_eq!(result["outputs"][0]["value"], 4);
    assert_eq!(result["outputs"][1]["value"], 0.75);
    assert_eq!(result["meta"]["backend"], "fixture");
    assert_eq!(result["meta"]["adopted_outputs"], 1);
    assert_eq!(result["provenance"]["needs_backend"], json!([]));

    let dispatch: Value =
        serde_json::from_str(&fs::read_to_string(&dispatch_out).unwrap()).unwrap();
    assert_eq!(dispatch["schema"], "atlas.computation_dispatch/2");
    assert_eq!(dispatch["resolved"]["lines"]["count"]["value"], 4);
    assert_eq!(dispatch["needs_backend"][0]["node"], "entropy");
}

#[test]
fn external_backend_disagreement_is_an_error() {
    let dir = temp_dir("backend-conflict");
    let backends = fixture_registry(&dir, Some(5));
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, "alpha\nbeta\ngamma\ndelta\n").unwrap();
    let computation = dir.join("computation.json");
    write_json(&computation, &probe_computation(&corpus.to_string_lossy()));

    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--backend",
        "fixture",
        "--dir",
        backends.to_str().unwrap(),
    ]);
    assert_eq!(output.status.code(), Some(1));
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "error");
    assert_eq!(result["outputs"][0]["status"], "error");
    assert!(result["outputs"][0]["reason"]
        .as_str()
        .unwrap()
        .contains("内外结果不一致"));
    assert_eq!(result["meta"]["disagreements"], json!(["o.lines"]));
    assert_eq!(result["outputs"][1]["value"], 0.75);
}

fn write_extra_backend(backends: &Path, id: &str, capabilities: Value) {
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external_fixture.py");
    write_json(
        &backends.join(format!("{id}.backend.json")),
        &json!({
            "schema": "atlas.backend/1",
            "id": id,
            "kind": "python",
            "transport": {
                "kind": "exec",
                "command": ["$ATLAS_PYTHON", fixture.to_string_lossy()],
                "env": {"ATLAS_EXTERNAL_BACKEND": id}
            },
            "capabilities": capabilities
        }),
    );
}

fn line_capability() -> Value {
    json!({"quantity": "corpus.line_count", "pathways": ["file"], "units": ["count"]})
}

fn probe_capability() -> Value {
    json!({"quantity": "probe.constant", "pathways": ["probe"], "units": ["nat"]})
}

#[test]
fn auto_backend_picks_the_unique_full_coverage() {
    let dir = temp_dir("backend-auto");
    let backends = fixture_registry(&dir, None);
    write_extra_backend(&backends, "lineonly", json!([line_capability()]));
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, "alpha\nbeta\ngamma\ndelta\n").unwrap();
    let computation = dir.join("computation.json");
    write_json(&computation, &probe_computation(&corpus.to_string_lossy()));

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
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("唯一全覆盖后端 `fixture`"), "{stderr}");
    let result: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["status"], "ok");
    assert_eq!(result["meta"]["backend"], "fixture");
    assert_eq!(result["outputs"][1]["value"], 0.75);
}

#[test]
fn auto_backend_selects_a_recorded_backend_when_sharding_is_not_declared() {
    let dir = temp_dir("backend-ambiguous");
    let backends = fixture_registry(&dir, None);
    write_extra_backend(
        &backends,
        "fixture2",
        json!([line_capability(), probe_capability()]),
    );
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, "alpha\nbeta\ngamma\ndelta\n").unwrap();
    let computation = dir.join("computation.json");
    write_json(&computation, &probe_computation(&corpus.to_string_lossy()));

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
    assert_eq!(result["meta"]["backend"], "fixture");
    assert_eq!(result["outputs"][1]["value"], 0.75);
}

#[test]
fn explain_grounds_model_selectors_in_computation_inputs() {
    let dir = temp_dir("backend-explain-model");
    let backends = dir.join("backends");
    fs::create_dir_all(&backends).unwrap();
    write_extra_backend(
        &backends,
        "models-only",
        json!([{
            "quantity": "probe.constant",
            "pathways": ["probe"],
            "units": ["nat"],
            "models": [{"uri_prefix": "/models/"}]
        }]),
    );
    write_extra_backend(
        &backends,
        "elsewhere",
        json!([{
            "quantity": "probe.constant",
            "pathways": ["probe"],
            "units": ["nat"],
            "models": [{"uri_prefix": "/elsewhere/"}]
        }]),
    );
    let computation = dir.join("computation.json");
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/1",
            "id": "test.model.ref",
            "inputs": [{
                "id": "m0", "role": "model", "uri": "/models/demo",
                "format": "safetensors"
            }],
            "nodes": [{
                "id": "entropy", "op": "probe.constant", "args": [],
                "params": {"value": 0.5},
                "outputs": [{"name": "entropy", "unit": "nat"}]
            }],
            "outputs": [{
                "id": "o.entropy", "node": "entropy", "port": "entropy",
                "quantity": "probe.constant", "pathway": "probe", "scope": "train",
                "unit": "nat", "estimator": "fixture", "model": "m0"
            }]
        }),
    );

    let output = atlas(&[
        "compute",
        "explain",
        computation.to_str().unwrap(),
        "--dir",
        backends.to_str().unwrap(),
        "--json",
    ]);
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["missing"][0]["candidates"], json!(["models-only"]));
    assert_eq!(report["full_coverage"], json!(["models-only"]));
    let rejected = report["missing"][0]["rejected"].as_array().unwrap();
    assert_eq!(rejected.len(), 1);
    assert_eq!(rejected[0]["backend"], "elsewhere");
    assert!(rejected[0]["reason"]
        .as_str()
        .unwrap()
        .contains("模型不匹配"));
}

#[test]
fn object_declarations_are_checkable() {
    let dir = temp_dir("object-check");
    let model = dir.join("model.json");
    write_json(
        &model,
        &json!({
            "schema": "atlas.model/1",
            "id": "m.demo",
            "identity": {
                "architecture": "gpt2",
                "n_params": {"value": 12, "unit": "count"}
            },
            "visibility": "white"
        }),
    );
    let checked = atlas(&["check", model.to_str().unwrap()]);
    assert!(
        checked.status.success(),
        "atlas check 失败：{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    let stdout = String::from_utf8_lossy(&checked.stdout);
    assert!(stdout.contains("lint:object.model_contract"), "{stdout}");
    assert!(stdout.contains("产物种类 model"), "{stdout}");
    assert!(!stdout.contains("unverified"), "{stdout}");

    let broken = dir.join("broken.json");
    write_json(
        &broken,
        &json!({
            "schema": "atlas.model/1",
            "id": "m.broken",
            "identity": {"n_params": {"value": 12}},
            "visibility": "white"
        }),
    );
    let checked = atlas(&["check", broken.to_str().unwrap()]);
    assert!(!checked.status.success());
    let stdout = String::from_utf8_lossy(&checked.stdout);
    assert!(
        stdout.contains("`value`") && stdout.contains("`unit`"),
        "{stdout}"
    );
}

#[test]
fn structural_objects_are_queryable_end_to_end() {
    let dir = temp_dir("object-run");
    let computation = dir.join("structure.json");
    write_json(
        &computation,
        &json!({
            "schema": "atlas.computation/2",
            "id": "test.structure",
            "objects": [{
                "id": "m",
                "kind": "model",
                "identity": {"modules": ["embed", "block.0", "block.1"]},
                "visibility": "white"
            }],
            "nodes": [
                {
                    "id": "modules",
                    "op": "atlas.object.facet",
                    "level": "l1",
                    "args": [{"port": "model", "object": "m"}],
                    "params": {"facet": "modules"},
                    "outputs": [{"name": "modules", "identity": {"unit": "module", "estimator": "atlas.internal"}}]
                },
                {
                    "id": "count",
                    "op": "atlas.length",
                    "level": "l2",
                    "args": [{"port": "items", "node": "modules", "output": "modules"}],
                    "outputs": [{"name": "count", "identity": {"unit": "count", "estimator": "atlas.internal"}}]
                }
            ],
            "outputs": [{
                "id": "o.modules", "node": "count", "port": "count",
                "quantity": "model.modules", "pathway": "declaration",
                "scope": "not_applicable", "unit": "count",
                "estimator": "atlas.internal", "model": "m"
            }]
        }),
    );
    let out = dir.join("result.json");
    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().unwrap(),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(
        output.status.success(),
        "run 失败：{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(result["status"], "ok");
    assert_eq!(result["outputs"][0]["value"], 3);
}
