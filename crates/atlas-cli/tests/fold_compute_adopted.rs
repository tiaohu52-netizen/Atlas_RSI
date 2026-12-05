//! 折叠闸（W181）：`adopted_outputs` 缺失时，「外部补上」那一行必须显示未知，
//! 不能把「没读到」说成「读到 0 条」。
//!
//! 缺失态在 CLI 上没有可达输入：`atlas_compute::merge` 无条件写入该字段。
//! 第一条用例把「缺失不折成 0」锁成源码契约；第二条用真实 exec 后端确认
//! 有值时打印的是真实条数（不是一律「未知」）。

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
        "atlas-fold-adopted-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_json(path: &Path, value: &Value) {
    fs::write(
        path,
        serde_json::to_string_pretty(value).expect("serialize json"),
    )
    .expect("write json");
}

fn atlas(args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(args)
        .output()
        .expect("run atlas")
}

fn stderr(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

fn probe_computation(uri: &str) -> Value {
    json!({
        "schema": "atlas.computation/1",
        "id": "fold.adopted",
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

fn fixture_registry(dir: &Path) -> PathBuf {
    let backends = dir.join("backends");
    fs::create_dir_all(&backends).expect("create backends");
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/external_fixture.py");
    assert!(fixture.is_file(), "缺少夹具：{}", fixture.display());
    write_json(
        &backends.join("fixture.backend.json"),
        &json!({
            "schema": "atlas.backend/1",
            "id": "fixture",
            "kind": "python",
            "transport": {
                "kind": "exec",
                "command": ["$ATLAS_PYTHON", fixture.to_string_lossy()],
                "env": {"ATLAS_EXTERNAL_BACKEND": "fixture"}
            },
            "capabilities": [
                {"quantity": "corpus.line_count", "pathways": ["file"], "units": ["count"]},
                {"quantity": "probe.constant", "pathways": ["probe"], "units": ["nat"]}
            ]
        }),
    );
    backends
}

/// 缺失态：条数只能来自 meta 的 `adopted_outputs`；键缺失就是未知，不能落回 0。
#[test]
fn backend_completion_does_not_fold_missing_adopted_outputs_to_zero() {
    let source = fs::read_to_string(Path::new(env!("CARGO_MANIFEST_DIR")).join("src/compute.rs"))
        .expect("读 src/compute.rs");
    let start = source
        .find("fn run_with_backend")
        .expect("compute.rs 里应有 run_with_backend");
    let end = start
        + source[start..]
            .find("fn record_cache")
            .expect("run_with_backend 之后应有 record_cache");
    let body = &source[start..end];
    assert!(
        body.contains("adopted_outputs"),
        "打印条数应读 meta.adopted_outputs：{body}"
    );
    assert!(
        !body.contains("unwrap_or(0)"),
        "adopted_outputs 缺失被折成 0：{body}"
    );
    assert!(
        body.contains("未知"),
        "adopted_outputs 缺失时必须显示未知：{body}"
    );
}

/// 有值态：真实 exec 后端补上 1 条输出，打印的必须是 1，且结果里保留该事实。
#[test]
fn backend_completion_reports_the_adopted_count_when_present() {
    let dir = temp_dir("count");
    let backends = fixture_registry(&dir);
    let corpus = dir.join("corpus.txt");
    fs::write(&corpus, "alpha\nbeta\ngamma\ndelta\n").expect("write corpus");
    let computation = dir.join("computation.json");
    write_json(&computation, &probe_computation(corpus.to_str().expect("utf-8")));

    let output = atlas(&[
        "compute",
        "run",
        computation.to_str().expect("utf-8"),
        "--backend",
        "fixture",
        "--dir",
        backends.to_str().expect("utf-8"),
    ]);
    let err = stderr(&output);
    assert!(output.status.success(), "stderr: {err}");
    assert!(err.contains("外部补上 1 条输出"), "stderr: {err}");
    let result: Value = serde_json::from_slice(&output.stdout).expect("结果 JSON");
    assert_eq!(result["meta"]["adopted_outputs"], 1, "{result}");
}
