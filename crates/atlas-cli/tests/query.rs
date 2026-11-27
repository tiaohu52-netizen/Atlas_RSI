//! `atlas query` 的端到端闸：单一二进制 + 真实语料 + 真实数字。
//!
//! 覆盖部分绑定的四种模式（bound / domain / interval / free）、数值目标对解集
//! 的收缩、连续反演、结果自检与查询契约在 `atlas check` 里的识别。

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
    let dir =
        std::env::temp_dir().join(format!("atlas-cli-query-{tag}-{}-{n}", std::process::id()));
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

/// 两份真实语料：4 行 23 字节 / 5 行 30 字节。
fn corpora(dir: &Path) -> (String, String) {
    let first = dir.join("four_lines.txt");
    let second = dir.join("five_lines.txt");
    fs::write(&first, b"alpha\nbeta\ngamma\ndelta\n").unwrap();
    fs::write(&second, b"alpha\nbeta\ngamma\ndelta\nepsilo\n").unwrap();
    assert_eq!(fs::metadata(&first).unwrap().len(), 23);
    assert_eq!(fs::metadata(&second).unwrap().len(), 30);
    assert_eq!(
        fs::read_to_string(&first).unwrap().lines().count(),
        4,
        "语料一必须是 4 行"
    );
    assert_eq!(
        fs::read_to_string(&second).unwrap().lines().count(),
        5,
        "语料二必须是 5 行"
    );
    (
        first.to_string_lossy().to_string(),
        second.to_string_lossy().to_string(),
    )
}

/// 字节数 / 行数 / 字节每行；默认按第一份语料绑定。
fn bytes_per_line_computation(uri: &str) -> Value {
    json!({
        "schema": "atlas.computation/1",
        "id": "test.query.lines",
        "inputs": [{
            "id": "c0", "role": "corpus", "uri": uri, "format": "text_utf8"
        }],
        "nodes": [
            {
                "id": "bytes",
                "op": "corpus.utf8_bytes",
                "args": [{"port": "corpus", "input": "c0"}],
                "outputs": [{"name": "count", "unit": "count"}]
            },
            {
                "id": "lines",
                "op": "corpus.line_count",
                "args": [{"port": "corpus", "input": "c0"}],
                "outputs": [{"name": "count", "unit": "count"}]
            },
            {
                "id": "bpl",
                "op": "atlas.ratio",
                "args": [
                    {"port": "x", "node": "bytes", "output": "count"},
                    {"port": "y", "node": "lines", "output": "count"}
                ],
                "outputs": [{"name": "ratio", "unit": "ratio"}]
            }
        ],
        "outputs": [
            {
                "id": "o.bytes", "node": "bytes", "port": "count",
                "quantity": "corpus.utf8_bytes", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.internal.corpus.file", "corpus": "c0"
            },
            {
                "id": "o.lines", "node": "lines", "port": "count",
                "quantity": "corpus.line_count", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.internal.corpus.file", "corpus": "c0"
            },
            {
                "id": "o.bpl", "node": "bpl", "port": "ratio",
                "quantity": "corpus.bytes_per_line", "pathway": "file", "scope": "train",
                "unit": "ratio", "estimator": "atlas.compute.atlas.ratio", "corpus": "c0"
            }
        ],
        "provenance": {"authored_by": "test", "reason": "端到端"}
    })
}

fn domain_query(first: &str, second: &str) -> Value {
    json!({
        "schema": "atlas.query/1",
        "id": "test.query.domain",
        "computation": bytes_per_line_computation(first),
        "bindings": [{
            "kind": "domain",
            "input": "c0",
            "candidates": [
                {"uri": first, "format": "text_utf8"},
                {"uri": second, "format": "text_utf8"}
            ]
        }],
        "targets": [],
        "limits": {"max_assignments": 8},
        "provenance": {"authored_by": "test"}
    })
}

fn run_query(dir: &Path, query: &Value) -> Value {
    let path = dir.join("query.json");
    write_json(&path, query);
    let output = atlas(&["query", "run", path.to_str().unwrap()]);
    assert!(
        output.status.success(),
        "query run 失败：{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

fn output_of<'a>(result: &'a Value, id: &str) -> &'a Value {
    result["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["output"] == id)
        .unwrap_or_else(|| panic!("结果里缺输出 {id}"))
}

/// `y = 2*x + 1`：连续反演由 y 区间得到 x 区间，不采样、不枚举。
fn affine_inversion_query() -> Value {
    json!({
        "schema": "atlas.query/1",
        "id": "test.query.affine",
        "computation": {
            "schema": "atlas.computation/1",
            "id": "test.affine",
            "inputs": [{"id": "x", "role": "variable", "unit": "count", "value": 1.0}],
            "nodes": [{
                "id": "y", "op": "atlas.affine",
                "args": [{"port": "x", "input": "x"}],
                "params": {"a": 2.0, "b": 1.0},
                "outputs": [{"name": "value", "unit": "count"}]
            }],
            "outputs": [{
                "id": "o.y", "node": "y", "port": "value",
                "quantity": "affine", "pathway": "file", "scope": "train",
                "unit": "count", "estimator": "atlas.internal.atlas.affine"
            }],
            "provenance": {"authored_by": "test", "reason": "区间反演"}
        },
        "bindings": [{"kind": "free", "input": "x"}],
        "targets": [{
            "output": "o.y", "op": "in_interval",
            "low": 10.0, "high": 20.0, "unit": "count"
        }],
        "limits": {"max_assignments": 8}
    })
}

#[test]
fn free_numeric_input_is_inverted_from_the_target_interval() {
    let dir = temp_dir("invert");
    let result = run_query(&dir, &affine_inversion_query());

    assert_eq!(result["status"], "partial");
    assert_eq!(result["provenance"]["solver"], "interval_propagation");
    let y = output_of(&result, "o.y");
    assert_eq!(y["kind"], "interval");
    assert_eq!(y["min"], 10.0);
    assert_eq!(y["max"], 20.0);

    let state = &result["identifiability"]["bindings"][0];
    assert_eq!(state["kind"], "free");
    assert_eq!(state["identified"], false);
    let low = state["low"].as_f64().unwrap();
    let high = state["high"].as_f64().unwrap();
    assert!((low - 4.5).abs() < 1e-12, "{low}");
    assert!((high - 9.5).abs() < 1e-12, "{high}");
    assert_eq!(result["identifiability"]["identified"], false);

    // 结果本身要能通过自检闸。
    let path = dir.join("result.json");
    write_json(&path, &result);
    let checked = atlas(&["check", path.to_str().unwrap()]);
    assert!(
        checked.status.success(),
        "{}",
        String::from_utf8_lossy(&checked.stderr)
    );
}

#[test]
fn domain_binding_without_target_yields_the_full_set() {
    let dir = temp_dir("domain");
    let (first, second) = corpora(&dir);
    let result = run_query(&dir, &domain_query(&first, &second));

    assert_eq!(result["schema"], "atlas.query_result/1");
    assert_eq!(result["status"], "ok");
    let bytes = output_of(&result, "o.bytes");
    assert_eq!(bytes["kind"], "set");
    assert_eq!(bytes["values"], json!([23, 30]));
    let lines = output_of(&result, "o.lines");
    assert_eq!(lines["values"], json!([4, 5]));
    let bpl = output_of(&result, "o.bpl");
    assert_eq!(bpl["kind"], "set");
    assert_eq!(bpl["values"], json!([5.75, 6.0]));
    assert_eq!(bpl["min"], 5.75);
    assert_eq!(bpl["max"], 6.0);
    assert_eq!(result["provenance"]["assignments_total"], 2);
}

#[test]
fn interval_target_pins_one_candidate() {
    let dir = temp_dir("interval");
    let (first, second) = corpora(&dir);
    let mut query = domain_query(&first, &second);
    query["targets"] = json!([{
        "output": "o.bpl",
        "op": "in_interval",
        "low": 5.9,
        "high": 6.1,
        "unit": "ratio"
    }]);
    let result = run_query(&dir, &query);

    assert_eq!(result["status"], "ok");
    assert_eq!(output_of(&result, "o.bytes")["value"], 30);
    assert_eq!(output_of(&result, "o.lines")["value"], 5);
    let bpl = output_of(&result, "o.bpl");
    assert_eq!(bpl["kind"], "point");
    assert_eq!(bpl["value"], 6.0);

    let state = &result["identifiability"]["bindings"][0];
    assert_eq!(state["kind"], "domain");
    assert_eq!(state["identified"], true);
    assert_eq!(state["remaining"].as_array().unwrap().len(), 1);
    assert_eq!(result["identifiability"]["identified"], true);
}

#[test]
fn eq_target_outside_every_candidate_is_empty() {
    let dir = temp_dir("empty");
    let (first, second) = corpora(&dir);
    let mut query = domain_query(&first, &second);
    query["targets"] = json!([{
        "output": "o.bpl",
        "op": "eq",
        "value": 7.0,
        "tolerance": 0.0,
        "unit": "ratio"
    }]);
    let result = run_query(&dir, &query);

    assert_eq!(result["status"], "empty");
    let bpl = output_of(&result, "o.bpl");
    assert_eq!(bpl["kind"], "empty");
    assert!(bpl["reason"].as_str().unwrap_or("").contains("target"));
    assert_eq!(result["provenance"]["assignments_surviving"], 0);
}

#[test]
fn free_binding_turns_dependent_outputs_into_a_region() {
    let dir = temp_dir("free");
    let (first, second) = corpora(&dir);
    let mut query = domain_query(&first, &second);
    query["bindings"] = json!([{"kind": "free", "input": "c0"}]);
    let result = run_query(&dir, &query);

    let bpl = output_of(&result, "o.bpl");
    assert_eq!(bpl["kind"], "region");
    assert!(bpl["reason"].as_str().unwrap_or("").contains("free"));
    assert_eq!(result["identifiability"]["identified"], false);
    assert_eq!(result["identifiability"]["free_inputs"], json!(["c0"]));
    let state = &result["identifiability"]["bindings"][0];
    assert_eq!(state["kind"], "free");
    assert_eq!(state["identified"], false);
    assert_eq!(state["reason"], "unbounded");
}

#[test]
fn check_rejects_duplicate_binding_wrong_unit_and_zero_budget() {
    let dir = temp_dir("check-fail");
    let (first, second) = corpora(&dir);
    let base = domain_query(&first, &second);

    let cases = [
        (
            "duplicate",
            {
                let mut query = base.clone();
                let bindings = query["bindings"].as_array().unwrap();
                query["bindings"] = json!([bindings[0].clone(), bindings[0].clone()]);
                query
            },
            "重复绑定",
        ),
        (
            "unit",
            {
                let mut query = base.clone();
                query["targets"] = json!([{
                    "output": "o.bpl",
                    "op": "eq",
                    "value": 6.0,
                    "tolerance": 0.0,
                    "unit": "count"
                }]);
                query
            },
            "单位",
        ),
        (
            "budget",
            {
                let mut query = base.clone();
                query["limits"] = json!({"max_assignments": 0});
                query
            },
            "max_assignments",
        ),
    ];

    for (tag, query, needle) in cases {
        let path = dir.join(format!("{tag}.json"));
        write_json(&path, &query);
        let output = atlas(&["query", "check", path.to_str().unwrap()]);
        assert!(!output.status.success(), "{tag} 应退出 1");
        assert_eq!(output.status.code(), Some(1), "{tag} 的退出码应为 1");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains(needle), "{tag} 输出：{stdout}");
    }

    let path = dir.join("duplicate.json");
    let output = atlas(&["query", "check", path.to_str().unwrap(), "--json"]);
    assert!(!output.status.success());
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["ok"], false);
    assert_eq!(report["checks"][0]["name"], "query.semantic_contract");
}

#[test]
fn atlas_check_recognizes_the_query_contract() {
    let dir = temp_dir("atlas-check");
    let (first, second) = corpora(&dir);
    let query = domain_query(&first, &second);
    let path = dir.join("query.json");
    write_json(&path, &query);

    let checked = atlas(&["check", path.to_str().unwrap()]);
    assert!(
        checked.status.success(),
        "atlas check 失败：{}",
        String::from_utf8_lossy(&checked.stderr)
    );
    let stdout = String::from_utf8_lossy(&checked.stdout);
    assert!(stdout.contains("lint:query.semantic_contract"), "{stdout}");
    assert!(!stdout.contains("unverified"), "{stdout}");
    assert!(stdout.contains("产物种类 query"), "{stdout}");

    let result_path = dir.join("result.json");
    let run = atlas(&[
        "query",
        "run",
        path.to_str().unwrap(),
        "--out",
        result_path.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let result = atlas(&["check", result_path.to_str().unwrap()]);
    assert!(result.status.success());
    let stdout = String::from_utf8_lossy(&result.stdout);
    assert!(
        stdout.contains("lint:query.result_semantic_contract"),
        "{stdout}"
    );
    assert!(stdout.contains("产物种类 query_result"), "{stdout}");
}
