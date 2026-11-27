//! `atlas observe` 的端到端测试：契约、闭包、预算切分、事件聚合。
//!
//! 这些测试只碰文件与字符串，不加载模型、不需要 GPU。

use std::io::Write;
use std::process::Command;

fn atlas_bin() -> std::path::PathBuf {
    std::path::PathBuf::from(env!("CARGO_BIN_EXE_atlas"))
}

/// 每个测试独立目录，避免并发写同名文件。
fn temp_dir(tag: &str) -> std::path::PathBuf {
    static COUNTER: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "atlas-observe-test-{tag}-{}-{n}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(dir: &std::path::Path, name: &str, text: &str) -> std::path::PathBuf {
    let path = dir.join(name);
    let mut file = std::fs::File::create(&path).expect("create file");
    file.write_all(text.as_bytes()).expect("write file");
    path
}

fn plan_json(nodes: &str) -> String {
    format!(
        r#"{{"schema": "atlas.observation_graph/1", "id": "test", "nodes": [{}]}}"#,
        nodes
    )
}

/// 一个合法的 L1 节点：有 target，端口是 side（合法 sink）。
fn side_node(id: &str) -> String {
    format!(
        r#"{{"id": "{id}", "op": "observe.activation_norm", "level": "l1",
  "target": {{"kind": "module", "value": "blocks.0.attn"}},
  "outputs": [{{"name": "value", "identity": {{"unit": "norm", "estimator": "mean"}}, "kind": "side"}}]}}"#
    )
}

/// 一个 primary 端口节点：用于孤儿规则。
fn primary_node(id: &str) -> String {
    format!(
        r#"{{"id": "{id}", "op": "observe.activation_norm", "level": "l1",
  "target": {{"kind": "module", "value": "blocks.0.attn"}},
  "outputs": [{{"name": "value", "identity": {{"unit": "norm", "estimator": "mean"}}}}]}}"#
    )
}

fn run(args: &[&str]) -> std::process::Output {
    Command::new(atlas_bin())
        .args(args)
        .output()
        .expect("运行 atlas 二进制")
}

fn stdout(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn stderr(out: &std::process::Output) -> String {
    String::from_utf8_lossy(&out.stderr).to_string()
}

// ---------------------------------------------------------------- 契约与闭包
#[test]
fn side_sink_single_node_passes() {
    let dir = temp_dir("side-sink");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let out = run(&["observe", "check", path.to_str().unwrap(), "--json"]);
    let text = stdout(&out);
    assert!(out.status.success(), "stdout: {text}");
    assert!(text.contains("\"ok\": true"), "stdout: {text}");
}

#[test]
fn primary_orphan_in_multi_node_plan_is_rejected() {
    let dir = temp_dir("orphan");
    let body = format!(
        r#"{{"schema":"atlas.observation_graph/1","id":"p","nodes":[{},{}]}}"#,
        primary_node("a"),
        primary_node("b")
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    let text = stdout(&out);
    assert!(!out.status.success(), "stdout: {text}");
    assert!(text.contains("observe.orphan_value"), "stdout: {text}");
}

#[test]
fn orphan_check_can_be_skipped_explicitly() {
    let dir = temp_dir("no-closure");
    let body = format!(
        r#"{{"schema":"atlas.observation_graph/1","id":"p","nodes":[{},{}]}}"#,
        primary_node("a"),
        primary_node("b")
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap(), "--no-closure"]);
    assert!(out.status.success(), "stdout: {}", stdout(&out));
}

#[test]
fn l1_without_target_is_rejected() {
    let dir = temp_dir("l1-no-target");
    let body = plan_json(
        r#"{"id":"a","op":"observe.activation_norm","level":"l1",
            "outputs":[{"name":"value","kind":"side"}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn l2_with_target_is_rejected() {
    let dir = temp_dir("l2-target");
    let body = plan_json(
        r#"{"id":"a","op":"atlas.add","level":"l2",
            "target":{"kind":"module","value":"m"},
            "outputs":[{"name":"value","identity":{"unit":"count","estimator":"sum"},"kind":"side"}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn transform_with_state_is_rejected() {
    let dir = temp_dir("transform-state");
    let body = plan_json(
        r#"{"id":"a","op":"observe.write","level":"l1","mode":"transform",
            "target":{"kind":"module","value":"m"},
            "state":{"id":"s","dtype":"f32","shape":[4]},
            "outputs":[{"name":"value","identity":{"unit":"scalar","estimator":"e"},"kind":"side"}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn duplicate_node_id_is_rejected() {
    let dir = temp_dir("dup");
    let body = plan_json(&format!("{},{}", side_node("dup"), side_node("dup")));
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn zero_sampling_count_is_rejected() {
    let dir = temp_dir("sampling");
    let body = plan_json(
        r#"{"id":"a","op":"observe.activation_norm","level":"l1",
            "target":{"kind":"module","value":"m"},
            "sampling":{"method":"random","count":0},
            "outputs":[{"name":"value","identity":{"unit":"norm","estimator":"mean"},"kind":"side"}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn empty_state_shape_is_rejected() {
    let dir = temp_dir("state-shape");
    let body = plan_json(
        r#"{"id":"a","op":"observe.activation_norm","level":"l1",
            "target":{"kind":"module","value":"m"},
            "state":{"id":"s","dtype":"f32","shape":[]},
            "outputs":[{"name":"value","identity":{"unit":"norm","estimator":"mean"},"kind":"side"}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert!(!out.status.success());
}

#[test]
fn event_port_with_dimension_unit_is_rejected() {
    let dir = temp_dir("event-unit");
    let body = plan_json(
        r#"{"id":"a","op":"observe.spike","level":"l1",
            "target":{"kind":"module","value":"m"},
            "outputs":[{"name":"spike","kind":"event","identity":{"unit":"nll","estimator":"e"}}]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    let text = stdout(&out);
    assert!(!out.status.success(), "stdout: {text}");
    assert!(text.contains("不是测量量"), "stdout: {text}");
}

#[test]
fn side_event_artifact_ports_are_legal_sinks() {
    let dir = temp_dir("all-sinks");
    let body = plan_json(&format!(
        r#"{},
           {{"id":"evt","op":"observe.spike","level":"l1",
             "target":{{"kind":"module","value":"m"}},
             "outputs":[{{"name":"spike","kind":"event"}}]}},
           {{"id":"art","op":"observe.dump","level":"l1",
             "target":{{"kind":"module","value":"m"}},
             "outputs":[{{"name":"dump","kind":"artifact"}}]}}"#,
        side_node("side")
    ));
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    let text = stdout(&out);
    assert!(out.status.success(), "stdout: {text}");
    assert!(!text.contains("observe.orphan_value"), "stdout: {text}");
}

#[test]
fn unknown_plan_schema_is_a_usage_error() {
    let dir = temp_dir("bad-schema");
    let body = r#"{"schema":"atlas.observation_graph/2","id":"p","nodes":[]}"#;
    let path = write_file(&dir, "plan.json", body);
    let out = run(&["observe", "check", path.to_str().unwrap()]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

// ------------------------------------------------------------- plan 规范化
#[test]
fn plan_truncation_is_visible_in_meta() {
    let dir = temp_dir("truncate");
    let body = plan_json(&format!("{},{}", side_node("a"), side_node("b")));
    let path = write_file(&dir, "plan.json", &body);
    let out_path = dir.join("normalized.json");
    let out = run(&[
        "observe",
        "plan",
        path.to_str().unwrap(),
        "--max-nodes",
        "1",
        "--out",
        out_path.to_str().unwrap(),
    ]);
    assert!(out.status.success(), "stdout: {}", stdout(&out));
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).expect("读规范化计划"))
            .expect("规范化计划是 JSON");
    assert_eq!(doc["meta"]["truncated"], true, "{doc}");
    assert_eq!(doc["meta"]["dropped_nodes"].as_array().unwrap().len(), 1);
    assert_eq!(doc["nodes"].as_array().unwrap().len(), 1);
}

#[test]
fn plan_rejects_max_nodes_zero() {
    let dir = temp_dir("max-zero");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let out = run(&[
        "observe",
        "plan",
        path.to_str().unwrap(),
        "--max-nodes",
        "0",
    ]);
    assert_eq!(out.status.code(), Some(2), "stderr: {}", stderr(&out));
}

// ------------------------------------------------------------------ explain
#[test]
fn explain_reports_target_and_consumer() {
    let dir = temp_dir("explain");
    let body = plan_json(&format!(
        r#"{},
           {{"id":"down","op":"atlas.ratio","level":"l2",
             "args":[{{"port":"x","node":"a","output":"value"}}],
             "outputs":[{{"name":"ratio","identity":{{"unit":"ratio","estimator":"q"}}}}]}}"#,
        primary_node("a")
    ));
    let path = write_file(&dir, "plan.json", &body);
    let out = run(&["observe", "explain", path.to_str().unwrap(), "--json"]);
    let text = stdout(&out);
    assert!(text.contains("module:blocks.0.attn"), "stdout: {text}");
    assert!(text.contains("\"consumed_by\""), "stdout: {text}");
}

// ------------------------------------------------------------------- record
#[test]
fn record_derives_ok_and_writes_observation() {
    let dir = temp_dir("record-ok");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"a\",\"value\":1.5,\"unit\":\"norm\",\"sample_count\":2}\n",
    );
    let out_path = dir.join("observation.json");
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
        "--out",
        out_path.to_str().unwrap(),
        "--json",
    ]);
    let text = stdout(&out);
    assert!(out.status.success(), "stdout: {text}");
    assert!(text.contains("\"status\": \"ok\""), "stdout: {text}");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).expect("读观测产物"))
            .expect("观测产物是 JSON");
    assert_eq!(doc["schema"], "atlas.observation/1");
    assert_eq!(doc["plan"], "test");
    assert_eq!(doc["events"].as_array().unwrap().len(), 1);
    assert_eq!(doc["events"][0]["sample_count"], 2);
    assert_eq!(doc["provenance"]["nodes_reported"], 1);
}

// R12 回归：线上 sample_count 为 null / 缺省时不得把整行判 broken，
// 而是按 atlas.observation/1 的声明映射为 0（「0 = 未声明」）；显式值原样保留。
// 判别力：null→0 与缺省→0 是本次修复边界，显式 2→2 防止「一律补 0」的过度修正。
#[test]
fn record_null_or_absent_sample_count_maps_to_undeclared_zero() {
    let dir = temp_dir("record-sample-count-null");
    let path = write_file(
        &dir,
        "plan.json",
        &plan_json(&format!(
            "{},{},{}",
            side_node("a"),
            side_node("b"),
            side_node("c")
        )),
    );
    // 三个不同节点各一条终态事件（终态唯一契约）：null / 缺省 / 显式 2。
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"a\",\"value\":1.5,\"unit\":\"norm\",\"sample_count\":null}\n\
         {\"node\":\"b\",\"value\":2.5,\"unit\":\"norm\"}\n\
         {\"node\":\"c\",\"value\":3.5,\"unit\":\"norm\",\"sample_count\":2}\n",
    );
    let out_path = dir.join("observation.json");
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
        "--out",
        out_path.to_str().unwrap(),
        "--json",
    ]);
    let text = stdout(&out);
    assert!(out.status.success(), "stdout: {text}");
    let doc: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&out_path).expect("读观测产物"))
            .expect("观测产物是 JSON");
    let events = doc["events"].as_array().expect("events 是数组");
    assert_eq!(events.len(), 3, "null/缺省不得丢行: {text}");
    assert_eq!(events[0]["node"], "a");
    assert_eq!(events[0]["sample_count"], 0, "null → 0（未声明）");
    assert_eq!(events[1]["node"], "b");
    assert_eq!(events[1]["sample_count"], 0, "缺省 → 0（未声明）");
    assert_eq!(events[2]["node"], "c");
    assert_eq!(events[2]["sample_count"], 2, "显式样本数原样保留");
}

#[test]
fn record_pending_never_collapses_to_missing() {
    let dir = temp_dir("record-pending");
    let path = write_file(
        &dir,
        "plan.json",
        &plan_json(&format!("{},{}", side_node("a"), side_node("b"))),
    );
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"a\",\"value\":1.0,\"unit\":\"norm\"}\n\
         {\"node\":\"b\",\"status\":\"pending\",\"progress\":\"running\",\"reason\":\"streaming\"}\n",
    );
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
        "--json",
    ]);
    let text = stdout(&out);
    assert!(text.contains("\"status\": \"running\""), "stdout: {text}");
}

#[test]
fn record_rejects_unknown_node_and_value_on_non_ok() {
    let dir = temp_dir("record-bad");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"ghost\",\"value\":1.0,\"unit\":\"norm\"}\n\
         {\"node\":\"a\",\"status\":\"missing\",\"value\":1.0,\"reason\":\"x\"}\n",
    );
    let out_path = dir.join("observation.json");
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
        "--out",
        out_path.to_str().unwrap(),
    ]);
    let text = stdout(&out);
    assert!(!out.status.success(), "stdout: {text}");
    assert!(text.contains("计划外的节点"), "stdout: {text}");
    assert!(text.contains("却带 value"), "stdout: {text}");
    assert!(!out_path.exists(), "失败时不得落盘半份产物");
}

#[test]
fn record_rejects_ok_without_unit() {
    let dir = temp_dir("record-no-unit");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let events = write_file(&dir, "events.ndjson", "{\"node\":\"a\",\"value\":1.0}\n");
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
    ]);
    let text = stdout(&out);
    assert!(!out.status.success(), "stdout: {text}");
    assert!(text.contains("unit"), "stdout: {text}");
}

#[test]
fn record_rejects_duplicate_terminal_record() {
    let dir = temp_dir("record-dup");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"a\",\"value\":1.0,\"unit\":\"norm\"}\n\
         {\"node\":\"a\",\"value\":2.0,\"unit\":\"norm\"}\n",
    );
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
    ]);
    let text = stdout(&out);
    assert!(!out.status.success(), "stdout: {text}");
    assert!(text.contains("终态记录重复"), "stdout: {text}");
}

#[test]
fn record_strict_fails_on_non_ok_terminal() {
    let dir = temp_dir("record-strict");
    let path = write_file(&dir, "plan.json", &plan_json(&side_node("a")));
    let events = write_file(
        &dir,
        "events.ndjson",
        "{\"node\":\"a\",\"status\":\"needs_backend\",\"reason\":\"没有该算子\"}\n",
    );
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
        "--strict",
    ]);
    assert_eq!(out.status.code(), Some(1), "stdout: {}", stdout(&out));
}

#[test]
fn record_refuses_an_invalid_plan_without_reading_events() {
    let dir = temp_dir("record-bad-plan");
    let body = plan_json(&format!("{},{}", primary_node("a"), primary_node("b")));
    let path = write_file(&dir, "plan.json", &body);
    let events = write_file(&dir, "events.ndjson", "{\"node\":\"a\"}\n");
    let out = run(&[
        "observe",
        "record",
        path.to_str().unwrap(),
        "--events",
        events.to_str().unwrap(),
    ]);
    assert_eq!(out.status.code(), Some(1), "stdout: {}", stdout(&out));
}

// ------------------------------------------------------------- schema 注册表
#[test]
fn registry_lists_observe_kinds_and_keeps_selfmeasure_plan() {
    let out = run(&["schema", "--list"]);
    let text = stdout(&out);
    assert!(text.contains("observation_graph"), "stdout: {text}");
    assert!(
        text.lines()
            .any(|line| line.starts_with("observation_plan\tatlas.observation_plan/1")),
        "selfmeasure 的观测计划不应被 observe 抢走：{text}"
    );
}
