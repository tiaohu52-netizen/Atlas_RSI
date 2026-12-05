//! 折叠闸：缺失 / 取不到的值不得显示成 0、no 或一个假时间戳。
//!
//! 每条断言都跑真实的 `atlas` 二进制，输入可从 CLI 构造，输出是对外的契约。

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

fn atlas_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_atlas"))
}

/// 每个测试独立目录，避免并发写同名文件。
fn temp_dir(tag: &str) -> PathBuf {
    static COUNTER: AtomicUsize = AtomicUsize::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!("atlas-fold-{tag}-{}-{n}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn write_file(dir: &Path, name: &str, text: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = std::fs::File::create(&path).expect("create file");
    file.write_all(text.as_bytes()).expect("write file");
    path
}

fn run(args: &[&str]) -> Output {
    Command::new(atlas_bin())
        .args(args)
        .output()
        .expect("run atlas")
}

fn stdout(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).to_string()
}

fn plan_json(nodes: &str, meta: &str) -> String {
    format!(r#"{{"schema":"atlas.observation_graph/1","id":"fold","meta":{meta},"nodes":[{nodes}]}}"#)
}

/// 同一个节点只有一个端口时，`NodeArg.output` 为空表示「该节点唯一输出」。
/// 那条引用是**真实的消费**：闭包规则据此判「不算孤儿」。
/// `explain` 必须给出同一个事实，而不是把它算成「0 个消费方」。
#[test]
fn explain_counts_argument_without_output_as_consumer_of_the_sole_port() {
    let dir = temp_dir("explain-sole-port");
    let body = plan_json(
        &format!(
            "{},{}",
            r#"{"id":"a","op":"observe.activation_norm","level":"l1",
                "target":{"kind":"module","value":"blocks.0.attn"},
                "outputs":[{"name":"value","identity":{"unit":"norm","estimator":"mean"}}]}"#,
            r#"{"id":"down","op":"atlas.ratio","level":"l2",
                "args":[{"port":"x","node":"a"}],
                "outputs":[{"name":"ratio","identity":{"unit":"ratio","estimator":"q"}}]}"#
        ),
        r#"{"primary_outputs":["down"]}"#,
    );
    let path = write_file(&dir, "plan.json", &body);

    let check = run(&["observe", "check", path.to_str().expect("utf-8")]);
    assert!(
        check.status.success(),
        "闭包判定与 explain 不一致，check stdout: {}",
        stdout(&check)
    );

    let text = stdout(&run(&["observe", "explain", path.to_str().expect("utf-8")]));
    assert!(text.contains("消费方 1"), "stdout: {text}");

    let doc: serde_json::Value = serde_json::from_str(&stdout(&run(&[
        "observe",
        "explain",
        path.to_str().expect("utf-8"),
        "--json",
    ])))
    .expect("explain --json 是 JSON");
    let port = &doc["nodes"][0]["ports"][0];
    assert_eq!(port["name"], "value", "{port}");
    assert_eq!(port["consumed_by"], serde_json::json!(["down"]), "{port}");
}

/// 引用写了节点、但节点有多个端口：这条引用落不到具体端口。
/// 那是「消费方未知」，不是「0 个消费方」。
#[test]
fn explain_reports_unknown_consumer_when_reference_names_no_port() {
    let dir = temp_dir("explain-unknown");
    let body = plan_json(
        &format!(
            "{},{}",
            r#"{"id":"a","op":"observe.activation_norm","level":"l1",
                "target":{"kind":"module","value":"blocks.0.attn"},
                "outputs":[{"name":"p1","kind":"side"},{"name":"p2","kind":"side"}]}"#,
            r#"{"id":"down","op":"atlas.ratio","level":"l2",
                "args":[{"port":"x","node":"a"}],
                "outputs":[{"name":"r","kind":"side"}]}"#
        ),
        "{}",
    );
    let path = write_file(&dir, "plan.json", &body);

    let doc: serde_json::Value = serde_json::from_str(&stdout(&run(&[
        "observe",
        "explain",
        path.to_str().expect("utf-8"),
        "--json",
    ])))
    .expect("explain --json 是 JSON");
    let ports = doc["nodes"][0]["ports"].as_array().expect("ports");
    assert_eq!(ports.len(), 2, "{doc}");
    for port in ports {
        assert_eq!(port["consumed_by"], serde_json::Value::Null, "{port}");
    }

    let text = stdout(&run(&["observe", "explain", path.to_str().expect("utf-8")]));
    assert!(text.contains("消费方 未知"), "stdout: {text}");
}

/// 跟随符号链接的 stat 拿到 ELOOP：文件在不在无法判定。
/// 那是「未知」，不是「没有这个文件」。
#[cfg(unix)]
#[test]
fn foundry_inspect_marks_unreadable_file_as_unknown_instead_of_no() {
    let root = temp_dir("foundry-unknown");
    let artifacts = root.join("artifacts");
    let art = artifacts.join("fictional");
    std::fs::create_dir_all(&art).expect("create artifact");
    write_file(
        &art,
        "config.json",
        r#"{"architectures":["LlamaForCausalLM"],"model_type":"llama","hidden_size":64,"num_hidden_layers":2,"vocab_size":128}"#,
    );
    write_file(&art, "planted.safetensors", "");
    // 自指链接：stat 跟随它自己，内核返回 ELOOP。
    std::os::unix::fs::symlink("model.safetensors", art.join("model.safetensors"))
        .expect("symlink loop");

    let dir_arg = artifacts.to_str().expect("utf-8");
    let art_arg = art.to_str().expect("utf-8");
    let text = stdout(&run(&["foundry", "inspect", art_arg, "--dir", dir_arg]));
    assert!(text.contains("model=unknown"), "stdout: {text}");
    assert!(text.contains("planted=yes"), "stdout: {text}");
    assert!(!text.contains("model=no"), "stdout: {text}");
    assert!(text.contains("tokenizer=no"), "stdout: {text}");

    let doc: serde_json::Value = serde_json::from_str(&stdout(&run(&[
        "foundry",
        "inspect",
        art_arg,
        "--dir",
        dir_arg,
        "--json",
    ])))
    .expect("foundry inspect --json 是 JSON");
    assert_eq!(doc["files"]["model"], serde_json::Value::Null, "{doc}");
    assert_eq!(doc["files"]["planted"], serde_json::json!(true), "{doc}");
    assert_eq!(doc["files"]["tokenizer"], serde_json::json!(false), "{doc}");
}
