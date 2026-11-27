//! `atlas foundry`：工件发现入口；`foundry:<id>` 与 `hf:` 共用同一条测量链。

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn temp_root(tag: &str) -> PathBuf {
    let root = std::env::temp_dir().join(format!(
        "atlas-foundry-{tag}-{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&root);
    fs::create_dir_all(&root).expect("create temp root");
    root
}

fn write_fixture(root: &Path, id: &str) {
    let artifact = root.join("artifacts").join(id);
    fs::create_dir_all(&artifact).expect("create artifact");
    fs::write(
        artifact.join("config.json"),
        r#"{"model_type":"llama","hidden_size":8,"num_hidden_layers":1,"vocab_size":16}"#,
    )
    .expect("write config");
    let specs = root.join("specs");
    fs::create_dir_all(&specs).expect("create specs");
    fs::write(
        specs.join(format!("{id}.json")),
        format!(
            r#"{{"schema":"atlas.model_spec/1","meta":{{"id":"{id}","generator_version":"test/1","axes":{{"d_model":8}}}}}}"#
        ),
    )
    .expect("write spec");
}

fn run(args: &[&str]) -> serde_json::Value {
    let output = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .args(args)
        .output()
        .expect("run atlas");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).expect("valid JSON")
}

#[test]
fn foundry_list_and_inspect_are_json() {
    let root = temp_root("entry");
    write_fixture(&root, "fictional_test");
    let artifacts = root.join("artifacts");
    let dir = artifacts.to_str().expect("utf-8 path");

    let listed = run(&["foundry", "list", "--dir", dir, "--json"]);
    assert_eq!(listed["count"], 1);
    assert_eq!(listed["models"][0]["id"], "fictional_test");
    assert_eq!(listed["models"][0]["model_type"], "llama");

    let inspected = run(&["foundry", "inspect", "fictional_test", "--dir", dir, "--json"]);
    assert_eq!(inspected["id"], "fictional_test");
    assert_eq!(inspected["use"], "foundry:fictional_test");
    assert_eq!(inspected["spec"]["meta"]["id"], "fictional_test");

    fs::remove_dir_all(&root).ok();
}
