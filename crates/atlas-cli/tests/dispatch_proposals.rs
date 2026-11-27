//! 动作提案必须能从 CLI 真正提交进派发包，并接受同一套校验。

mod common;

use common::{atlas, combined, temp_dir, write_json};
use serde_json::{json, Value};

fn computation() -> Value {
    json!({
        "schema": "atlas.computation/2",
        "id": "proposal-fixture",
        "inputs": [],
        "nodes": [{
            "id": "c", "op": "atlas.const", "level": "l2",
            "params": {"value": 7},
            "outputs": [{"name": "v", "identity": {"unit": "count", "estimator": "fixture"}}]
        }],
        "outputs": [{"id": "o", "node": "c", "port": "v", "quantity": "q"}]
    })
}

fn run(dir: &std::path::Path, proposals: &str, dispatch: &std::path::Path) -> std::process::Output {
    let package = dir.join("computation.json");
    write_json(&package, &computation());
    atlas(&[
        "compute",
        "run",
        package.to_str().unwrap(),
        "--dispatch-out",
        dispatch.to_str().unwrap(),
        "--proposals",
        proposals,
    ])
}

#[test]
fn a_valid_proposal_lands_in_the_dispatch_packet() {
    let dir = temp_dir("proposal-ok");
    let dispatch = dir.join("dispatch.json");
    let output = run(
        &dir,
        r#"[{"id":"p1","intent":"train","nodes":["c"],"rationale":"loss 仍在下降","authority":{"proposer":"user","requires":"owner"}}]"#,
        &dispatch,
    );
    assert!(output.status.success(), "{}", combined(&output));
    let packet: Value = serde_json::from_slice(&std::fs::read(&dispatch).unwrap()).unwrap();
    assert_eq!(packet["proposals"][0]["id"], json!("p1"));
    assert_eq!(packet["proposals"][0]["authority"]["requires"], json!("owner"));
    assert_eq!(packet["schema"], json!("atlas.computation_dispatch/2"));
}

#[test]
fn a_proposal_pointing_at_a_missing_node_is_rejected() {
    let dir = temp_dir("proposal-node");
    let dispatch = dir.join("dispatch.json");
    let output = run(
        &dir,
        r#"[{"id":"p1","intent":"train","nodes":["nope"],"rationale":"依据","authority":{"proposer":"user","requires":"owner"}}]"#,
        &dispatch,
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(combined(&output).contains("nope"), "{}", combined(&output));
    assert!(!dispatch.exists(), "校验失败的派发包不应落盘");
}

#[test]
fn a_proposal_without_rationale_is_rejected() {
    let dir = temp_dir("proposal-rationale");
    let dispatch = dir.join("dispatch.json");
    let output = run(
        &dir,
        r#"[{"id":"p1","intent":"train","nodes":["c"],"rationale":"","authority":{"proposer":"user","requires":"owner"}}]"#,
        &dispatch,
    );
    assert_eq!(output.status.code(), Some(1));
    assert!(
        combined(&output).contains("rationale"),
        "{}",
        combined(&output)
    );
}
