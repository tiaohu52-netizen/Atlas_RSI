use std::fs;
use std::path::PathBuf;
use std::process::Command;

use serde_json::{json, Value};

fn temp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-explore-cli-{}-{name}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn caliber(estimator: &str) -> Value {
    json!({
        "estimator": estimator,
        "rowset": "rows",
        "n": 1,
        "aggregation": "mean",
        "scope": "n/a",
        "extra": {}
    })
}

fn readout(key: &str, values: &[f64], estimator: &str) -> Value {
    json!({
        "key": key,
        "kind": "vector",
        "unit": "count",
        "shape": [values.len()],
        "values": values,
        "caliber": caliber(estimator)
    })
}

fn write_json(path: &std::path::Path, value: &Value) {
    fs::write(path, format!("{}\n", serde_json::to_string_pretty(value).unwrap())).unwrap();
}

fn atlas() -> Command {
    Command::new(env!("CARGO_BIN_EXE_atlas"))
}

#[test]
fn explore_delta_cli_computes_b_minus_a() {
    let dir = temp_dir("delta");
    let before = dir.join("before.json");
    let after = dir.join("after.json");
    let out = dir.join("delta.json");
    write_json(&before, &readout("readout.hit", &[1.0, 2.0], "e"));
    write_json(&after, &readout("readout.hit", &[3.0, 5.0], "e"));

    let result = atlas()
        .args(["explore", "delta"])
        .arg(&before)
        .arg(&after)
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&result.stderr)
    );
    let delta: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(delta["values"], json!([2.0, 3.0]));
    assert_eq!(delta["key"], "readout.hit");
    assert_eq!(delta["rank"], "vector");
}

#[test]
fn explore_delta_cli_rejects_caliber_mismatch() {
    let dir = temp_dir("caliber");
    let before = dir.join("before.json");
    let after = dir.join("after.json");
    write_json(&before, &readout("readout.hit", &[1.0], "e1"));
    write_json(&after, &readout("readout.hit", &[2.0], "e2"));

    let result = atlas()
        .args(["explore", "delta"])
        .arg(&before)
        .arg(&after)
        .output()
        .unwrap();
    assert_eq!(result.status.code(), Some(1));
    assert!(String::from_utf8_lossy(&result.stderr).contains("差分被拒绝"));
}

#[test]
fn explore_sign_cli_reports_agreement() {
    let dir = temp_dir("sign");
    let one = dir.join("one.json");
    let two = dir.join("two.json");
    let out = dir.join("sign.json");
    let base = caliber("e");
    let delta = |values: [f64; 2]| {
        json!({
            "key": "readout.hit",
            "shape": [2],
            "values": values,
            "rank": "vector",
            "unit": "count",
            "from_caliber": base,
            "to_caliber": base
        })
    };
    write_json(&one, &delta([1.0, -2.0]));
    write_json(&two, &delta([2.0, -3.0]));

    let result = atlas()
        .args(["explore", "sign", one.to_str().unwrap(), two.to_str().unwrap()])
        .arg("--out")
        .arg(&out)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "stderr={}",
        String::from_utf8_lossy(&result.stderr)
    );
    let doc: Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(doc["consistency"]["n_positions"], 2);
    assert_eq!(doc["consistency"]["n_unanimous"], 2);
    assert_eq!(doc["agreement_ratio"], 1.0);
}
