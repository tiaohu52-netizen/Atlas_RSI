//! 对照报告本身：报告能产出并过闸，未知空间与缺失容差都不许被默认掉。

use super::*;

#[test]
fn contrast_report_is_produced_and_passes_the_gate() {
    let dir = temp_dir("report");
    let artifact = dir.join("response.artifact.json");
    fs::write(
        &artifact,
        serde_json::to_string_pretty(&response_batch()).unwrap(),
    )
    .unwrap();
    let report = dir.join("response.contrast.json");

    let run = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args([
            "response",
            "contrast",
            artifact.to_str().unwrap(),
            "--space-a",
            "parameter",
            "--space-b",
            "activation",
            "--tolerance",
            "0.05",
            "--reference-kind",
            "null",
            "--out",
            report.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );

    let value: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    assert_eq!(value["schema"], "atlas.response_contrast/1");
    assert_eq!(value["frame_relation"], "distinct_by_design");
    assert_eq!(value["relation"], "positive_amplitude_scale_zero_intercept");

    let task = value["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["kind"] == "task" && item["split"] == "calibration")
        .expect("task contrast");
    assert_eq!(task["relation_outcome"], "approximate_within_tolerance");
    assert!((task["scale"].as_f64().unwrap() - 0.5).abs() < 1e-12);

    let null = value["contrasts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["kind"] == "null")
        .expect("null contrast");
    assert_eq!(null["relation_outcome"], "undetermined");
    assert!(null["reason"]
        .as_str()
        .unwrap()
        .contains("fewer than two matched alphas"));

    // 迁移：task 在两个 split 上尺度一致；单点的 null 不给关系结论。
    let transfers = value["transfers"].as_array().unwrap();
    assert!(!transfers.is_empty());
    for transfer in transfers {
        if transfer["kind"] == "null" {
            assert_eq!(transfer["relation_outcome"], "undetermined");
        } else {
            assert_eq!(transfer["relation_outcome"], "approximate_within_tolerance");
            assert!(transfer["max_relative_residual"].as_f64().unwrap() < 1e-9);
        }
    }

    let gate = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args(["check", report.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert!(
        gate.status.success(),
        "{}{}",
        String::from_utf8_lossy(&gate.stdout),
        String::from_utf8_lossy(&gate.stderr)
    );
    let checks: Value = serde_json::from_str(&String::from_utf8_lossy(&gate.stdout)).unwrap();
    assert_eq!(checks["ok"], json!(true));
    let names: Vec<&str> = checks["checks"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert!(names.contains(&"contract:response_contrast"), "{names:?}");
    assert!(
        names.contains(&"lint:response_contrast.semantic_contract"),
        "{names:?}"
    );
}

#[test]
fn unknown_space_is_a_usage_error_not_a_silent_default() {
    let dir = temp_dir("unknown-space");
    let artifact = dir.join("response.artifact.json");
    fs::write(
        &artifact,
        serde_json::to_string_pretty(&response_batch()).unwrap(),
    )
    .unwrap();

    let run = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args([
            "response",
            "contrast",
            artifact.to_str().unwrap(),
            "--space-a",
            "parameter",
            "--space-b",
            "midlayer",
            "--tolerance",
            "0.05",
        ])
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(2));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(text.contains("midlayer"), "{text}");
    assert!(text.contains("parameter / activation"), "{text}");
}

#[test]
fn missing_tolerance_is_rejected_instead_of_defaulted() {
    let dir = temp_dir("missing-tolerance");
    let artifact = dir.join("response.artifact.json");
    fs::write(
        &artifact,
        serde_json::to_string_pretty(&response_batch()).unwrap(),
    )
    .unwrap();

    let run = Command::new(env!("CARGO_BIN_EXE_atlas"))
        .current_dir(workspace_root())
        .args([
            "response",
            "contrast",
            artifact.to_str().unwrap(),
            "--space-a",
            "parameter",
            "--space-b",
            "activation",
        ])
        .output()
        .unwrap();
    assert_eq!(run.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&run.stderr).contains("--tolerance"));
}
