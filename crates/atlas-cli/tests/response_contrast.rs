//! `atlas response contrast` 的端到端测试：合成响应 → 对照报告 → 三层闸。

mod common;

use common::{atlas, combined, write_json};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("CARGO_MANIFEST_DIR 应在 <root>/crates/atlas-cli")
        .to_path_buf()
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "atlas-cli-response-contrast-{tag}-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn measurement(
    id: &str,
    space: &str,
    direction: &str,
    split: &str,
    alpha: f64,
    sign: i8,
    delta: f64,
) -> Value {
    json!({
        "id": id,
        "baseline": format!("b.{split}"),
        "split": split,
        "space": space,
        "direction": direction,
        "alpha": alpha,
        "sign": sign,
        "status": "ready",
        "nll": 1.0 + delta,
        "baseline_nll": 1.0,
        "kl_base_to_intervention": delta.abs() / 10.0,
        "kl_intervention_to_base": delta.abs() / 11.0,
        "delta_logprob_l2": delta.abs(),
        "per_text": [
            {"index": 0, "nll": 0.9 + delta * 0.6, "baseline_nll": 0.9,
             "kl_base_to_intervention": delta * 0.06, "kl_intervention_to_base": delta * 0.05,
             "delta_logprob_l2": delta * 0.6},
            {"index": 1, "nll": 1.1 + delta * 0.4, "baseline_nll": 1.1,
             "kl_base_to_intervention": delta * 0.04, "kl_intervention_to_base": delta * 0.045,
             "delta_logprob_l2": delta * 0.4}
        ]
    })
}

/// 每行的重复基线证据；ready 基线必须给满 repeat。
fn baseline(split: &str) -> Value {
    json!({
        "id": format!("b.{split}"),
        "split": split,
        "corpus": {
            "source": "fixture", "digest": "cd", "rows": 2, "token_ids_digest": "td",
            "positions": [3, 7], "target_token_ids": [11, 12]
        },
        "status": "ready",
        "nll": 1.0,
        "repeat": {
            "nll": 1.001, "nll_abs_noise": 0.001,
            "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012,
            "per_text": [
                {"index": 0, "nll": 0.9, "repeat_nll": 0.901, "nll_abs_noise": 0.001,
                 "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012},
                {"index": 1, "nll": 1.1, "repeat_nll": 1.101, "nll_abs_noise": 0.001,
                 "kl_base_to_repeat": 0.0001, "kl_repeat_to_base": 0.00012}
            ]
        }
    })
}

/// 参数空间响应是激活空间的两倍；null 方向每个 split 只有一个点。
fn response_batch() -> Value {
    let mut measurements = Vec::new();
    for split in ["calibration", "evaluation"] {
        for (alpha, task) in [(0.01, 1.0), (0.1, 10.0)] {
            for (space, delta) in [("parameter", task), ("activation", task / 2.0)] {
                let label = if space == "parameter" { "P" } else { "A" };
                measurements.push(measurement(
                    &format!("m.{label}.task.{split}.{alpha}"),
                    space,
                    &format!("{space}.task"),
                    split,
                    alpha,
                    1,
                    delta,
                ));
            }
        }
        let null_alpha = if split == "calibration" { 0.01 } else { 0.1 };
        for (space, delta) in [("parameter", 0.5), ("activation", 0.55)] {
            let label = if space == "parameter" { "P" } else { "A" };
            measurements.push(measurement(
                &format!("m.{label}.null.{split}"),
                space,
                &format!("{space}.null"),
                split,
                null_alpha,
                1,
                delta,
            ));
        }
    }
    json!({
        "schema": "atlas.response/1",
        "id": "response.cli-fixture",
        "model": {"architecture": "synthetic", "revision": "r0", "source": "s", "digest": "d"},
        "task": {
            "objective": "nll", "anchor": "last", "reduction": "mean",
            "output_probe": "logits", "metrics": ["nll"], "unit": "nat"
        },
        "condition": {
            "dtype": "f64", "device": "cpu", "seed": 7, "log_prob_dtype": "f64",
            "repeat_noise_scope": "none", "negative_kl_policy": "keep"
        },
        "spaces": [
            {"id": "parameter", "kind": "parameter", "target": "w", "frame": "w.native"},
            {"id": "activation", "kind": "activation", "target": "h", "frame": "h.native"}
        ],
        "directions": [
            {"id": "parameter.task", "space": "parameter", "kind": "task", "definition": "g/||g||",
             "definition_split": "calibration", "frame": "w.native", "digest": "d1", "seed": 7},
            {"id": "activation.task", "space": "activation", "kind": "task", "definition": "g/||g||",
             "definition_split": "calibration", "frame": "h.native", "digest": "d2", "seed": 7},
            {"id": "parameter.null", "space": "parameter", "kind": "null", "definition": "n",
             "definition_split": "calibration", "frame": "w.native", "digest": "d3", "seed": 7},
            {"id": "activation.null", "space": "activation", "kind": "null", "definition": "n",
             "definition_split": "calibration", "frame": "h.native", "digest": "d4", "seed": 7}
        ],
        "baselines": [baseline("calibration"), baseline("evaluation")],
        "measurements": measurements,
        "provenance": {
            "script": "fixture", "created_at": "2026-10-24T00:00:00Z",
            "argv": ["fixture"], "forward_count": 12,
            "events_digest": "sha256:events", "directions_digest": "sha256:directions",
            "parameter_restored": true
        }
    })
}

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

/// 对照报告的结论必须是可寻址的读数，否则比较契约只能从计算结果取数。
#[test]
fn decided_scales_are_published_as_comparable_readouts() {
    let dir = temp_dir("contrast-readouts");
    let artifact = dir.join("response.artifact.json");
    write_json(&artifact, &response_batch());
    let report = dir.join("response.contrast.readouts.json");

    let run = atlas(&[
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
        "--readout-quantity",
        "parameter_to_activation_amplitude_scale",
        "--out",
        report.to_str().unwrap(),
    ]);
    assert!(
        run.status.success(),
        "{}{}",
        String::from_utf8_lossy(&run.stdout),
        String::from_utf8_lossy(&run.stderr)
    );
    let value: Value = serde_json::from_str(&std::fs::read_to_string(&report).unwrap()).unwrap();
    let readouts = value["readouts"].as_array().unwrap();
    let ids: Vec<&str> = readouts.iter().map(|item| item["id"].as_str().unwrap()).collect();
    // 已判定的 task 两个 split 都发布；单点的 null 判定不了，就不发布。
    assert_eq!(
        ids,
        vec![
            "scale.task.calibration.+1",
            "scale.task.evaluation.+1"
        ],
        "{ids:?}"
    );
    let batch = response_batch();
    for readout in readouts {
        let identity = &readout["identity"];
        assert_eq!(identity["quantity"], "parameter_to_activation_amplitude_scale");
        assert_eq!(identity["estimator"], "atlas.response_contrast.scale");
        assert_eq!(identity["unit"], "ratio");
        assert_eq!(identity["model"], batch["model"]["digest"]);
        assert_eq!(identity["task"], batch["task"]["objective"]);
        assert_eq!(readout["value"], json!(0.5));
    }
    assert_eq!(value["readouts"][0]["identity"]["scope"], "calibration");
    assert_eq!(value["readouts"][1]["identity"]["scope"], "evaluation");

    let gate = atlas(&["check", report.to_str().unwrap(), "--json"]);
    assert!(gate.status.success(), "{}", String::from_utf8_lossy(&gate.stderr));

    let compare = |left: &str, right: &str, extra: &[&str]| -> Value {
        let mut argv = vec![
            "compute",
            "compare",
            report.to_str().unwrap(),
            "--left-output",
            left,
            report.to_str().unwrap(),
            "--right-output",
            right,
            "--relation",
            "equal_within_tolerance",
            "--tolerance",
            "0.05",
            "--domain",
            "合成批次的对照读数",
        ];
        argv.extend_from_slice(extra);
        let run = atlas(&argv);
        assert!(run.status.success(), "{}", combined(&run));
        serde_json::from_slice(&run.stdout).unwrap()
    };

    // 跨 split 的尺度不是同一个作用域：不可比，且不带差值。
    let across_splits = compare("scale.task.calibration.+1", "scale.task.evaluation.+1", &[]);
    assert_eq!(across_splits["relation_outcome"], "incomparable");
    assert!(across_splits.get("difference").is_none(), "{across_splits}");
    assert!(across_splits["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("scope"));

    // 引用不存在的读数：报告现有读数，不猜。
    let missing = atlas(&[
        "compute",
        "compare",
        report.to_str().unwrap(),
        "--left-output",
        "scale.null.calibration.+1",
        report.to_str().unwrap(),
        "--right-output",
        "scale.task.calibration.+1",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "不存在的读数",
    ]);
    assert_eq!(missing.status.code(), Some(2));
    let text = combined(&missing);
    assert!(text.contains("scale.null.calibration.+1"), "{text}");
    assert!(text.contains("scale.task.calibration.+1"), "{text}");

    // 篡改读数：闸门复算尺度与身份，手填的值过不了第二遍。
    let tampered_path = dir.join("tampered.json");
    let mut tampered = value.clone();
    tampered["readouts"][0]["value"] = json!(0.9);
    write_json(&tampered_path, &tampered);
    let gate = atlas(&["check", tampered_path.to_str().unwrap(), "--json"]);
    assert!(!gate.status.success());
    assert!(
        String::from_utf8_lossy(&gate.stdout)
            .contains("does not match the fitted scale"),
        "{}",
        String::from_utf8_lossy(&gate.stdout)
    );

    // 同一份报告的同一读数：身份相同，但观测口径只是批次声明（这份夹具根本没写
    // 观测块 ⇒ unknown），所以结论只能停在 undetermined，且不带差值。
    // 这一条是本轮收紧的口径：不能因为「两侧写得一样」就相减。
    let same = compare("scale.task.calibration.+1", "scale.task.calibration.+1", &[]);
    assert_eq!(same["relation_outcome"], "undetermined");
    assert!(same.get("difference").is_none(), "{same}");
    assert!(same["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("测量口径缺少事实"), "{same}");

    // 同一份报告的第二个副本：同名的全局引用仍需见证才能确证是同一个对象。
    let copy = dir.join("copy.json");
    std::fs::write(&copy, std::fs::read(&report).unwrap()).unwrap();
    let witness = json!({
        "corpus": readouts[0]["identity"]["corpus"].as_str().unwrap(),
        "condition": readouts[0]["identity"]["condition"].as_str().unwrap(),
        "task": readouts[0]["identity"]["task"].as_str().unwrap(),
        "variable": readouts[0]["identity"]["variable"].as_str().unwrap(),
        "model": readouts[0]["identity"]["model"].as_str().unwrap(),
    });
    let witness_text = witness.to_string();
    let unwitnessed: Value = {
        let run = atlas(&[
            "compute",
            "compare",
            report.to_str().unwrap(),
            "--left-output",
            "scale.task.calibration.+1",
            copy.to_str().unwrap(),
            "--right-output",
            "scale.task.calibration.+1",
            "--relation",
            "equal_within_tolerance",
            "--tolerance",
            "0.05",
            "--domain",
            "两份报告副本的同一读数",
        ]);
        assert!(run.status.success(), "{}", combined(&run));
        serde_json::from_slice(&run.stdout).unwrap()
    };
    assert_eq!(unwitnessed["relation_outcome"], "undetermined");
    // 身份见证补齐后仍然到不了可比：挡路的是观测口径的出处，不是身份。
    let copies = atlas(&[
        "compute",
        "compare",
        report.to_str().unwrap(),
        "--left-output",
        "scale.task.calibration.+1",
        copy.to_str().unwrap(),
        "--right-output",
        "scale.task.calibration.+1",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "两份报告副本的同一读数（已见证）",
        "--left-witness",
        &witness_text,
        "--right-witness",
        &witness_text,
    ]);
    assert!(copies.status.success(), "{}", combined(&copies));
    let copies: Value = serde_json::from_slice(&copies.stdout).unwrap();
    assert_eq!(copies["relation_outcome"], "undetermined");
    assert!(copies.get("difference").is_none(), "{copies}");
    assert!(copies["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str().unwrap_or_default().contains("samples")), "{copies}");
}


// ---------------------------------------------------------------------------
// 观测口径贯穿：批次声明 → 对照读数 → atlas compute compare
// ---------------------------------------------------------------------------

/// 同一份合成批次，换一个观测口径块。
fn batch_with_observation(observation: Value) -> Value {
    let mut batch = response_batch();
    batch["observation"] = observation;
    batch
}

/// 把批次写成文件并跑一次对照，返回（报告路径，报告内容）。
fn contrast_with(dir: &Path, name: &str, batch: &Value) -> (PathBuf, Value) {
    let artifact = dir.join(format!("{name}.batch.json"));
    write_json(&artifact, batch);
    let report = dir.join(format!("{name}.contrast.json"));
    let run = atlas(&[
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
        "--readout-quantity",
        "parameter_to_activation_amplitude_scale",
        "--out",
        report.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let value: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    (report, value)
}

/// 一份读数身份里的全局引用；跨产物比较时两侧必须成对给出同样的见证。
fn identity_witness(report: &Value, readout: &str) -> String {
    let found = report["readouts"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == readout)
        .expect("readout");
    json!({
        "corpus": found["identity"]["corpus"].as_str().unwrap(),
        "condition": found["identity"]["condition"].as_str().unwrap(),
        "task": found["identity"]["task"].as_str().unwrap(),
        "variable": found["identity"]["variable"].as_str().unwrap(),
        "model": found["identity"]["model"].as_str().unwrap(),
    })
    .to_string()
}

#[test]
fn readout_caliber_reaches_the_comparison() {
    let dir = temp_dir("readout-caliber");
    let readout = "scale.task.calibration.+1";
    let observation = json!({
        "samples": [{"index": 0, "token_sha256": "sha256:row0", "batch_sha256": "sha256:batch0"}],
        "eval_pos": [0, 1],
        "invocation": 0,
        "phase": "decode",
        "cache_position": 5,
        "dtype": "float32",
        "device": "cpu"
    });

    // 1) 批次声明的口径原样进入读数，出处是 declared。
    let (report_a, a) = contrast_with(&dir, "a", &batch_with_observation(observation.clone()));
    assert_eq!(a["observation"]["origin"], "declared");
    let first = &a["readouts"][0];
    assert_eq!(first["context_origin"], "declared");
    assert_eq!(first["measurement_context"]["eval_pos"], json!({"selection": "explicit", "positions": [0, 1]}));
    assert_eq!(first["measurement_context"]["phase"], "decode");
    assert_eq!(first["measurement_context"]["cache_position"], 5);
    assert_eq!(first["measurement_context"]["source_dtype"], "float32");
    assert_eq!(first["measurement_context"]["samples"], json!([{"index": 0, "token_sha256": "sha256:row0", "batch_sha256": "sha256:batch0"}]));

    // 2) 两侧口径字段全部一致、身份见证也齐：仍然只能 undetermined。
    //    声明一致不能证明观测条件相同——这正是本轮要守住的边。
    let (_report_b, _) = contrast_with(&dir, "b", &batch_with_observation(observation.clone()));
    let witness_a = identity_witness(&a, readout);
    let run = atlas(&[
        "compute",
        "compare",
        report_a.to_str().unwrap(),
        "--left-output",
        readout,
        dir.join("b.contrast.json").to_str().unwrap(),
        "--right-output",
        readout,
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "同一口径下的两个对照读数",
        "--left-witness",
        &witness_a,
        "--right-witness",
        &witness_a,
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let same: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(same["relation_outcome"], "undetermined", "{same}");
    assert!(same.get("difference").is_none(), "{same}");
    assert!(same["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("不是上游见证"), "{same}");
    assert_eq!(same["left"]["context_origin"], "declared");
    assert_eq!(same["right"]["context_origin"], "declared");

    // 3) 已知字段不同：incomparable，理由点名 eval_pos，不带差值。
    let mut conflicting = observation.clone();
    conflicting["eval_pos"] = json!([0]);
    let (report_c, _) = contrast_with(&dir, "c", &batch_with_observation(conflicting));
    let run = atlas(&[
        "compute",
        "compare",
        report_a.to_str().unwrap(),
        "--left-output",
        readout,
        report_c.to_str().unwrap(),
        "--right-output",
        readout,
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "不同 eval_pos 的两个对照读数",
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let conflicted: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(conflicted["relation_outcome"], "incomparable", "{conflicted}");
    assert!(conflicted.get("difference").is_none(), "{conflicted}");
    assert!(conflicted["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("eval_pos"), "{conflicted}");

    // 4) 字段缺失：一侧没写 samples ⇒ undetermined，理由点名 samples。
    let mut partial = observation.clone();
    partial.as_object_mut().unwrap().remove("samples");
    let (report_d, d) = contrast_with(&dir, "d", &batch_with_observation(partial));
    assert_eq!(d["readouts"][0]["measurement_context"]["samples"], Value::Null);
    let run = atlas(&[
        "compute",
        "compare",
        report_a.to_str().unwrap(),
        "--left-output",
        readout,
        report_d.to_str().unwrap(),
        "--right-output",
        readout,
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "一侧缺少样本成员的对照读数",
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let missing: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(missing["relation_outcome"], "undetermined", "{missing}");
    assert!(missing.get("difference").is_none(), "{missing}");
    assert!(missing["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("samples"), "{missing}");

    // 5) 旧产物：没有 observation 块、读数没有口径字段。
    //    仍然通过 `atlas check`，但比较只能 undetermined（unknown，不是「相同」）。
    let mut legacy = a.clone();
    legacy.as_object_mut().unwrap().remove("observation");
    for readout in legacy["readouts"].as_array_mut().unwrap() {
        let readout = readout.as_object_mut().unwrap();
        readout.remove("measurement_context");
        readout.remove("context_origin");
    }
    let legacy_path = dir.join("legacy.contrast.json");
    write_json(&legacy_path, &legacy);
    let gate = atlas(&["check", legacy_path.to_str().unwrap(), "--json"]);
    assert!(gate.status.success(), "{}", combined(&gate));
    let run = atlas(&[
        "compute",
        "compare",
        legacy_path.to_str().unwrap(),
        "--left-output",
        readout,
        legacy_path.to_str().unwrap(),
        "--right-output",
        readout,
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "旧产物没有观测口径",
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let old: Value = serde_json::from_slice(&run.stdout).unwrap();
    assert_eq!(old["relation_outcome"], "undetermined", "{old}");
    assert!(old.get("difference").is_none(), "{old}");
    assert_eq!(old["left"]["context_origin"], "unknown");
    assert_eq!(old["right"]["context_origin"], "unknown");
}

/// 见证链条全环（R9 清偿「生产者缺失」）：声明观测源 → 对照自动定位上游 →
/// 重算摘要核对通过 → 读数口径落到 witness 档。上游摘要由 declare-source 与
/// contrast 各自独立重算，声明的 digest 抄不来。
#[test]
fn declared_observation_source_attests_the_context_as_witness() {
    let dir = temp_dir("witness");
    let artifact = dir.join("response.artifact.json");
    fs::write(
        &artifact,
        serde_json::to_string_pretty(&response_batch()).unwrap(),
    )
    .unwrap();

    // 上游测量产物：atlas.bundle/2，caliber.extra 记录逐行样本与口径键。
    let bundle = dir.join("upstream.bundle.json");
    write_json(
        &bundle,
        &json!({
            "schema": "atlas.bundle/2",
            "key": "response.observation.demo",
            "kind": "vector",
            "unit": "nll",
            "axes": {},
            "caliber": {
                "estimator": "worker.measure",
                "rowset": "per_text",
                "n": 2,
                "aggregation": "mean",
                "scope": "n/a",
                "extra": {
                    "samples": [{"index": 0}, {"index": 1}],
                    "eval_pos": [3, 7],
                    "invocation": 1,
                    "phase": "decode",
                    "cache_position": 5,
                    "source_dtype": "f64",
                    "device": "cpu"
                }
            },
            "provenance": {
                "artifact": "upstream.bundle.json",
                "script": "test-fixture",
                "model_hash": "sha256:0000000000000000000000000000000000000000000000000000000000000000",
                "snapshot_id": "witness-fixture",
                "created": "2026-11-16T00:00:00Z",
                "created_at": "2026-11-16T00:00:00Z",
                "argv": ["fixture"],
                "forward_count": 1,
                "events_digest": "sha256:events",
                "directions_digest": "sha256:directions",
                "parameter_restored": true
            },
            "value": {
                "dtype": "f64",
                "shape": [2],
                "data_base64": "AAAAAAAA8D8AAAAAAEQ="
            }
        }),
    );

    // 声明半环：重算上游摘要并写进批次 meta.observation_source。
    let declare = atlas(&[
        "response",
        "declare-source",
        artifact.to_str().unwrap(),
        "--upstream",
        bundle.to_str().unwrap(),
    ]);
    assert!(declare.status.success(), "{}", combined(&declare));
    let stamped: Value =
        serde_json::from_str(&fs::read_to_string(&artifact).unwrap()).unwrap();
    let pointer = &stamped["meta"]["observation_source"];
    assert_eq!(pointer["artifact"], bundle.to_str().unwrap());
    assert!(pointer["digest"]
        .as_str()
        .unwrap()
        .starts_with("sha256:"));
    assert_eq!(pointer["schema"], "atlas.bundle/2");

    // 判定半环：contrast 不给 --upstream，按声明自动定位并核对 ⇒ witness 档口径。
    let report = dir.join("response.contrast.json");
    let run = atlas(&[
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
        "--readout-quantity",
        "parameter_to_activation_amplitude_scale",
        "--out",
        report.to_str().unwrap(),
    ]);
    assert!(run.status.success(), "{}", combined(&run));
    let value: Value = serde_json::from_str(&fs::read_to_string(&report).unwrap()).unwrap();
    let readouts = value["readouts"].as_array().expect("readouts 已发布");
    assert!(
        !readouts.is_empty(),
        "witness 档下也应发布读数（数量来自批次尺度）"
    );
    for readout in readouts {
        // witness 只落在报告顶层的 observation 块；readout 层带的是口径键 + 出处。
        assert_eq!(readout["context_origin"], "witness", "{readout}");
    }
    let witness = &value["observation"]["witness"];
    assert_eq!(witness["schema"], "atlas.bundle/2", "{value}");
    assert_eq!(witness["artifact"], bundle.to_str().unwrap(), "{witness}");
    assert!(witness["digest"].as_str().unwrap().starts_with("sha256:"));
}
