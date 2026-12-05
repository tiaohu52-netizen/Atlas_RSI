//! 读数口径：已裁定的尺度作为可比读数发布，口径一直传到比较里。

use super::*;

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
