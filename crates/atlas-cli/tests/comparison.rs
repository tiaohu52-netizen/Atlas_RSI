//! `atlas compute compare` 的端到端测试：正例、负例与不可识别例。
//!
//! 断言的是**关系结论与证据形状**：不可比的两侧不得带出差值，认识不来的关系
//! 只能是 `undetermined`，恰好相等但没有证明定位符时不声称等价。

mod common;

use common::{atlas, combined, temp_dir, workspace_root};
use serde_json::{json, Value};

fn compute_run(fixture: &str, out: &std::path::Path) -> Value {
    let output = atlas(&[
        "compute",
        "run",
        &format!("data/functions_p2/{fixture}.computation.json"),
        "--out",
        out.to_str().unwrap(),
    ]);
    assert!(output.status.success(), "{}", combined(&output));
    serde_json::from_str(&std::fs::read_to_string(out).unwrap()).unwrap()
}

fn compare(args: &[&str]) -> Value {
    let output = atlas(args);
    assert!(output.status.success(), "{}", combined(&output));
    serde_json::from_slice(&output.stdout).unwrap()
}

fn outcome(comparison: &Value) -> String {
    comparison["relation_outcome"]
        .as_str()
        .expect("relation_outcome")
        .to_string()
}

#[test]
fn external_statistical_conclusion_needs_and_keeps_its_evidence() {
    let dir = temp_dir("comparison-statistical");
    let left = dir.join("coordinate.result.json");
    compute_run("coordinate_change", &left);
    let left = left.to_str().unwrap();
    let evidence = [
        "compute",
        "compare",
        left,
        "--left-output",
        "o.norm.a",
        left,
        "--right-output",
        "o.norm.b",
        "--relation",
        "paired_external_test",
        "--domain",
        "预注册的外部配对检验",
        "--proof",
        "preregistration:paired-external-test",
        "--proof-input",
        r#"{"argv":["$ATLAS_PYTHON","scripts/paired_external_test.py"],"dataset":"data/functions_p2/coordinate_change.computation.json"}"#,
        "--outcome",
        "empirical_equivalence_supported",
        "--reference",
        r#"{"kind":"ideal","value":0.0,"unit":"ratio","source":"fixture-null"}"#,
        "--uncertainty",
        r#"{"kind":"external","source":"fixture-ci"}"#,
    ];
    let compared = compare(&evidence);
    assert_eq!(outcome(&compared), "empirical_equivalence_supported");
    assert_eq!(compared["execution_status"], "ok");
    assert!(compared["difference"].is_null());
    assert_eq!(compared["reference"]["kind"], "ideal");
    assert_eq!(compared["uncertainty"]["kind"], "external");

    // 统计结论不是口号：缺 reference 必须被自检拒绝。
    let mut without = evidence.to_vec();
    let at = without.iter().position(|item| *item == "--reference").unwrap();
    without.drain(at..at + 2);
    let rejected = atlas(&without);
    assert!(!rejected.status.success());
    assert!(combined(&rejected).contains("reference"), "{}", combined(&rejected));

    // 不认识的结论名不会被当成外部声明。
    let mut unknown = evidence.to_vec();
    let at = unknown.iter().position(|item| *item == "--outcome").unwrap();
    unknown[at + 1] = "probably_true";
    let rejected = atlas(&unknown);
    assert_eq!(rejected.status.code(), Some(2));
    assert!(combined(&rejected).contains("不是 Atlas 认识"), "{}", combined(&rejected));
}

#[test]
fn comparison_spans_the_declared_relation_states() {
    let dir = temp_dir("comparison");
    let left = dir.join("coordinate.result.json");
    let right = dir.join("low_rank.result.json");
    compute_run("coordinate_change", &left);
    compute_run("low_rank_rewrite", &right);
    let left = left.to_str().unwrap();
    let right = right.to_str().unwrap();

    let frames = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.norm.a",
        left,
        "--right-output",
        "o.norm.b",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "1e-9",
        "--domain",
        "同一读数的两个坐标系",
    ]);
    assert_eq!(outcome(&frames), "approximate_within_tolerance");
    assert_eq!(frames["difference"], json!(0.0));
    assert_eq!(frames["schema"], "atlas.comparison/1");
    // 恰好相等但没有证明定位符：只到「容差内」。
    assert!(frames["relation"]["proof"].is_null());

    let exact = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.align",
        left,
        "--right-output",
        "o.coordinate.share",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "1e-12",
        "--domain",
        "两条独立推导",
        "--proof",
        "data/functions_p2/coordinate_change.computation.json#meta.ground_truth",
    ]);
    assert_eq!(outcome(&exact), "exact_equivalent");

    let rejected = compare(&[
        "compute",
        "compare",
        right,
        "--left-output",
        "o.represented.share",
        right,
        "--right-output",
        "o.unrepresented.share",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "范数份额",
    ]);
    assert_eq!(outcome(&rejected), "equivalence_rejected");
    assert!((rejected["difference"].as_f64().unwrap() - 0.2).abs() < 1e-9);

    // 单位不同：不可比，且**不带差值**。
    let units = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.cos",
        left,
        "--right-output",
        "o.align",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "cosine 与 ratio",
    ]);
    assert_eq!(outcome(&units), "incomparable");
    assert!(units.get("difference").is_none(), "{units}");
    assert!(units["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str().unwrap_or_default().starts_with("unit")));

    // 同单位但口径不同：仍然不可比。
    let estimators = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.norm.a",
        left,
        "--right-output",
        "o.dot",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "两个标量读数",
    ]);
    assert_eq!(outcome(&estimators), "incomparable");
    assert!(estimators["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("estimator"));

    for comparison in [&frames, &exact, &rejected, &units, &estimators] {
        let path = dir.join(format!("{}.json", comparison["id"].as_str().unwrap()));
        std::fs::write(
            &path,
            serde_json::to_string_pretty(comparison).unwrap(),
        )
        .unwrap();
        let gate = atlas(&["check", path.to_str().unwrap(), "--json"]);
        assert!(
            gate.status.success(),
            "比较产物未通过三层闸：{}",
            combined(&gate)
        );
    }
}

#[test]
fn unknown_relation_and_missing_facts_stay_undetermined() {
    let dir = temp_dir("comparison-undetermined");
    let left = dir.join("coordinate.result.json");
    compute_run("coordinate_change", &left);
    let left = left.to_str().unwrap();

    let unknown = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.norm.a",
        left,
        "--right-output",
        "o.norm.b",
        "--relation",
        "procrustes_equivalent",
        "--tolerance",
        "0.05",
        "--domain",
        "Atlas 不认识的关系",
    ]);
    assert_eq!(outcome(&unknown), "undetermined");
    assert_eq!(unknown["execution_status"], "undetermined");
    assert!(unknown["reason"]
        .as_str()
        .unwrap_or_default()
        .contains("无法复算"));

    // 缺容差：可复算关系缺输入 → undetermined（不静默取默认值，也不再把
    // 一个外部统计关系挡在 CLI 外）。
    let missing = compare(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.norm.a",
        left,
        "--right-output",
        "o.norm.b",
        "--relation",
        "equal_within_tolerance",
        "--domain",
        "缺容差",
    ]);
    assert_eq!(outcome(&missing), "undetermined");
    assert_eq!(missing["execution_status"], "undetermined");
    assert!(missing["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item == "tolerance"));

    // 引用不存在的输出：报告现有输出，不猜。
    let wrong = atlas(&[
        "compute",
        "compare",
        left,
        "--left-output",
        "o.nope",
        left,
        "--right-output",
        "o.norm.b",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "不存在的输出",
    ]);
    assert_eq!(wrong.status.code(), Some(2));
    let text = combined(&wrong);
    assert!(text.contains("o.nope"), "{text}");
    assert!(text.contains("o.norm.a"), "{text}");
}

/// 两个实现、同一架构：包内都写 `model=M` / `corpus=D`，见证决定它们是不是同一个对象。
#[test]
fn cross_realization_comparison_is_decided_by_witnesses() {
    let dir = temp_dir("comparison-realizations");
    let a = dir.join("ra.result.json");
    let b = dir.join("rb.result.json");
    compute_run("realization_a", &a);
    compute_run("realization_b", &b);
    let a = a.to_str().unwrap();
    let b = b.to_str().unwrap();
    let corpus = r#"{"corpus":"sha256:f8ea94b84c82c4121ae255fac7d2fd9eb15c956e49ad083f92587f3b24fc3a78"}"#;
    let draw_a = r#"{"model":"sha256:a86a65dd055e019d131b86a10951fed1d6c0cc79515a1a7add20422c18018e89","corpus":"sha256:f8ea94b84c82c4121ae255fac7d2fd9eb15c956e49ad083f92587f3b24fc3a78"}"#;
    let draw_b = r#"{"model":"sha256:2e9489c559d8bf27fe383a9e012cad3e3bc356aaa68ecb32ff3d56e2d1b95f92","corpus":"sha256:f8ea94b84c82c4121ae255fac7d2fd9eb15c956e49ad083f92587f3b24fc3a78"}"#;

    let share = |extra: &[&str]| {
        let mut argv = vec![
            "compute",
            "compare",
            a,
            "--left-output",
            "o.coordinate.share",
            b,
            "--right-output",
            "o.coordinate.share",
            "--relation",
            "equal_within_tolerance",
            "--tolerance",
            "0.05",
            "--domain",
            "同架构两个参数抽取的坐标可表示份额",
        ];
        argv.extend_from_slice(extra);
        compare(&argv)
    };

    // 没有见证：两个 `M` 是不是同一个模型无从判断，只能 undetermined，且不带差值。
    let unwitnessed = share(&[]);
    assert_eq!(outcome(&unwitnessed), "undetermined");
    assert_eq!(unwitnessed["execution_status"], "undetermined");
    assert!(unwitnessed.get("difference").is_none(), "{unwitnessed}");
    for name in ["model", "corpus"] {
        assert!(unwitnessed["unexplained"]
            .as_array()
            .unwrap()
            .iter()
            .any(|item| item.as_str().unwrap_or_default().contains(name)));
    }

    // 同名引用 `M` 的见证不同：两侧是不同对象，按当前口径不可比且不带差值。
    // 跨实现比较若需要相减，必须另给显式映射/transport，不能只靠同名见证。
    let rejected = share(&["--left-witness", draw_a, "--right-witness", draw_b]);
    assert_eq!(outcome(&rejected), "incomparable");
    assert!(rejected.get("difference").is_none(), "{rejected}");
    assert!(rejected["unexplained"]
        .as_array()
        .unwrap()
        .iter()
        .any(|item| item.as_str().unwrap_or_default().contains("model")));

    // 范数与参数抽取无关：只有 corpus 撞名，见证一致就是同一个读数。
    let norm = compare(&[
        "compute",
        "compare",
        a,
        "--left-output",
        "o.reading.norm",
        b,
        "--right-output",
        "o.reading.norm",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "1e-12",
        "--domain",
        "两个实现共享同一读数",
        "--left-witness",
        corpus,
        "--right-witness",
        corpus,
    ]);
    assert_eq!(outcome(&norm), "approximate_within_tolerance");
    assert_eq!(norm["difference"], json!(0.0));

    // 见证指向这一侧没有的引用：必须报错，不能悄悄不生效。
    let stray = atlas(&[
        "compute",
        "compare",
        a,
        "--left-output",
        "o.reading.norm",
        b,
        "--right-output",
        "o.reading.norm",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "1e-12",
        "--domain",
        "多余见证",
        "--left-witness",
        draw_a,
        "--right-witness",
        corpus,
    ]);
    assert_eq!(stray.status.code(), Some(1));
    assert!(
        combined(&stray).contains("没有对应的引用"),
        "{}",
        combined(&stray)
    );

    // 非法 JSON 见证：用法错，不是运行失败。
    let malformed = atlas(&[
        "compute",
        "compare",
        a,
        "--left-output",
        "o.coordinate.share",
        b,
        "--right-output",
        "o.coordinate.share",
        "--relation",
        "equal_within_tolerance",
        "--tolerance",
        "0.05",
        "--domain",
        "坏见证",
        "--left-witness",
        "M",
    ]);
    assert_eq!(malformed.status.code(), Some(2));
    assert!(
        combined(&malformed).contains("--left-witness"),
        "{}",
        combined(&malformed)
    );
}

#[test]
fn committed_comparison_fixtures_are_reproducible() {
    let dir = temp_dir("comparison-committed");
    let coordinate = dir.join("coordinate.result.json");
    let low_rank = dir.join("low_rank.result.json");
    compute_run("coordinate_change", &coordinate);
    compute_run("low_rank_rewrite", &low_rank);

    // 已提交夹具的期望结论：与仓库里那份逐字段对齐（id 含路径，不比对）。
    let expectations: [(&str, &str, Option<f64>); 12] = [
        ("comparison.frames_norm.json", "approximate_within_tolerance", Some(0.0)),
        (
            "comparison.two_paths_exact.json",
            "exact_equivalent",
            Some(0.0),
        ),
        ("comparison.shares_rejected.json", "equivalence_rejected", Some(0.2)),
        ("comparison.estimators_incomparable.json", "incomparable", None),
        ("comparison.units_incomparable.json", "incomparable", None),
        ("comparison.realizations_unwitnessed.json", "undetermined", None),
        ("comparison.realizations_rejected.json", "incomparable", None),
        ("comparison.realizations_norm_exact.json", "exact_equivalent", Some(0.0)),
        ("comparison.architectures_norm_rejected.json", "incomparable", None),
        ("comparison.architectures_cosine_exact.json", "exact_equivalent", Some(0.0)),
        (
            "comparison.architecture_share_vs_cosine_incomparable.json",
            "incomparable",
            None,
        ),
        ("comparison.architectures_map_unvalidated.json", "incomparable", None),
    ];
    for (name, expected, difference) in expectations {
        let committed_path = workspace_root().join("data/functions_p2").join(name);
        let committed: Value = serde_json::from_str(&std::fs::read_to_string(&committed_path).unwrap())
            .unwrap();
        assert_eq!(committed["relation_outcome"], json!(expected), "{name}");
        match difference {
            Some(value) => {
                assert!(
                    (committed["difference"].as_f64().unwrap() - value).abs() < 1e-9,
                    "{name}"
                );
            }
            None => assert!(committed.get("difference").is_none(), "{name}"),
        }
        let gate = atlas(&["check", committed_path.to_str().unwrap(), "--json"]);
        assert!(gate.status.success(), "{name}：{}", combined(&gate));
    }
}

#[test]
fn comparison_rejects_invalid_or_ambiguous_computation_results() {
    // This result is deliberately self-contained: the comparison command must
    // validate its input even when no original computation is supplied.
    let dir = temp_dir("comparison-result-validation");
    let path = dir.join("result.json");
    let mut result = json!({
        "schema": "atlas.computation_result/2",
        "computation": "fixture",
        "status": "ok",
        "outputs": [{
            "id": "out",
            "quantity": "reading",
            "estimator": "fixture.estimator",
            "unit": "scalar",
            "derivation": {
                "value": 1.0,
                "method": "fixture.self_contained",
                "inputs": [],
                "provenance": {
                    "computation": "fixture",
                    "node": "out",
                    "port": "value",
                    "evaluator": "fixture"
                },
                "claim_boundary": {
                    "level": "unknown",
                    "statement": "self-contained fixture"
                }
            },
            "status": "ok",
            "value": 1.0
        }]
    });
    let invoke = || {
        let path = path.to_str().unwrap();
        atlas(&[
            "compute", "compare", path, "--left-output", "out",
            path, "--right-output", "out", "--relation", "equal_within_tolerance",
            "--tolerance", "0.01", "--domain", "self-contained fixture",
        ])
    };

    std::fs::write(&path, serde_json::to_vec(&result).unwrap()).unwrap();
    let control = invoke();
    assert!(control.status.success(), "valid control: {}", combined(&control));

    result["schema"] = json!("atlas.not_a_computation_result/1");
    std::fs::write(&path, serde_json::to_vec(&result).unwrap()).unwrap();
    let wrong_schema = invoke();
    assert!(!wrong_schema.status.success(), "invalid schema accepted: {}", combined(&wrong_schema));

    result["schema"] = json!("atlas.computation_result/2");
    let duplicate = result["outputs"][0].clone();
    result["outputs"].as_array_mut().unwrap().push(duplicate);
    std::fs::write(&path, serde_json::to_vec(&result).unwrap()).unwrap();
    let duplicate_id = invoke();
    assert!(!duplicate_id.status.success(), "duplicate output id accepted: {}", combined(&duplicate_id));
}

#[test]
fn check_rejects_a_comparison_with_a_forged_difference() {
    let dir = temp_dir("comparison-check-semantic");
    let path = dir.join("comparison.json");
    let original = workspace_root().join("data/functions_p2/comparison.two_paths_exact.json");
    let mut comparison: Value = serde_json::from_slice(&std::fs::read(original).unwrap()).unwrap();
    std::fs::write(&path, serde_json::to_vec(&comparison).unwrap()).unwrap();
    let check = || atlas(&["check", path.to_str().unwrap(), "--json"]);

    let control = check();
    assert!(control.status.success(), "valid control: {}", combined(&control));

    // The two saved operands are identical: a nonzero difference is fabricated.
    comparison["difference"] = json!(100.0);
    std::fs::write(&path, serde_json::to_vec(&comparison).unwrap()).unwrap();
    let forged = check();
    assert!(!forged.status.success(), "forged difference accepted: {}", combined(&forged));
}
