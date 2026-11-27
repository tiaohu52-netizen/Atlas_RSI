//! P2 函数测试集：解析真值上的语言自检。
//!
//! 每个夹具的期望值都是手算的解析结果，不是「跑出来的输出」。这里同时验收
//! 等价 / 不可比 / 未确定 / 缺失四种状态不会被混写，且 Atlas 不会为缺的一侧编造数据。

mod common;

use common::{atlas, combined, response_batch, temp_dir, write_json};
use serde_json::{json, Value};

fn run_computation(name: &str) -> Value {
    let output = atlas(&[
        "compute",
        "run",
        &format!("data/functions_p2/{name}.computation.json"),
    ]);
    assert!(
        output.status.success(),
        "{}",
        combined(&output)
    );
    serde_json::from_slice(&output.stdout).expect("result json")
}

fn value_of(result: &Value, id: &str) -> f64 {
    result["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == id)
        .unwrap_or_else(|| panic!("缺少输出 {id}"))
        .get("value")
        .and_then(Value::as_f64)
        .unwrap_or_else(|| panic!("输出 {id} 没有数值"))
}

fn assert_close(actual: f64, expected: f64, label: &str) {
    assert!(
        (actual - expected).abs() <= 1e-12,
        "{label}：期望 {expected}，实得 {actual}"
    );
}

#[test]
fn coordinate_change_separates_invariants_from_coordinate_artifacts() {
    let check = atlas(&[
        "compute",
        "check",
        "data/functions_p2/coordinate_change.computation.json",
    ]);
    assert!(check.status.success(), "{}", combined(&check));

    let result = run_computation("coordinate_change");
    assert_eq!(result["status"], "ok");
    // 帧不变量：范数与自身对齐。
    assert_close(value_of(&result, "o.norm.a"), 5.0, "‖a‖");
    assert_close(value_of(&result, "o.norm.b"), 5.0, "‖b‖");
    assert_close(value_of(&result, "o.invariant.share"), 1.0, "‖b‖/‖a‖");
    assert_close(value_of(&result, "o.self.align"), 0.0, "自对齐残差");
    // 坐标假象：90° 旋转后逐元素差最大，但两个独立算子给出同一个 √2。
    let sqrt2 = (2.0_f64).sqrt();
    assert_close(value_of(&result, "o.dot"), 0.0, "⟨a,b⟩");
    assert_close(value_of(&result, "o.cos"), 0.0, "cos(a,b)");
    assert_close(value_of(&result, "o.align"), sqrt2, "align 上界");
    assert_close(
        value_of(&result, "o.coordinate.share"),
        sqrt2,
        "‖a−b‖/‖a‖",
    );
    assert!(
        (value_of(&result, "o.coordinate.share") - value_of(&result, "o.align")).abs() <= 1e-15,
        "两条独立路径（align 与 ‖a−b‖/‖a‖）必须给同一个解析值"
    );
}

#[test]
fn low_rank_rewrite_hits_the_analytic_projection_identities() {
    let result = run_computation("low_rank_rewrite");
    assert_eq!(result["status"], "ok");
    // a=(3,4) 投到 d=(1,0)：3-4-5 勾股三元组就是解析真值。
    assert_close(value_of(&result, "o.norm.full"), 5.0, "‖a‖");
    assert_close(value_of(&result, "o.norm.proj"), 3.0, "‖proj‖");
    assert_close(value_of(&result, "o.norm.residual"), 4.0, "‖a−proj‖");
    assert_close(value_of(&result, "o.represented.share"), 0.6, "可表示份额");
    assert_close(value_of(&result, "o.unrepresented.share"), 0.8, "未表示份额");
    assert_close(value_of(&result, "o.direction.cos"), 0.6, "cos(a,d)");
    assert_close(
        value_of(&result, "o.direction.align"),
        2.0_f64 / 5.0_f64.sqrt(),
        "align 残差上界 2/√5",
    );
    assert_close(
        value_of(&result, "o.budget.affordance"),
        0.6,
        "饱和可供性份额 needed/available = 3/5",
    );
    // 范数份额不互补到 1（0.6 + 0.8 = 1.4）；互补的是**平方**份额。
    // 勾股恒等式在这里是可检查的解析事实：Atlas 报出的三个范数必须满足它。
    let (full, projected, residual) = (
        value_of(&result, "o.norm.full"),
        value_of(&result, "o.norm.proj"),
        value_of(&result, "o.norm.residual"),
    );
    assert_close(
        projected * projected + residual * residual,
        full * full,
        "‖proj‖² + ‖a−proj‖² = ‖a‖²",
    );
}

#[test]
fn the_four_states_stay_distinct_in_one_package() {
    let result = run_computation("four_states");
    assert_eq!(result["status"], "partial");
    let states: Vec<(&str, &str)> = result["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|item| {
            (
                item["id"].as_str().unwrap(),
                item["status"].as_str().unwrap(),
            )
        })
        .collect();
    assert_eq!(
        states,
        vec![
            ("o.norm", "ok"),
            ("o.verdict", "undetermined"),
            ("o.spectral", "needs_backend"),
            ("o.head.count", "missing"),
        ]
    );

    let verdict = result["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "o.verdict")
        .unwrap();
    assert_eq!(verdict["value"], json!(null));
    assert_eq!(verdict["undetermined"]["missing"], json!(["reference"]));
    let facet = result["outputs"]
        .as_array()
        .unwrap()
        .iter()
        .find(|item| item["id"] == "o.head.count")
        .unwrap();
    assert!(
        facet["reason"]
            .as_str()
            .unwrap()
            .contains("没有声明 facet `head_count`"),
        "{}",
        facet
    );

    // 产物门只报那一条该报的：缺参照的 L3 裁定；其余规则不该连带误报。
    let gate = atlas(&[
        "check",
        "data/functions_p2/four_states.computation.json",
        "--json",
    ]);
    assert_eq!(gate.status.code(), Some(1));
    let report: Value = serde_json::from_slice(&gate.stdout).unwrap();
    let failing: Vec<&str> = report["checks"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|item| !item["ok"].as_bool().unwrap())
        .map(|item| item["name"].as_str().unwrap())
        .collect();
    assert_eq!(failing, vec!["lint:graph.reference_required"], "{failing:?}");
}

#[test]
fn a_composite_reading_preserves_the_value_without_a_comparison_claim() {
    let mut graph: Value = serde_json::from_str(include_str!("../../../data/functions_p2/four_states.computation.json")).unwrap();
    let ratio = graph["outputs"].as_array_mut().unwrap().iter_mut().find(|v| v["id"] == "o.verdict").unwrap();
    ratio.as_object_mut().unwrap().remove("require_reference");
    let dir = temp_dir("raw-ratio");
    let path = dir.join("computation.json");
    write_json(&path, &graph);
    let result = atlas(&["compute", "run", path.to_str().unwrap()]);
    assert!(result.status.success(), "{}", combined(&result));
    assert_close(value_of(&serde_json::from_slice(&result.stdout).unwrap(), "o.verdict"), 5.0, "ratio");
    let check = atlas(&["check", path.to_str().unwrap(), "--json"]);
    assert!(check.status.success(), "{}", combined(&check));
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn contrast_refuses_to_invent_the_missing_space() {
    // 只留下 activation：没有参数侧就不做跨空间对照，也不把缺的一侧当 0。
    let mut single = response_batch();
    single["spaces"] = json!([{"id": "activation", "kind": "activation",
                               "target": "h", "frame": "activation.frame"}]);
    for key in ["directions", "measurements"] {
        single[key] = Value::Array(
            single[key]
                .as_array()
                .unwrap()
                .iter()
                .filter(|item| item["space"].as_str() == Some("activation"))
                .cloned()
                .collect(),
        );
    }
    let dir = temp_dir("single-space-contrast");
    let artifact = dir.join("response.artifact.json");
    write_json(&artifact, &single);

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
    ]);
    assert_eq!(run.status.code(), Some(2));
    let text = combined(&run);
    assert!(text.contains("parameter"), "{text}");
    assert!(text.contains("activation"), "{text}");
}

/// 跨实现与跨架构：同一份解析输入，读出方向 / 架构变了，哪些量跟着变、哪些不变。
#[test]
fn cross_realization_and_cross_architecture_values_are_analytic() {
    let narrow = run_computation("architecture_narrow");
    let broad = run_computation("architecture_broad");
    let realization_a = run_computation("realization_a");
    let realization_b = run_computation("realization_b");

    // 读数的范数是输入的性质：两个架构、两个抽取都给出 5。
    for (label, result) in [
        ("architecture_broad", &broad),
        ("architecture_narrow", &narrow),
        ("realization_a", &realization_a),
        ("realization_b", &realization_b),
    ] {
        assert_close(value_of(result, "o.reading.norm"), 5.0, &format!("{label} 输入范数"));
    }
    // 余弦同样只属于输入对：窄架构与宽架构都是 3/5。
    assert_close(value_of(&narrow, "o.reading.cosine"), 0.6, "窄架构余弦");
    assert_close(value_of(&broad, "o.reading.cosine"), 0.6, "宽架构余弦");

    // 读出范数是架构 / 抽取的性质：恒等读出 5、投影读出 3、d=(1,0) 抽取 3、d=(0,1) 抽取 4。
    assert_close(value_of(&broad, "o.out.norm"), 5.0, "恒等架构读出范数");
    assert_close(value_of(&narrow, "o.out.norm"), 3.0, "rank-1 架构读出范数");
    assert_close(value_of(&realization_a, "o.projection.norm"), 3.0, "抽取 a 投影范数");
    assert_close(value_of(&realization_b, "o.projection.norm"), 4.0, "抽取 b 投影范数");

    // 可表示份额随抽取（0.6 / 0.8）与架构（0.6）变化；互补的是平方份额，不是份额本身。
    assert_close(value_of(&realization_a, "o.coordinate.share"), 0.6, "抽取 a 份额");
    assert_close(value_of(&realization_b, "o.coordinate.share"), 0.8, "抽取 b 份额");
    assert_close(value_of(&narrow, "o.coordinate.share"), 0.6, "窄架构份额");
    let (a, b) = (0.6_f64, 0.8_f64);
    assert!(
        (a + b - 1.4).abs() <= 1e-12 && (a * a + b * b - 1.0).abs() <= 1e-12,
        "两个互相垂直的抽取：范数份额相加 1.4，平方份额才互补"
    );

    // 包内引用名相同不代表同一个对象：架构不同的两个包都写 `M`。
    for result in [&narrow, &broad, &realization_a, &realization_b] {
        let models: Vec<&str> = result["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|item| item.get("model").and_then(Value::as_str))
            .collect();
        assert!(models.iter().all(|id| *id == "M"), "{models:?}");
        assert!(
            result["outputs"].as_array().unwrap().iter().all(|item| item
                .get("corpus")
                .and_then(Value::as_str)
                == Some("D")),
            "语料引用应统一是包内 id D"
        );
    }
}
