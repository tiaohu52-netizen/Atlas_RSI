use super::*;
// 显式导入而不是依赖 `use super::*` 带出父模块的私有 `use`。
use serde_json::Value;

fn item(id: &str, answer: usize, values: &[f64], nll: f64) -> BenchmarkItem {
    BenchmarkItem { id: id.into(), subject: if id.starts_with('a') { "a".into() } else { "b".into() }, answer, choice_log_probs: values.into(), answer_nll: Some(nll), meta: Value::Null }
}

fn arm(id: &str, items: Vec<BenchmarkItem>) -> BenchmarkArm {
    BenchmarkArm { id: id.into(), items }
}

#[test]
fn scores_preserve_per_item_flips_and_nll() {
    let base = arm("base", vec![item("a0", 0, &[0.0, -1.0], 0.0), item("a1", 1, &[0.0, -1.0], 1.0), item("b0", 0, &[0.0, -1.0], 0.0)]);
    let masked = arm("mask", vec![item("a0", 0, &[-1.0, 0.0], 1.0), item("a1", 1, &[0.0, -1.0], 0.5), item("b0", 0, &[0.0, -1.0], 0.0)]);
    let result = compare_benchmark(&base, &masked).expect("paired comparison");
    assert_eq!(result.n, 3);
    assert!((result.delta_micro_accuracy + 1.0 / 3.0).abs() < 1e-12);
    assert!((result.delta_macro_accuracy + 0.25).abs() < 1e-12);
    assert_eq!(result.mean_delta_nll, Some(1.0 / 6.0));
    assert_eq!(result.by_subject["a"], -0.5);
    assert_eq!(result.by_subject["b"], 0.0);
    assert_eq!(result.items[0].delta_margin, -2.0);
}

#[test]
fn wrong_identity_or_nan_is_not_a_score() {
    let base = arm("base", vec![item("a0", 0, &[0.0, -1.0], 0.0)]);
    let other = arm("other", vec![item("b0", 0, &[0.0, -1.0], 0.0)]);
    assert!(compare_benchmark(&base, &other).is_err());
    let bad = arm("bad", vec![item("a0", 0, &[f64::NAN, -1.0], 0.0)]);
    assert!(compare_benchmark(&base, &bad).is_err());
}

/// 同一 (target, frame) 不能测两次：重复会偏袒某个区域，且没有证据意义。
#[test]
fn duplicate_region_measurements_are_rejected() {
    let region = |target: &str, frame: &str, gradient: f64| RegionMeasure {
        target: target.into(),
        frame: frame.into(),
        gradient_l2: gradient,
    };
    let ok = vec![region("a", "layer", 1.0), region("b", "layer", 2.0)];
    assert!(select_regions(&ok, 0.5, true).is_ok());

    let duplicated = vec![
        region("a", "layer", 1.0),
        region("a", "layer", 2.0),
        region("b", "layer", 3.0),
    ];
    let error = select_regions(&duplicated, 0.5, true).unwrap_err();
    assert!(error.contains("measured twice"), "{error}");

    // 同一 target 在不同 frame 是两条合法测量。
    let frames = vec![region("a", "layer", 1.0), region("a", "position", 2.0)];
    assert!(select_regions(&frames, 1.0, false).is_ok());
}

#[test]
fn measured_regions_include_positive_and_negative_controls() {
    let regions = vec![
        RegionMeasure { target: "l0".into(), frame: "native".into(), gradient_l2: 1.0 },
        RegionMeasure { target: "l1".into(), frame: "native".into(), gradient_l2: 3.0 },
        RegionMeasure { target: "l2".into(), frame: "native".into(), gradient_l2: 2.0 },
    ];
    assert_eq!(select_regions(&regions, 0.34, true).unwrap().iter().map(|item| item.target.as_str()).collect::<Vec<_>>(), ["l1", "l2"]);
    assert_eq!(select_regions(&regions, 0.34, false).unwrap()[0].target, "l0");
}
