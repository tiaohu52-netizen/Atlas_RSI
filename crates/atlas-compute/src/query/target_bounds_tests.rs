//! `QueryTarget::bounds`：目标约束不许用默认值补齐，也不许被静默放弃。
//!
//! 这条闸的来历：`solve.rs` 与 `solve/invert.rs` 各抄了一遍 `eq` / `in_interval` 的解释，
//! 两处都写 `unwrap_or_default()` / `unwrap_or(±∞)`，区间求解对未知 op 更是 `continue`。
//! 于是「没声明目标值」被解成「目标就是 0.0」、「没实现的约束」被当成满足 ——
//! 求解器可以报告一个满足**不存在约束**的解。契约侧 `check_target` 早就要求这些字段必填，
//! 现在是把同一份要求收成一份实现（`QueryTarget::bounds`），两边共用。
//!
//! 构造一律走 JSON：字段清单归契约管，测试不该抄一份 Rust 结构体。

use crate::query::QueryTarget;
use serde_json::json;

fn target(value: serde_json::Value) -> QueryTarget {
    serde_json::from_value(value).expect("目标声明必须成形")
}

#[test]
fn eq_with_declared_value_and_tolerance_yields_the_closed_bounds() {
    let bounds = target(json!({"output": "o0", "op": "eq", "value": 3.0, "tolerance": 0.5}))
        .bounds()
        .expect("eq 声明齐了就该给出区间");
    assert_eq!(bounds, [2.5, 3.5]);
}

#[test]
fn missing_fields_are_named_rather_than_filled_with_zero_or_infinity() {
    let cases = [
        (
            json!({"output": "o0", "op": "eq", "tolerance": 0.1}),
            ["value".to_string(), "不补 0.0".to_string()],
        ),
        (
            json!({"output": "o0", "op": "eq", "value": 1.0}),
            ["tolerance".to_string(), "不补 0".to_string()],
        ),
        (
            json!({"output": "o0", "op": "in_interval", "low": 0.0}),
            ["high".to_string(), "不补 +∞".to_string()],
        ),
        (
            json!({"output": "o0", "op": "in_interval", "high": 1.0}),
            ["low".to_string(), "不补 -∞".to_string()],
        ),
    ];
    for (raw, needles) in cases {
        let problem = target(raw.clone())
            .bounds()
            .expect_err("缺字段的约束不能靠默认值补齐");
        for needle in needles {
            assert!(
                problem.contains(&needle),
                "{needle:?} 应出现在报错里；实际：{problem}（输入 {raw}）"
            );
        }
    }
}

#[test]
fn an_unimplemented_constraint_kind_is_refused_not_silently_dropped() {
    let problem = target(json!({"output": "o0", "op": "lt", "value": 1.0}))
        .bounds()
        .expect_err("未实现的 op 必须报错，不能 continue 掉这条约束");
    assert!(problem.contains("没有实现"), "实际：{problem}");
    assert!(problem.contains("放弃"), "要说清丢掉约束的后果：{problem}");
}

#[test]
fn impossible_or_non_finite_requirements_are_refused() {
    for raw in [
        json!({"output": "o0", "op": "eq", "value": 1.0, "tolerance": -0.5}),
        json!({"output": "o0", "op": "eq", "value": f64::NAN, "tolerance": 0.5}),
        json!({"output": "o0", "op": "in_interval", "low": 2.0, "high": 1.0}),
        json!({"output": "o0", "op": "in_interval", "low": 0.0, "high": f64::INFINITY}),
    ] {
        assert!(
            target(raw.clone()).bounds().is_err(),
            "这样的约束不该被当成可满足：{raw}"
        );
    }
}
