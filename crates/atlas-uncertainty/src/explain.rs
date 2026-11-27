//! `uncertainty.explain`：把预算摊开成人话，不改变任何数值。

use crate::{ErrorBudget, SCHEMA_EXPLANATION, UncertaintyExplanation};

/// `uncertainty.explain` 的实现体。
pub fn explain(budget: &ErrorBudget) -> UncertaintyExplanation {
    let mut items: Vec<String> = Vec::new();
    items.push(format!(
        "目标量 `{}`：状态 `{}`，值 {}，精确性声明 `{}`",
        budget.target,
        budget.status,
        budget
            .value
            .map(|value| value.to_string())
            .unwrap_or_else(|| "（没有可核对的点值；缺输入不补 0）".into()),
        budget.precision_claim
    ));
    if let Some(interval) = &budget.interval {
        items.push(format!(
            "区间 [{}, {}]{}，方法 `{}`，假设 {:?}",
            interval.low,
            interval.high,
            interval
                .unit
                .as_ref()
                .map(|unit| format!("（单位 {unit}）"))
                .unwrap_or_default(),
            interval.method,
            interval.assumptions
        ));
    } else {
        items.push("没有区间：要么分量不足，要么 AST 上存在没有区间规则的节点（见 issues）".into());
    }
    if let Some(distribution) = &budget.distribution {
        items.push(format!(
            "分布记录：族 `{}`，σ {}，σ 上界 {}，方法 `{}`",
            distribution.family,
            distribution
                .sd
                .map(|value| value.to_string())
                .unwrap_or_else(|| "missing（未声明相关性，不假设独立）".into()),
            distribution
                .sd_upper_bound
                .map(|value| value.to_string())
                .unwrap_or_else(|| "missing".into()),
            distribution.method
        ));
    }
    if let Some(level) = &budget.qualitative {
        items.push(format!("定性等级：`{level}`（取声明刻度里最靠后的一项）"));
    }
    for contribution in &budget.contributions {
        items.push(format!(
            "贡献 {}（{}）：量级 {}，占比 {}",
            contribution.name,
            contribution.kind,
            contribution
                .magnitude
                .map(|value| value.to_string())
                .unwrap_or_else(|| "不可算".into()),
            contribution
                .share
                .map(|value| format!("{:.3}", value))
                .unwrap_or_else(|| "不可算".into())
        ));
    }
    if budget.dominant.is_empty() {
        for reason in &budget.dominant_unknown {
            items.push(format!("主导来源不可判定：{reason}"));
        }
    } else {
        items.push(format!("主导来源：{}", budget.dominant.join("、")));
    }
    for term in &budget.excluded {
        items.push(format!("未计入：{} —— {}", term.name, term.reason));
    }
    for name in &budget.missing_components {
        items.push(format!("缺误差分量：`{name}`（因此整体不算精确值）"));
    }
    for name in &budget.unidentifiable {
        items.push(format!("不可识别/不可组合项：`{name}`"));
    }
    UncertaintyExplanation {
        schema: SCHEMA_EXPLANATION.into(),
        budget: budget.id.clone(),
        status: budget.status.clone(),
        items,
        dominant: budget.dominant.clone(),
        excluded: budget.excluded.iter().map(|term| term.name.clone()).collect(),
        unlocks: budget
            .issues
            .iter()
            .map(|issue| format!("{}：{}", issue.code, issue.unlock))
            .collect(),
        note: "解释只重述预算内容与解锁条件；不重算、不改状态、不新增假设".into(),
    }
}
