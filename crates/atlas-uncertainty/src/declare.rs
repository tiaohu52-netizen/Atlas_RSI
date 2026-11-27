//! `uncertainty.declare`：只校验声明，不做组合。
//!
//! 声明阶段不能产出任何「组合值」：那会把没算过的东西说成算过。这里检查
//! 名字唯一性、相关性范围、单位一致性、引用是否存在、公式能否编译，
//! 并把「没有声明分量的名字」如实列出来。

use std::collections::BTreeSet;

use atlas_core::Unit;
use serde_json::Value;

use crate::{
    component_index, BudgetIssue, ErrorBudget, ErrorBudgetRequest, SCHEMA_ERROR_BUDGET,
};

/// 单位标签解析成 `atlas-core` 的开放单位；解析不了就报具名缺陷，不猜。
pub(crate) fn parse_unit(label: &str) -> Result<Unit, String> {
    serde_json::from_value::<Unit>(Value::String(label.to_string()))
        .map_err(|error| format!("单位 `{label}` 无法解析：{error}"))
}

/// 请求自洽性检查（declare 与 propagate 共用同一套判据，不各写一份）。
pub(crate) fn validate(request: &ErrorBudgetRequest) -> (Vec<BudgetIssue>, BTreeSet<String>) {
    let mut issues: Vec<BudgetIssue> = Vec::new();
    let mut names: BTreeSet<String> = BTreeSet::new();

    let mut input_names: BTreeSet<String> = BTreeSet::new();
    for input in &request.inputs {
        if !input_names.insert(input.name.clone()) {
            issues.push(BudgetIssue::new(
                "duplicate_input",
                format!("inputs[{}]", input.name),
                format!("输入名 `{}` 重复；无法确定分量挂在哪一个上", input.name),
                "给每个输入唯一名字",
            ));
        }
        names.insert(input.name.clone());
    }
    let mut node_ids: BTreeSet<String> = BTreeSet::new();
    for node in &request.derivation {
        if !node_ids.insert(node.id.clone()) {
            issues.push(BudgetIssue::new(
                "duplicate_node",
                format!("derivation[{}]", node.id),
                format!("推导节点 id `{}` 重复", node.id),
                "给每个节点唯一 id",
            ));
        }
        names.insert(node.id.clone());
    }
    if !node_ids.contains(&request.target) && !input_names.contains(&request.target) {
        issues.push(BudgetIssue::new(
            "unknown_target",
            format!("target={}", request.target),
            format!("目标量 `{}` 既不是输入也不是推导节点输出", request.target),
            "把 target 指向 derivation 里的节点 id 或 inputs 里的名字",
        ));
    }

    let mut component_names: BTreeSet<String> = BTreeSet::new();
    for component in &request.components {
        if !component_names.insert(component.name.clone()) {
            issues.push(BudgetIssue::new(
                "duplicate_component",
                format!("components[{}]", component.name),
                format!("分量名 `{}` 重复", component.name),
                "给每个分量唯一名字",
            ));
        }
        for target in &component.applies_to {
            if !names.contains(target) {
                issues.push(BudgetIssue::new(
                    "unknown_reference",
                    format!("components[{}].applies_to", component.name),
                    format!("分量 `{}` 挂在不存在的名字 `{target}` 上", component.name),
                    format!("声明 `{target}`，或改掉 applies_to"),
                ));
            }
        }
        if component.applies_to.is_empty() && component.name.trim().is_empty() {
            issues.push(BudgetIssue::new(
                "unnamed_component",
                "components[]",
                "分量既没有名字也没有作用对象".to_string(),
                "给分量一个名字",
            ));
        }
    }

    // 单位一致性：不确定性必须与它描述的值同单位。
    // 分量可以通过 `input.components` 显式挂上，也可以通过 `applies_to` 作用到该输入；
    // 两条路径都要核对，否则 `applies_to` 会成为绕过单位检查的口子。
    let index = component_index(&request.components);
    for input in &request.inputs {
        let Some(label) = &input.unit else { continue };
        let Ok(unit) = parse_unit(label) else {
            issues.push(BudgetIssue::new(
                "unknown_unit",
                format!("inputs[{}].unit", input.name),
                format!("输入 `{}` 的单位标签解析失败", input.name),
                "使用 atlas-core 的单位标签",
            ));
            continue;
        };
        let mut names: BTreeSet<&str> = input.components.iter().map(|s| s.as_str()).collect();
        for component in &request.components {
            if component.applies_to.iter().any(|t| t == &input.name) {
                names.insert(component.name.as_str());
            }
        }
        for name in names {
            for component in index.get(name).into_iter().flatten() {
                if let Some(uncertainty) = &component.uncertainty {
                    for violation in uncertainty.violations(&unit, &format!("components[{}]", component.name)) {
                        issues.push(BudgetIssue::new(
                            "unit_mismatch",
                            format!("components[{}]", component.name),
                            violation,
                            "让误差声明与值的单位一致",
                        ));
                    }
                }
            }
        }
    }

    // 相关性声明：范围合法 + 引用存在的名字。
    for correlation in &request.correlations {
        if !correlation.coefficient.is_finite()
            || !(-1.0..=1.0).contains(&correlation.coefficient)
        {
            issues.push(BudgetIssue::new(
                "invalid_correlation",
                format!(
                    "correlations[{}~{}]",
                    correlation.left, correlation.right
                ),
                format!(
                    "相关系数 {} 不在 [-1, 1]；不裁剪、不取绝对值",
                    correlation.coefficient
                ),
                "给出合法的相关系数",
            ));
        }
        for side in [correlation.left.as_str(), correlation.right.as_str()] {
            if !names.contains(side) && !component_names.contains(side) {
                issues.push(BudgetIssue::new(
                    "unknown_reference",
                    format!("correlations[{}~{}]", correlation.left, correlation.right),
                    format!("相关性引用了未知名字 `{side}`"),
                    "声明该名字，或改掉相关性",
                ));
            }
        }
    }

    // 缺失分量：输入没有任何分量 → 整体不能升级成精确值。
    for input in &request.inputs {
        if input.components.is_empty() && index.get(&input.name).map(|v| v.is_empty()).unwrap_or(true)
        {
            issues.push(BudgetIssue::new(
                "missing_component",
                format!("inputs[{}].components", input.name),
                format!("输入 `{}` 没有声明任何误差分量", input.name),
                "声明该输入的误差来源，或明确它是精确输入",
            ));
        }
    }

    (issues, names)
}

/// `uncertainty.declare`：把声明照结构核一遍并原样保留。
pub fn declare(request: &ErrorBudgetRequest) -> ErrorBudget {
    let (mut issues, _names) = validate(request);

    for node in &request.derivation {
        if let Err(error) = atlas_formula::parser::parse_one(&node.formula) {
            issues.push(BudgetIssue::new(
                "formula_compile",
                format!("derivation[{}].formula", node.id),
                error.to_string(),
                "修正公式源；区间与导数都从这棵 AST 推出",
            ));
        }
    }

    let blocking = issues
        .iter()
        .any(|issue| !matches!(issue.code.as_str(), "missing_component"));
    let unidentifiable: Vec<String> = request
        .components
        .iter()
        .filter(|component| component.combinable == Some(false))
        .map(|component| component.name.clone())
        .collect();
    let missing_components: Vec<String> = request
        .inputs
        .iter()
        .filter(|input| input.components.is_empty())
        .map(|input| input.name.clone())
        .collect();

    ErrorBudget {
        schema: SCHEMA_ERROR_BUDGET.into(),
        id: request.id.clone(),
        target: request.target.clone(),
        status: if blocking {
            "invalid".into()
        } else {
            "declared".into()
        },
        value: None,
        interval: None,
        distribution: None,
        qualitative: None,
        dominant: Vec::new(),
        dominant_unknown: vec!["declare 阶段不做组合；主导来源要在 propagate 后才有".into()],
        contributions: Vec::new(),
        excluded: unidentifiable
            .iter()
            .map(|name| crate::ExcludedTerm {
                name: name.clone(),
                reason: "声明为不可组合".into(),
            })
            .collect(),
        missing_components,
        unidentifiable,
        precision_claim: "not_exact".into(),
        independence: "not_assumed".into(),
        undeclared_pairs: Vec::new(),
        applicability: request.applicability.clone(),
        issues,
        claim_boundary: "本产物只说明声明了什么；不含任何组合结果".into(),
        meta: request.meta.clone(),
    }
}
