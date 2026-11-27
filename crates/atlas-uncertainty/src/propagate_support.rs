//! `uncertainty.propagate` 的内部件：未决产物、定性组合、拓扑序与参数就绪检查。
//!
//! 拆出来是为了单文件 < 800 行（设计 PY-10「禁止巨石文件」）；逻辑与 `propagate` 同源。

use std::collections::{BTreeMap, BTreeSet};

use crate::propagate_names::NameState;
use crate::{BudgetIssue, ErrorBudget, ErrorBudgetRequest, ExcludedTerm, SCHEMA_ERROR_BUDGET};

pub(crate) fn undetermined(
    request: &ErrorBudgetRequest,
    issues: Vec<BudgetIssue>,
    excluded: Vec<ExcludedTerm>,
    unidentifiable: BTreeSet<String>,
    undeclared_pairs: BTreeSet<String>,
    missing_components: Vec<String>,
) -> ErrorBudget {
    ErrorBudget {
        schema: SCHEMA_ERROR_BUDGET.into(),
        id: request.id.clone(),
        target: request.target.clone(),
        status: "undetermined".into(),
        value: None,
        interval: None,
        distribution: None,
        qualitative: None,
        dominant: Vec::new(),
        dominant_unknown: vec!["组合没有成立：见 issues".into()],
        contributions: Vec::new(),
        excluded,
        missing_components,
        unidentifiable: unidentifiable.into_iter().collect(),
        precision_claim: "not_exact".into(),
        independence: "not_assumed".into(),
        undeclared_pairs: undeclared_pairs.into_iter().collect(),
        applicability: request.applicability.clone(),
        issues,
        claim_boundary: "不可组合时不给伪精确；缺什么写在 issues 里".into(),
        meta: request.meta.clone(),
    }
}

/// 定性等级组合：取声明刻度里最靠后的那个（有序刻度是数据，不是本 crate 的表）。
pub(crate) fn combine_qualitative(request: &ErrorBudgetRequest, issues: &mut Vec<BudgetIssue>) -> Option<String> {
    let declared: Vec<(&str, &str)> = request
        .components
        .iter()
        .filter_map(|component| {
            component
                .qualitative
                .as_deref()
                .map(|level| (component.name.as_str(), level))
        })
        .collect();
    if declared.is_empty() {
        return None;
    }
    if request.qualitative_scale.is_empty() {
        issues.push(BudgetIssue::new(
            "qualitative_scale_missing",
            "qualitative_scale",
            "有定性等级但没有声明有序刻度；不自行排出高低".to_string(),
            "声明 qualitative_scale（有序名单）",
        ));
        return None;
    }
    let mut best: Option<(usize, String)> = None;
    for (name, level) in declared {
        match request.qualitative_scale.iter().position(|item| item == level) {
            Some(position) => {
                if best.as_ref().map(|(index, _)| position > *index).unwrap_or(true) {
                    best = Some((position, level.to_string()));
                }
            }
            None => issues.push(BudgetIssue::new(
                "qualitative_level_unknown",
                format!("components[{name}].qualitative"),
                format!("定性等级 `{level}` 不在声明的刻度里"),
                format!("把 `{level}` 加进 qualitative_scale，或改掉等级"),
            )),
        }
    }
    best.map(|(_, level)| level)
}

/// 节点定序：引用关系（含 `depends`）做拓扑；发现环返回环名。
pub(crate) fn node_order(
    request: &ErrorBudgetRequest,
    states: &BTreeMap<String, NameState>,
) -> Result<Vec<String>, String> {
    let ids: Vec<String> = request.derivation.iter().map(|node| node.id.clone()).collect();
    let mut remaining: Vec<String> = ids.clone();
    let mut done: BTreeSet<String> = states.keys().cloned().collect();
    let mut order: Vec<String> = Vec::new();
    let mut guard = 0;
    while !remaining.is_empty() {
        guard += 1;
        if guard > ids.len() + 1 {
            return Err(remaining.join(" → "));
        }
        let before = remaining.len();
        remaining.retain(|id| {
            let node = request
                .derivation
                .iter()
                .find(|item| item.id == *id)
                .expect("节点存在");
            let ready = node
                .depends
                .iter()
                .all(|name| done.contains(name) || *name == *id)
                && formula_params_ready(request, id, &done);
            if ready {
                order.push(id.clone());
                done.insert(id.clone());
                false
            } else {
                true
            }
        });
        if remaining.len() == before {
            return Err(remaining.join(" → "));
        }
    }
    Ok(order)
}

/// 节点的公式形参是否都已就绪（叶子输入或已完成节点）。
pub(crate) fn formula_params_ready(
    request: &ErrorBudgetRequest,
    id: &str,
    done: &BTreeSet<String>,
) -> bool {
    let Some(source) = request
        .derivation
        .iter()
        .find(|node| node.id == id)
        .map(|node| node.formula.clone())
    else {
        return false;
    };
    match atlas_formula::parser::parse_one(&source) {
        Ok(formula) => formula
            .params
            .iter()
            .all(|param| done.contains(&param.name)),
        Err(_) => true, // 语法问题由别处点名报告，这里不重复判环
    }
}
