//! `uncertainty.propagate` 的内部件：名字级状态与逐名字的区间/标准差摘要。
//!
//! 拆出来是为了单文件 < 800 行（设计 PY-10「禁止巨石文件」）；逻辑与 `propagate` 同源。

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    bound::Bound, BudgetIssue, CorrelationDecl, ErrorBudgetRequest, ErrorComponent, ExcludedTerm,
    Uncertainty,
};

#[derive(Debug, Clone, Default)]
pub(crate) struct NameState {
    /// 点值。
    pub(crate) value: Option<f64>,
    /// 保守区间。
    pub(crate) interval: Option<Bound>,
    /// 区间是怎么来的（方法名，可核对）。
    pub(crate) interval_method: String,
    /// 标准差（只在相关性齐全时才算得出）。
    pub(crate) sd: Option<f64>,
    /// 标准差上界（Minkowski；不假设独立）。
    pub(crate) sd_bound: Option<f64>,
    /// 对叶子的总导数（链式法则累积）。
    pub(crate) gradient: BTreeMap<String, f64>,
    /// 该名字是否有任何误差声明。
    pub(crate) declared: bool,
}

pub(crate) fn components_for<'a>(
    request: &'a ErrorBudgetRequest,
    name: &str,
) -> Vec<&'a ErrorComponent> {
    let mut out: Vec<&ErrorComponent> = Vec::new();
    if let Some(input) = request.inputs.iter().find(|item| item.name == name) {
        for declared in &input.components {
            if let Some(found) = request.components.iter().find(|item| item.name == *declared) {
                out.push(found);
            }
        }
    }
    for component in &request.components {
        if component.name == name || component.applies_to.iter().any(|item| item == name) {
            if !out.iter().any(|existing| existing.name == component.name) {
                out.push(component);
            }
        }
    }
    out
}

pub(crate) fn correlation_of(correlations: &[CorrelationDecl], left: &str, right: &str) -> Option<f64> {
    correlations.iter().find_map(|entry| {
        if (entry.left == left && entry.right == right) || (entry.left == right && entry.right == left)
        {
            Some(entry.coefficient)
        } else {
            None
        }
    })
}

/// 把一个名字的声明折成（区间, 标准差候选）。
///
/// 规则：没有分位数边界声明就不取分位当区间；没有分布声明就不把标准差换成区间；
/// 多个标准差分量之间缺相关性 ⇒ 该名字的标准差本身未知（不假设独立）。
pub(crate) fn summarize_name(
    request: &ErrorBudgetRequest,
    name: &str,
    state_value: Option<f64>,
    issues: &mut Vec<BudgetIssue>,
    excluded: &mut Vec<ExcludedTerm>,
    unidentifiable: &mut BTreeSet<String>,
) -> (Option<Bound>, Vec<String>, bool, Vec<String>) {
    let components = components_for(request, name);
    if components.is_empty() {
        return (None, Vec::new(), false, Vec::new());
    }
    let mut bounds: Vec<Bound> = Vec::new();
    let mut methods: Vec<String> = Vec::new();
    let mut sd_names: Vec<String> = Vec::new();
    let mut has_numeric = false;

    for component in &components {
        if component.combinable == Some(false) {
            unidentifiable.insert(component.name.clone());
            excluded.push(ExcludedTerm {
                name: component.name.clone(),
                reason: "声明为不可组合（不可识别的语义缺口不折进区间）".to_string(),
            });
            continue;
        }
        match &component.uncertainty {
            Some(Uncertainty::Interval {
                low,
                high,
                method,
                ..
            }) => {
                // 声明的界是主张不是计算结果：端点逐字采纳，不做 ulp 外扩。
                bounds.push(Bound::declared(*low, *high));
                methods.push(format!("declared_interval[{method}]"));
                has_numeric = true;
            }
            Some(Uncertainty::Quantiles { values, method, .. }) => {
                match &component.quantile_bounds {
                    Some(bounds_decl) => {
                        let low = values.get(&bounds_decl.low).copied();
                        let high = values.get(&bounds_decl.high).copied();
                        match (low, high) {
                            (Some(low), Some(high)) => {
                                // 分位值是声明的直接查表，没有算术 ⇒ 同样逐字采纳。
                                bounds.push(Bound::declared(low, high));
                                methods.push(format!(
                                    "declared_quantiles[{method}] {}..{}",
                                    bounds_decl.low, bounds_decl.high
                                ));
                                has_numeric = true;
                            }
                            _ => {
                                issues.push(BudgetIssue::new(
                                    "quantile_keys_missing",
                                    format!("components[{}]", component.name),
                                    format!(
                                        "声明的分位键 {:?}/{:?} 不在 Quantiles 里",
                                        bounds_decl.low, bounds_decl.high
                                    ),
                                    "改掉 quantile_bounds，或补上这些分位",
                                ));
                                excluded.push(ExcludedTerm {
                                    name: component.name.clone(),
                                    reason: "分位数边界键找不到对应值".into(),
                                });
                            }
                        }
                    }
                    None => {
                        issues.push(BudgetIssue::new(
                            "quantile_bounds_undeclared",
                            format!("components[{}]", component.name),
                            "有分位数声明但没声明用哪两端作区间；不自行挑分位".to_string(),
                            "补 quantile_bounds{low,high}",
                        ));
                        excluded.push(ExcludedTerm {
                            name: component.name.clone(),
                            reason: "分位数没有声明边界键".into(),
                        });
                    }
                }
            }
            Some(Uncertainty::Sd { value, method, .. }) => {
                sd_names.push(component.name.clone());
                has_numeric = true;
                if let Some(distribution) = &component.distribution {
                    match state_value {
                        Some(point) => {
                            let half = distribution.multiplier.abs() * *value;
                            bounds.push(Bound::new(point - half, point + half));
                            methods.push(format!(
                                "declared_sd_to_interval[{}×{};{}]",
                                distribution.family, distribution.multiplier, method
                            ));
                        }
                        None => issues.push(BudgetIssue::new(
                            "no_value_for_sd",
                            format!("components[{}]", component.name),
                            "要把标准差换成区间需要值；值缺失时不猜中心".to_string(),
                            "补上该名字的 value",
                        )),
                    }
                } else {
                    issues.push(BudgetIssue::new(
                        "no_distribution",
                        format!("components[{}]", component.name),
                        "只有标准差声明、没有分布声明；不假设正态、不自行取 1σ 当区间".to_string(),
                        "补 distribution{family,multiplier}，或改成分量区间声明",
                    ));
                }
            }
            Some(Uncertainty::External { source, .. }) => {
                issues.push(BudgetIssue::new(
                    "external_uncertainty",
                    format!("components[{}]", component.name),
                    format!("外部不确定性（来源 `{source}`）：结构不归本组件解释，不进组合"),
                    "把它转成可核对的区间/分布声明",
                ));
                excluded.push(ExcludedTerm {
                    name: component.name.clone(),
                    reason: format!("外部不确定性（{source}）"),
                });
            }
            None => {
                if component.qualitative.is_none() {
                    issues.push(BudgetIssue::new(
                        "component_without_uncertainty",
                        format!("components[{}]", component.name),
                        "分量既没有定量声明也没有定性等级".to_string(),
                        "补 uncertainty 或 qualitative",
                    ));
                }
            }
        }
    }

    let interval = if bounds.is_empty() {
        None
    } else {
        // 多个区间取并（hull）：保守外扩，不假装能收窄。
        let low = bounds.iter().map(|bound| bound.low).fold(f64::INFINITY, f64::min);
        let high = bounds.iter().map(|bound| bound.high).fold(f64::NEG_INFINITY, f64::max);
        Some(Bound {
            low,
            high,
            empty: low > high,
        })
    };
    let _ = has_numeric;
    (interval, sd_names, !components.is_empty(), methods)
}

/// 一个名字的标量标准差：多个 sd 分量之间必须声明相关性。
pub(crate) fn name_sd(
    request: &ErrorBudgetRequest,
    name: &str,
    sd_names: &[String],
    issues: &mut Vec<BudgetIssue>,
    undeclared_pairs: &mut BTreeSet<String>,
) -> Option<f64> {
    let components = request.components.clone();
    let sigma_of = |component_name: &str| -> Option<f64> {
        components
            .iter()
            .find(|item| item.name == component_name)
            .and_then(|item| match &item.uncertainty {
                Some(Uncertainty::Sd { value, .. }) => Some(*value),
                _ => None,
            })
    };
    let mut values: Vec<(String, f64)> = Vec::new();
    for component_name in sd_names {
        match sigma_of(component_name) {
            Some(value) => values.push((component_name.clone(), value)),
            None => return None,
        }
    }
    if values.is_empty() {
        // 没有 Sd 分量 ⇒ 没有标准差。返回 None 而不是 0.0：把「没声明」当成 σ=0
        // 就是编造标准差。
        return None;
    }
    if values.len() == 1 {
        return Some(values[0].1);
    }
    let mut variance = 0.0;
    for (index, (left, sigma_left)) in values.iter().enumerate() {
        variance += sigma_left * sigma_left;
        for (right, sigma_right) in values.iter().skip(index + 1) {
            let Some(rho) = correlation_of(&request.correlations, left, right) else {
                undeclared_pairs.insert(format!("{left}~{right}"));
                issues.push(BudgetIssue::new(
                    "independence_not_declared",
                    format!("correlations[{left}~{right}]"),
                    format!("分量 `{left}` 与 `{right}` 没有声明相关性；不假设独立，因此该名字的标准差算不出"),
                    "声明这两个分量的相关系数（含依据）",
                ));
                return None;
            };
            variance += 2.0 * rho * sigma_left * sigma_right;
        }
    }
    if variance < 0.0 {
        issues.push(BudgetIssue::new(
            "negative_variance",
            format!("name[{name}]"),
            format!("声明的相关结构给出的方差为 {variance}；不开根、不取绝对值"),
            "检查相关系数是否自洽（相关矩阵须半正定）",
        ));
        return None;
    }
    Some(variance.sqrt())
}
