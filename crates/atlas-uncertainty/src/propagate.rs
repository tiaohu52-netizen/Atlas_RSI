//! `uncertainty.propagate`：沿推导 DAG 组合误差。
//!
//! 两条互相独立、各自成立的路径：
//!
//! 1. **区间路径**：`atlas-formula` 的 [`interval::eval`] 沿 AST 逐节点求保守区间。
//!    覆盖不到的节点（数组归约、分母跨 0……）返回 [`NotAnalyzable`]，这里点名转述，
//!    不放宽成无界、也不猜。
//! 2. **一阶线性路径**：`atlas-formula` 的 [`ad::partial`] 从同一棵 AST 出敏感度，
//!    跨节点用链式法则合成对叶子的总导数；方差只在**每一对相关性都被声明**时才算，
//!    否则只给对任意相关结构都成立的 Minkowski 上界，并列出没声明的名字对。
//!
//! 这两条都不需要本 crate 自己实现算术。

use std::collections::{BTreeMap, BTreeSet};

use atlas_formula::{
    ad::{partial, Dual},
    interval::{eval as interval_eval, NotAnalyzable},
    Library, Value as FormulaValue,
};

use crate::{
    bound::Bound, component_index, validate, BudgetIssue, Contribution,
    DistributionRecord, ErrorBudget, ErrorBudgetRequest, ExcludedTerm,
    IntervalRecord, SCHEMA_ERROR_BUDGET,
};

/// 一个名字（输入叶子或推导节点输出）在组合过程中的状态。
use crate::propagate_names::{
    components_for, correlation_of, name_sd, summarize_name, NameState,
};
use crate::propagate_support::{
    combine_qualitative, node_order, undetermined,
};


/// 组合一个 DAG。
pub fn propagate(request: &ErrorBudgetRequest) -> ErrorBudget {
    let (mut issues, _names) = validate(request);
    // 声明层的 blocking 缺陷（单位不一致、未知单位、重复名字、非法相关性…）必须挡住
    // 精确性声明：否则 `unit_mismatch` 只进 `issues`，`precision_claim` 仍是 `bounded`。
    // `missing_component` 与 `declare` 同口径，不算 blocking（它由 `clean` 单独把关）。
    let declaration_blocking = issues
        .iter()
        .any(|issue| !matches!(issue.code.as_str(), "missing_component"));
    let mut excluded: Vec<ExcludedTerm> = Vec::new();
    let mut unidentifiable: BTreeSet<String> = BTreeSet::new();
    let mut undeclared_pairs: BTreeSet<String> = BTreeSet::new();
    let mut missing_components: Vec<String> = Vec::new();

    // 库 = 随二进制分发的公式（数据）+ 请求声明的额外源 + 节点公式。
    let mut sources: Vec<&str> = atlas_formula::shipped_sources().to_vec();
    for extra in &request.formula_sources {
        sources.push(extra.as_str());
    }
    for node in &request.derivation {
        sources.push(node.formula.as_str());
    }
    let library = match Library::from_sources(&sources) {
        Ok(library) => library,
        Err(error) => {
            issues.push(BudgetIssue::new(
                "formula_compile",
                "formula_sources",
                error.to_string(),
                "修正公式源；组合完全依赖这棵 AST",
            ));
            return undetermined(request, issues, excluded, unidentifiable, undeclared_pairs, missing_components);
        }
    };

    let mut states: BTreeMap<String, NameState> = BTreeMap::new();
    for input in &request.inputs {
        let (interval, sd_names, _has_components, methods) = summarize_name(
            request,
            &input.name,
            input.value,
            &mut issues,
            &mut excluded,
            &mut unidentifiable,
        );
        let interval_method = methods.join(";");
        let sd = name_sd(request, &input.name, &sd_names, &mut issues, &mut undeclared_pairs);
        let declared = !components_for(request, &input.name).is_empty();
        if !declared {
            missing_components.push(input.name.clone());
        }
        let mut gradient: BTreeMap<String, f64> = BTreeMap::new();
        gradient.insert(input.name.clone(), 1.0);
        states.insert(
            input.name.clone(),
            NameState {
                value: input.value,
                interval,
                interval_method,
                sd,
                sd_bound: sd,
                gradient,
                declared,
            },
        );
    }

    // 节点定序：depends + 引用到的名字共同决定；成环就停。
    let order = match node_order(request, &states) {
        Ok(order) => order,
        Err(cycle) => {
            issues.push(BudgetIssue::new(
                "cycle",
                "derivation",
                format!("推导 DAG 成环：{cycle}；不在有环图上传播误差"),
                "去掉一条依赖边",
            ));
            return undetermined(request, issues, excluded, unidentifiable, undeclared_pairs, missing_components);
        }
    };

    for node_id in &order {
        if !request.derivation.iter().any(|item| item.id == *node_id) {
            continue;
        }
        let compiled = match library.get(node_id) {
            Some(compiled) => compiled,
            None => {
                issues.push(BudgetIssue::new(
                    "node_formula_missing",
                    format!("derivation[{node_id}]"),
                    format!("节点 `{node_id}` 的公式名与节点 id 不一致，库里找不到它"),
                    "让 `formula <id>(…) = …` 的名字等于节点 id",
                ));
                continue;
            }
        };
        let formula = &compiled.formula;
        let params: Vec<String> = formula.params.iter().map(|item| item.name.clone()).collect();

        // 点值：全部操作数有值才求；缺值不补 0。
        let mut state = NameState::default();
        // 取值一次、显式判空：值缺失就如实报缺失，不补 0（no_silent_fallback）。
        let scalars: BTreeMap<&str, f64> = params
            .iter()
            .filter_map(|name| {
                states
                    .get(name)
                    .and_then(|entry| entry.value)
                    .map(|value| (name.as_str(), value))
            })
            .collect();
        let values_complete = params.iter().all(|name| scalars.contains_key(name.as_str()));
        if values_complete {
            let args: Vec<FormulaValue> = params
                .iter()
                .map(|name| FormulaValue::Scalar(scalars[name.as_str()]))
                .collect();
            match library.eval(node_id, &args) {
                Some(Ok(FormulaValue::Scalar(value))) => state.value = Some(value),
                Some(Ok(other)) => {
                    issues.push(BudgetIssue::new(
                        "node_value_not_scalar",
                        format!("derivation[{node_id}]"),
                        format!("节点输出不是标量（{other:?}）；一阶传播按标量口径，不自行归约"),
                        "把该节点拆成标量输出，或改用区间路径",
                    ));
                }
                Some(Err(error)) => issues.push(BudgetIssue::new(
                    "node_eval_failed",
                    format!("derivation[{node_id}]"),
                    error.to_string(),
                    "修正公式或输入绑定",
                )),
                None => issues.push(BudgetIssue::new(
                    "node_eval_unavailable",
                    format!("derivation[{node_id}]"),
                    "求值器没有该公式".to_string(),
                    "检查公式源",
                )),
            }
        } else {
            let absent: Vec<String> = params
                .iter()
                .filter(|name| states.get(*name).and_then(|entry| entry.value).is_none())
                .cloned()
                .collect();
            issues.push(BudgetIssue::new(
                "missing_value",
                format!("derivation[{node_id}].params"),
                format!("节点 `{node_id}` 的操作数 {absent:?} 没有值；不补 0，因此没有点值与敏感度"),
                format!("给 {absent:?} 绑定值"),
            ));
        }

        // 区间路径：AST 逐节点。
        let interval_env_complete = params.iter().all(|name| {
            states
                .get(name)
                .and_then(|entry| entry.interval)
                .is_some()
        });
        if interval_env_complete {
            let owned: Vec<(&str, Bound)> = params
                .iter()
                .map(|name| (name.as_str(), states[name].interval.unwrap()))
                .collect();
            let env: BTreeMap<&str, Bound> = owned.iter().map(|(key, value)| (*key, *value)).collect();
            match interval_eval(&formula.body, &env, &library) {
                Ok(bound) => {
                    state.interval = Some(bound);
                    // 方法串带上操作数的来源，读者能看到界是怎么一路来的。
                    let origins: Vec<String> = params
                        .iter()
                        .map(|name| {
                            let method = &states[name].interval_method;
                            if method.is_empty() {
                                "undeclared".to_string()
                            } else {
                                method.clone()
                            }
                        })
                        .collect();
                    state.interval_method =
                        format!("ast_interval[{node_id}] ← [{}]", origins.join(", "));
                }
                Err(reason) => {
                    let detail = match &reason {
                        NotAnalyzable::Kernel(name) => format!("原语 `{name}` 没有可靠区间规则"),
                        NotAnalyzable::Rank(name) => format!("`{name}` 作用于数组载荷，秩标量区间不适用"),
                        NotAnalyzable::Unsupported(text) => text.clone(),
                    };
                    issues.push(BudgetIssue::new(
                        "not_analyzable",
                        format!("derivation[{node_id}].body"),
                        format!("区间不可组合：{detail}"),
                        "改用有区间规则的表达，或把该项列入未计入项并保持 undetermined",
                    ));
                }
            }
        } else {
            let absent: Vec<String> = params
                .iter()
                .filter(|name| states.get(*name).and_then(|entry| entry.interval).is_none())
                .cloned()
                .collect();
            issues.push(BudgetIssue::new(
                "interval_inputs_missing",
                format!("derivation[{node_id}].params"),
                format!("节点 `{node_id}` 的操作数 {absent:?} 没有区间声明；区间路径不下结论"),
                format!("为 {absent:?} 声明区间或有分布的标准差"),
            ));
        }

        // 链式一阶导数：∂(本节点)/∂(每个叶子)。
        if values_complete {
            let dual_env_owned: Vec<(&str, Dual)> = params
                .iter()
                .map(|name| (name.as_str(), Dual::constant(scalars[name.as_str()])))
                .collect();
            let dual_env: BTreeMap<&str, Dual> =
                dual_env_owned.iter().map(|(key, value)| (*key, *value)).collect();
            let mut gradient: BTreeMap<String, f64> = BTreeMap::new();
            let mut blocked = false;
            for name in &params {
                match partial(
                    &formula.body,
                    name,
                    scalars[name.as_str()],
                    &dual_env,
                    &library,
                ) {
                    Ok(coefficient) => {
                        let upstream = states[name].gradient.clone();
                        for (leaf, value) in upstream {
                            *gradient.entry(leaf).or_insert(0.0) += coefficient * value;
                        }
                    }
                    Err(reason) => {
                        blocked = true;
                        issues.push(BudgetIssue::new(
                            "sensitivity_unavailable",
                            format!("derivation[{node_id}].{name}"),
                            format!("敏感度推不出来：{}", reason.reason()),
                            "换成可微的表达，或该项保持不计入标准差组合",
                        ));
                    }
                }
            }
            if !blocked {
                state.gradient = gradient;
            }
        }

        // 标准差：对叶子的一阶总导数 + 声明的相关性。
        let leaves: Vec<&String> = state.gradient.keys().collect();
        let mut sigmas: Vec<(&String, f64)> = Vec::new();
        let mut sigma_absent: Vec<String> = Vec::new();
        for leaf in &leaves {
            match states.get(*leaf).and_then(|entry| entry.sd) {
                Some(sigma) => sigmas.push((*leaf, sigma)),
                None => sigma_absent.push((*leaf).clone()),
            }
        }
        let gradient_nonzero = state.gradient.values().any(|value| *value != 0.0);
        if gradient_nonzero && !sigma_absent.is_empty() {
            issues.push(BudgetIssue::new(
                "no_sd_declared",
                format!("derivation[{node_id}]"),
                format!("叶子 {sigma_absent:?} 没有可组合的标准差；不给伪值"),
                format!("为 {sigma_absent:?} 声明 Sd 分量"),
            ));
        }
        if !leaves.is_empty() && sigma_absent.is_empty() && sigmas.len() == leaves.len() {
            let mut variance = 0.0;
            let mut complete = true;
            for (index, (left, sigma_left)) in sigmas.iter().enumerate() {
                let g_left = state.gradient[*left];
                variance += g_left * g_left * sigma_left * sigma_left;
                for (right, sigma_right) in sigmas.iter().skip(index + 1) {
                    let rho = if left == right {
                        1.0
                    } else {
                        match correlation_of(&request.correlations, left, right) {
                            Some(value) => value,
                            None => {
                                undeclared_pairs.insert(format!("{left}~{right}"));
                                issues.push(BudgetIssue::new(
                                    "independence_not_declared",
                                    format!("correlations[{left}~{right}]"),
                                    format!(
                                        "节点 `{node_id}` 的方差需要叶子 `{left}` 与 `{right}` 的相关性；没有声明就不假设独立"
                                    ),
                                    "声明这对相关性，或只采用区间/Minkowski 上界",
                                ));
                                complete = false;
                                0.0
                            }
                        }
                    };
                    variance +=
                        2.0 * rho * g_left * state.gradient[*right] * sigma_left * sigma_right;
                }
            }
            if complete {
                if variance < 0.0 {
                    issues.push(BudgetIssue::new(
                        "negative_variance",
                        format!("derivation[{node_id}]"),
                        format!("声明的相关结构给出负方差 {variance}；不开根"),
                        "检查相关系数自洽性",
                    ));
                } else {
                    state.sd = Some(variance.sqrt());
                }
            }
            // 无论相关性是否齐全，Σ|∂f/∂xᵢ|σᵢ 对任意相关结构都是上界（Minkowski）。
            let bound = sigmas
                .iter()
                .map(|(leaf, sigma)| state.gradient[*leaf].abs() * sigma)
                .fold(0.0_f64, |acc, value| acc + value);
            state.sd_bound = Some(bound.max(0.0));
        }

        // 该节点上另声明的分量并入。
        let (extra_interval, extra_sd_names, _extra_declared, extra_methods) = summarize_name(
            request,
            node_id,
            state.value,
            &mut issues,
            &mut excluded,
            &mut unidentifiable,
        );
        if let (Some(existing), Some(extra)) = (state.interval, extra_interval) {
            // 节点自身声明的区间与传播区间取并（保守）。
            state.interval = Some(Bound {
                low: existing.low.min(extra.low),
                high: existing.high.max(extra.high),
                empty: existing.empty || extra.empty,
            });
            if !extra_methods.is_empty() {
                state.interval_method = format!("{};{}", state.interval_method, extra_methods.join(";"));
            }
        } else if extra_interval.is_some() {
            state.interval = extra_interval;
            if !state.interval_method.is_empty() {
                state.interval_method = format!("{};ast_interval[{node_id}]", extra_methods.join(";"));
            } else {
                state.interval_method = extra_methods.join(";");
            }
        }
        if !extra_sd_names.is_empty() {
            let extra_sd = name_sd(
                request,
                node_id,
                &extra_sd_names,
                &mut issues,
                &mut undeclared_pairs,
            );
            match (state.sd, extra_sd) {
                (Some(existing), Some(extra)) => {
                    // 节点自身残差与传播误差的相关性必须声明才允许合并。
                    match correlation_of(&request.correlations, &format!("{node_id}#propagated"), node_id) {
                        Some(rho) => {
                            state.sd = Some(
                                (existing * existing + extra * extra + 2.0 * rho * existing * extra)
                                    .max(0.0)
                                    .sqrt(),
                            );
                        }
                        None => {
                            undeclared_pairs.insert(format!("{node_id}#propagated~{node_id}"));
                            issues.push(BudgetIssue::new(
                                "independence_not_declared",
                                format!("derivation[{node_id}]"),
                                "节点既有传播误差又有自身声明的分量；两者相关性未声明 ⇒ 不合并、也不假设独立".to_string(),
                                format!("声明 {node_id}#propagated 与 {node_id} 的相关性"),
                            ));
                        }
                    }
                }
                (None, Some(extra)) => state.sd = Some(extra),
                (existing, None) => state.sd = existing,
            }
        }
        state.declared = !components_for(request, node_id).is_empty() || !state.gradient.is_empty();
        states.insert(node_id.clone(), state);
    }

    let target_state = states.get(&request.target).cloned();
    let Some(target_state) = target_state else {
        issues.push(BudgetIssue::new(
            "unknown_target",
            format!("target={}", request.target),
            format!("目标 `{}` 没有可组合的状态", request.target),
            "把 target 指向输入或节点",
        ));
        return undetermined(request, issues, excluded, unidentifiable, undeclared_pairs, missing_components);
    };

    // 贡献与主导来源：对叶子的一阶量级。
    let mut contributions: Vec<Contribution> = Vec::new();
    let mut magnitudes: BTreeMap<String, f64> = BTreeMap::new();
    let index = component_index(&request.components);
    for (leaf, coefficient) in &target_state.gradient {
        let sigma = states.get(leaf).and_then(|entry| entry.sd);
        let kinds: Vec<String> = index
            .get(leaf)
            .into_iter()
            .flatten()
            .map(|component| component.kind.clone())
            .collect::<BTreeSet<String>>()
            .into_iter()
            .collect();
        let magnitude = sigma.map(|value| coefficient.abs() * value);
        if let Some(value) = magnitude {
            magnitudes.insert(leaf.clone(), value);
        }
        contributions.push(Contribution {
            name: leaf.clone(),
            kind: if kinds.is_empty() {
                "undeclared".into()
            } else {
                kinds.join(",")
            },
            share: None,
            basis: if sigma.is_some() {
                format!("|∂target/∂{leaf}| = {coefficient}，σ 已声明")
            } else {
                format!("|∂target/∂{leaf}| = {coefficient}，但该叶子没有可组合的 σ")
            },
            magnitude,
        });
    }
    contributions.sort_by(|a, b| a.name.cmp(&b.name));
    let total: f64 = magnitudes.values().copied().fold(0.0, |acc, value| acc + value);
    if total > 0.0 {
        for contribution in &mut contributions {
            if let Some(value) = contribution.magnitude {
                contribution.share = Some(value / total);
            }
        }
    }
    let dominant: Vec<String> = if magnitudes.is_empty() {
        Vec::new()
    } else {
        let peak = magnitudes
            .values()
            .fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
        let mut names: Vec<String> = magnitudes
            .iter()
            .filter(|(_, value)| **value >= peak)
            .map(|(name, _)| name.clone())
            .collect();
        names.sort();
        names
    };
    let dominant_unknown: Vec<String> = if dominant.is_empty() {
        vec![format!(
            "主导来源不可判定：叶子 {:?} 没有可组合的 σ（不假设独立、不编造标准差）",
            target_state.gradient.keys().collect::<Vec<_>>()
        )]
    } else {
        Vec::new()
    };

    // 定性等级：只在调用方给了有序刻度时才组合，且不引入未声明的偏序。
    let qualitative = combine_qualitative(request, &mut issues);

    let has_interval = target_state.interval.is_some();
    let has_sd = target_state.sd.is_some();
    let has_bound = target_state.sd_bound.is_some();
    let clean = missing_components.is_empty()
        && excluded.is_empty()
        && unidentifiable.is_empty()
        && undeclared_pairs.is_empty();
    let status = if !has_interval && !has_sd && !has_bound {
        "undetermined"
    } else if clean && !declaration_blocking && (has_interval || has_sd) {
        "combined"
    } else {
        "partial"
    };
    let precision_claim = if !clean || declaration_blocking || (!has_interval && !has_sd && !has_bound) {
        // 缺分量、有未计入项、声明层有 blocking 缺陷，或根本没有可核对的数值边界
        // ⇒ 不许说自己是 bounded/exact。
        "not_exact"
    } else if has_sd && target_state.sd.map(|value| value == 0.0).unwrap_or(false)
        && target_state.interval.map(|bound| bound.is_point()).unwrap_or(false)
    {
        "exact_within_declared_inputs"
    } else {
        "bounded"
    }
    .to_string();

    let unit = request
        .derivation
        .iter()
        .find(|node| node.id == request.target)
        .and_then(|node| node.unit.clone())
        .or_else(|| {
            request
                .inputs
                .iter()
                .find(|input| input.name == request.target)
                .and_then(|input| input.unit.clone())
        });

    ErrorBudget {
        schema: SCHEMA_ERROR_BUDGET.into(),
        id: request.id.clone(),
        target: request.target.clone(),
        status: status.to_string(),
        value: target_state.value,
        interval: target_state.interval.map(|bound| IntervalRecord {
            low: bound.low,
            high: bound.high,
            unit: unit.clone(),
            method: if target_state.interval_method.is_empty() {
                "ast_interval".into()
            } else {
                target_state.interval_method.clone()
            },
            assumptions: request
                .components
                .iter()
                .flat_map(|component| component.assumptions.clone())
                .collect::<BTreeSet<String>>()
                .into_iter()
                .collect(),
        }),
        distribution: target_state.sd.map(|sigma| DistributionRecord {
            family: "first_order_linear".into(),
            sd: Some(sigma),
            sd_upper_bound: target_state.sd_bound,
            level: None,
            method: "ast_partial_chain_rule".into(),
        })
        .or_else(|| target_state.sd_bound.map(|bound| DistributionRecord {
            family: "unspecified".into(),
            sd: None,
            sd_upper_bound: Some(bound),
            level: None,
            method: "minkowski_upper_bound_no_independence_assumed".into(),
        })),
        qualitative,
        dominant,
        dominant_unknown,
        contributions,
        excluded,
        missing_components,
        unidentifiable: unidentifiable.into_iter().collect(),
        precision_claim,
        independence: if undeclared_pairs.is_empty() {
            "declared".into()
        } else {
            "not_assumed".into()
        },
        undeclared_pairs: undeclared_pairs.into_iter().collect(),
        applicability: request.applicability.clone(),
        issues,
        claim_boundary: "组合结果只在声明的分量、相关性、适用域内成立；未声明的相关性不假设为零，\
                         未声明的分布不编造标准差，不可组合项留在 excluded 而不是折进区间"
            .into(),
        meta: request.meta.clone(),
    }
}

