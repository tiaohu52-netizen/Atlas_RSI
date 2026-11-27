//! 轮次核：状态 → 具名缺口 → 下一轮动作 → 不动点。
//!
//! 核是**纯函数**：同一份请求永远给出同一份报告（含三个摘要）。规则
//! `recursion.round_sound` 靠这一点复算整份报告。
//!
//! 动作优先级（预算不足时先保谁）：
//! 1. `restore_target`：已有目标证据退化，先修事实；
//! 2. `extend_producer`：声明轴取值没有候选，先解阻塞；
//! 3. `measure_spec`：已铸造未测量，最便宜的增量证据；
//! 4. `cast_spec`：按覆盖增益贪心选新规格；
//! 5. `extend_capability` / `refresh_closure`：补组件与协作边。
//!
//! 预算截断不隐藏：被截掉多少条会写成 `action_budget` 缺口，收敛因此保持为假。

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Map;

use crate::contract::{
    canonical, sha256_text, AxisState, BudgetUsed, Convergence, RecursionAction, RecursionGap,
    RecursionReport, RecursionRequest, SpecState, SCHEMA_RECURSION_REPORT, SCOPE_EXHAUSTIVE,
};

/// 计算下一轮报告。
pub fn next_round(request: &RecursionRequest) -> RecursionReport {
    let request = normalize(request);
    let weights: BTreeMap<String, f64> = request
        .axes
        .iter()
        .map(|axis| (axis.name.clone(), axis.weight))
        .collect();

    // —— 1. 轴覆盖与不可铸造取值 ——
    let uncovered = uncovered_values(&request.axes);
    let mut gaps: Vec<RecursionGap> = Vec::new();
    let mut restore_actions: Vec<RecursionAction> = Vec::new();
    let mut producer_actions: Vec<RecursionAction> = Vec::new();

    for axis in &request.axes {
        let Some(missing) = uncovered.get(&axis.name) else {
            continue;
        };
        let missing_ordered: Vec<&String> = axis
            .declared
            .iter()
            .filter(|value| missing.contains(*value))
            .collect();
        gaps.push(RecursionGap {
            kind: "axis_coverage".into(),
            subject: format!("axis:{}", axis.name),
            detail: format!(
                "已观测 {}/{} 个声明取值；未覆盖：{}",
                axis.declared.len() - missing_ordered.len(),
                axis.declared.len(),
                missing_ordered
                    .iter()
                    .map(|value| value.as_str())
                    .collect::<Vec<_>>()
                    .join("、")
            ),
            remedy: format!(
                "铸造并验证覆盖轴 `{}` 未观测取值的规格（轴权重 {}）",
                axis.name, axis.weight
            ),
        });
    }

    // 候选对未观测取值的覆盖能力；没有候选的取值升级为生产者缺口。
    let mut coverable: BTreeSet<(String, String)> = BTreeSet::new();
    for candidate in &request.candidates {
        for (name, value) in &candidate.axes {
            if uncovered
                .get(name)
                .map(|missing| missing.contains(value))
                .unwrap_or(false)
            {
                coverable.insert((name.clone(), value.clone()));
            }
        }
    }
    for axis in &request.axes {
        let Some(missing) = uncovered.get(&axis.name) else {
            continue;
        };
        for value in axis
            .declared
            .iter()
            .filter(|value| missing.contains(*value))
        {
            if coverable.contains(&(axis.name.clone(), value.clone())) {
                continue;
            }
            gaps.push(RecursionGap {
                kind: "axis_unreachable".into(),
                subject: format!("axis:{}={}", axis.name, value),
                detail: format!(
                    "声明轴 `{}` 的取值 `{value}` 没有可铸造候选（生成器拒绝或候选缺失）",
                    axis.name
                ),
                remedy: format!(
                    "在生产者里实现轴 `{}` 的取值 `{value}`（扩展生成器），或从声明里删掉它——声明了就不能静默空着",
                    axis.name
                ),
            });
            producer_actions.push(RecursionAction {
                kind: "extend_producer".into(),
                subject: format!("axis:{}={}", axis.name, value),
                reason: format!("声明取值 `{value}` 当前没有可铸造候选"),
                remedy: format!(
                    "扩展生产者对轴 `{}` 取值 `{value}` 的铸造支持；实现后用同一轮核重新计算覆盖",
                    axis.name
                ),
                expected_gain: axis.weight,
            });
        }
    }

    // —— 2. 目标证据 ——
    let mut unmet = 0usize;
    for target in &request.targets {
        let met = target.observed_status == target.required_status && target.models > 0;
        if met {
            continue;
        }
        unmet += 1;
        let detail = if target.observed_status == target.required_status {
            format!(
                "状态 `{}` 达到要求，但支撑模型数为 0（无证据不等于已恢复）",
                target.observed_status
            )
        } else {
            format!(
                "当前状态 `{}`，要求 `{}`，支撑模型 {} 个",
                target.observed_status, target.required_status, target.models
            )
        };
        gaps.push(RecursionGap {
            kind: "evidence_gap".into(),
            subject: format!("target:{}", target.quantity),
            detail,
            remedy: format!(
                "重跑目标量 `{}` 的对账链，直到状态达到 `{}` 且至少 1 个模型支撑",
                target.quantity, target.required_status
            ),
        });
        restore_actions.push(RecursionAction {
            kind: "restore_target".into(),
            subject: format!("target:{}", target.quantity),
            reason: format!("目标量 `{}` 的证据未达要求", target.quantity),
            remedy: "运行该目标量的测量与对账（不手工改状态）；当前观测来自生产者报告".into(),
            expected_gain: 0.0,
        });
    }

    // —— 3. 已铸造未测量 ——
    let unmeasured: Vec<&SpecState> = request
        .population
        .iter()
        .filter(|spec| spec.status == "cast")
        .collect();
    if !unmeasured.is_empty() {
        gaps.push(RecursionGap {
            kind: "measurement_gap".into(),
            subject: "population:unmeasured".into(),
            detail: format!(
                "{} 个规格已铸造但未测量：{}",
                unmeasured.len(),
                unmeasured
                    .iter()
                    .map(|spec| spec.spec_id.as_str())
                    .collect::<Vec<_>>()
                    .join("、")
            ),
            remedy: "对这些规格跑测量 / 对账链；测量是覆盖之外的第二种证据".into(),
        });
    }
    let measure_actions: Vec<RecursionAction> = unmeasured
        .iter()
        .take(request.budget.max_measurements)
        .map(|spec| RecursionAction {
            kind: "measure_spec".into(),
            subject: format!("spec:{}", spec.spec_id),
            reason: "已铸造但未测量（status=cast）".into(),
            remedy: "对该规格跑 measurement capture 与对账，把状态推进到 measured/validated".into(),
            expected_gain: 0.0,
        })
        .collect();

    // —— 4. 穷举范围：候选必须铸完 ——
    let exhaustive = request.scope.kind == SCOPE_EXHAUSTIVE;
    if exhaustive && !request.candidates.is_empty() {
        gaps.push(RecursionGap {
            kind: "spec_coverage".into(),
            subject: "population:coverage".into(),
            detail: format!(
                "已铸造 {} 个规格；声明候选还剩 {} 个未铸造（scope=exhaustive）",
                request.population.len(),
                request.candidates.len()
            ),
            remedy: format!(
                "按每轮 budget.max_new_specs 继续铸造，直到候选为空；种子与组合多样性同样是证据（剩余 {} 个）",
                request.candidates.len()
            ),
        });
    }

    // —— 5. 贪心选择新规格（按覆盖增益；穷举范围内再按 id 补齐） ——
    let selected = select_casts(
        &request.candidates,
        &uncovered,
        &weights,
        request.budget.max_new_specs,
        exhaustive,
    );
    let cast_actions: Vec<RecursionAction> = selected
        .into_iter()
        .map(|(spec_id, covered, gain)| RecursionAction {
            kind: "cast_spec".into(),
            subject: format!("spec:{spec_id}"),
            reason: if covered.is_empty() {
                "穷举范围内继续铸造（无新增轴覆盖，候选需清零）".into()
            } else {
                format!("覆盖未观测轴值：{}", covered.join("、"))
            },
            remedy: format!("按规格 `{spec_id}` 铸造工件并纳入下一轮种群"),
            expected_gain: gain,
        })
        .collect();

    // —— 6. 组装动作，按优先级分层并受全局预算约束 ——
    let mut actions: Vec<RecursionAction> = Vec::new();
    actions.extend(restore_actions);
    actions.extend(producer_actions);
    actions.extend(measure_actions);
    actions.extend(cast_actions);
    if let Some(closure) = &request.closure {
        append_closure_work(closure, &mut gaps, &mut actions);
    }
    if actions.len() > request.budget.max_actions {
        let dropped = actions.len() - request.budget.max_actions;
        actions.truncate(request.budget.max_actions);
        gaps.push(RecursionGap {
            kind: "action_budget".into(),
            subject: "budget:max_actions".into(),
            detail: format!(
                "本轮共排出 {} 条动作，预算只允许 {} 条，{} 条留待下一轮",
                actions.len() + dropped,
                request.budget.max_actions,
                dropped
            ),
            remedy: "提高 budget.max_actions，或让下一轮重新计算（核不记忆已排动作）".into(),
        });
    }

    let uncovered_axis_values: usize = uncovered.values().map(BTreeSet::len).sum();
    let open_gaps = gaps.len();
    let converged = open_gaps == 0;
    // 见证文案必须由状态派生：不能在任何 scope 下都写「候选为空」，也不能在没提供
    // 闭包时声称「能力闭包无前沿」。
    let candidates_clause = if request.candidates.is_empty() {
        "候选已清零".to_string()
    } else if request.scope.kind == SCOPE_EXHAUSTIVE {
        format!(
            "候选还有 {} 个未铸造（exhaustive 要求清零）",
            request.candidates.len()
        )
    } else {
        format!(
            "候选仍有 {} 个（scope={} 不要求清零）",
            request.candidates.len(),
            request.scope.kind
        )
    };
    let closure_clause = match &request.closure {
        None => "未提供能力闭包（不参与本轮不动点）".to_string(),
        Some(closure) if closure.frontier.is_empty() => {
            format!("能力闭包无前沿（evaluations={}）", closure.evaluations)
        }
        Some(closure) => format!(
            "能力闭包前沿 {} 条（预算截断 {} 条、缺生产者边 {} 条）",
            closure.frontier.len(),
            closure.budget_truncated.len(),
            closure.missing_producer.len()
        ),
    };
    let witness = if converged {
        format!(
            "不动点（scope={}）：{} 个轴值全部观测、{} 个目标量全部达到要求、{closure_clause}、{candidates_clause}",
            request.scope.kind,
            uncovered_axis_values + observed_values(&request.axes),
            request.targets.len()
        )
    } else {
        format!(
            "未收敛（scope={}）：{uncovered_axis_values} 个轴值未观测、{unmet} 个目标量未达标、{candidates_clause}、{closure_clause}、{open_gaps} 条缺口、{} 条动作",
            request.scope.kind,
            actions.len()
        )
    };

    let new_specs = actions.iter().filter(|a| a.kind == "cast_spec").count();
    let measurements = actions.iter().filter(|a| a.kind == "measure_spec").count();

    let request_digest = sha256_text(&canonical(&request));
    let next_state_digest = sha256_text(&format!("{request_digest}|{}", canonical(&actions)));
    let mut report = RecursionReport {
        schema: SCHEMA_RECURSION_REPORT.into(),
        id: request.id.clone(),
        round: request.round,
        request,
        request_digest,
        report_digest: String::new(),
        next_state_digest,
        gaps,
        actions,
        convergence: Convergence {
            converged,
            open_gaps,
            uncovered_axis_values,
            unmet_targets: unmet,
            witness,
        },
        budget_used: BudgetUsed {
            actions: 0,
            new_specs,
            measurements,
        },
        meta: Map::new(),
    };
    report.budget_used.actions = report.actions.len();
    report.report_digest = sha256_text(&canonical(&report));
    report
}

pub(crate) fn append_closure_work(
    closure: &atlas_capability::CapabilityClosure,
    gaps: &mut Vec<RecursionGap>,
    actions: &mut Vec<RecursionAction>,
) {
    for schema in &closure.missing_producer {
        gaps.push(RecursionGap {
            kind: "capability_frontier".into(),
            subject: format!("schema:{schema}"),
            detail: format!(
                "能力闭包在此未展开：`{schema}` 可达但缺生产者边（见证计划无法从请求输入完成，evaluations={}）",
                closure.evaluations
            ),
            remedy: format!(
                "声明一个只读且确定性的操作产出 `{schema}`，其必需输入端全部已可用；或补出缺失的输入 schema"
            ),
        });
        actions.push(RecursionAction {
            kind: "extend_capability".into(),
            subject: format!("schema:{schema}"),
            reason: "能力闭包前沿未展开：缺生产者边".into(),
            remedy: format!(
                "为 `{schema}` 补一条 read_only+deterministic 的操作声明（组件协作边）"
            ),
            expected_gain: 0.0,
        });
    }
    // 未被归因为缺生产者边的前沿一律按预算截断处理（旧工件没有分列字段时
    // 也走这里）：只排 refresh_closure，不排 extend_capability。
    let budget_frontier: Vec<&String> = closure
        .frontier
        .iter()
        .filter(|schema| !closure.missing_producer.contains(schema))
        .collect();
    if !budget_frontier.is_empty() {
        let subject = "closure:budget";
        gaps.push(RecursionGap {
            kind: "closure_truncated".into(),
            subject: subject.into(),
            detail: format!(
                "能力闭包被预算截断：{} 条前沿未展开（max_depth={}，max_nodes={}，evaluations={}）：{}",
                budget_frontier.len(),
                closure.request.max_depth,
                closure.request.max_nodes,
                closure.evaluations,
                budget_frontier
                    .iter()
                    .map(|schema| schema.as_str())
                    .collect::<Vec<_>>()
                    .join("、")
            ),
            remedy:
                "提高闭包深度/节点预算后重算；截断的闭包不能当作「组合空间已穷尽」"
                    .into(),
        });
        actions.push(RecursionAction {
            kind: "refresh_closure".into(),
            subject: subject.into(),
            reason: "能力闭包被预算截断".into(),
            remedy: "用更大的 max_depth / max_nodes 重跑 atlas capability closure".into(),
            expected_gain: 0.0,
        });
    }
}

/// 规范化：轴 / 目标 / 种群 / 候选按稳定键排序，取值去重但保留声明顺序。
pub fn normalize(request: &RecursionRequest) -> RecursionRequest {
    let mut out = request.clone();
    out.axes.sort_by(|left, right| left.name.cmp(&right.name));
    for axis in &mut out.axes {
        dedupe_preserving(&mut axis.declared);
        dedupe_preserving(&mut axis.observed);
    }
    out.targets
        .sort_by(|left, right| left.quantity.cmp(&right.quantity));
    out.population
        .sort_by(|left, right| left.spec_id.cmp(&right.spec_id));
    out.candidates
        .sort_by(|left, right| left.spec_id.cmp(&right.spec_id));
    out
}

fn dedupe_preserving(values: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    values.retain(|value| seen.insert(value.clone()));
}

fn observed_values(axes: &[AxisState]) -> usize {
    axes.iter()
        .map(|axis| axis.observed.iter().collect::<BTreeSet<_>>().len())
        .sum()
}

/// 每个轴：未观测的声明取值。
fn uncovered_values(axes: &[AxisState]) -> BTreeMap<String, BTreeSet<String>> {
    let mut out = BTreeMap::new();
    for axis in axes {
        let observed: BTreeSet<&str> = axis.observed.iter().map(String::as_str).collect();
        let missing: BTreeSet<String> = axis
            .declared
            .iter()
            .filter(|value| !observed.contains(value.as_str()))
            .cloned()
            .collect();
        if !missing.is_empty() {
            out.insert(axis.name.clone(), missing);
        }
    }
    out
}

/// 贪心集合覆盖：每步选覆盖增益最大的候选；增益相同按 spec_id 升序。
///
/// 返回值保留选择顺序（这就是动作顺序），因此报告可复算。
fn select_casts(
    candidates: &[SpecState],
    uncovered: &BTreeMap<String, BTreeSet<String>>,
    weights: &BTreeMap<String, f64>,
    limit: usize,
    fill: bool,
) -> Vec<(String, Vec<String>, f64)> {
    let mut left: BTreeMap<String, BTreeSet<String>> = uncovered.clone();
    let mut remaining: Vec<&SpecState> = candidates.iter().collect();
    let mut chosen = Vec::new();
    while chosen.len() < limit {
        let mut best: Option<(usize, f64, Vec<String>)> = None;
        for (index, candidate) in remaining.iter().enumerate() {
            let mut covered = Vec::new();
            let mut gain = 0.0f64;
            for (name, value) in &candidate.axes {
                if left
                    .get(name)
                    .map(|missing| missing.contains(value))
                    .unwrap_or(false)
                {
                    covered.push(format!("{name}={value}"));
                    gain += weights.get(name).copied().unwrap_or(1.0);
                }
            }
            if covered.is_empty() {
                continue;
            }
            covered.sort();
            let better = match &best {
                None => true,
                Some((best_index, best_gain, _)) => {
                    gain > *best_gain
                        || (gain == *best_gain
                            && candidate.spec_id < remaining[*best_index].spec_id)
                }
            };
            if better {
                best = Some((index, gain, covered));
            }
        }
        let Some((index, gain, covered)) = best else {
            break;
        };
        let candidate = remaining.remove(index);
        for item in &covered {
            if let Some((name, value)) = item.split_once('=') {
                if let Some(missing) = left.get_mut(name) {
                    missing.remove(value);
                }
            }
        }
        chosen.push((candidate.spec_id.clone(), covered, gain));
    }
    // 穷举范围：覆盖增益用尽后仍按 id 升序补齐，直到预算允许的规格数。
    if fill {
        for candidate in remaining {
            if chosen.len() >= limit {
                break;
            }
            chosen.push((candidate.spec_id.clone(), Vec::new(), 0.0));
        }
    }
    chosen
}
