//! 有限域求解：把部分绑定的查询变成逐输出解集。
//!
//! 求解是 Rust 内建的，不调用外部执行器：
//! 1. 每个 input 有绑定模式 bound / domain / free；
//! 2. 对 domain 候选做行主序笛卡尔积，超出 `max_assignments` 确定性截断；
//! 3. 每个赋值 clone 计算包、写入候选后调用 [`evaluate_with_values`]；
//! 4. 用 target 过滤赋值，再逐输出汇总 point / set / region / empty / unknown；
//! 5. 逐绑定报告 remaining 与 identified。
//!
//! free 输入不参与枚举：它保留声明值作为「代表赋值」，但依赖它的输出一律
//! 记为 region，不冒充 point / set。
//!
//! 连续未知（`interval` 绑定，或落在内联数值上的 `free`）不走枚举，
//! 交给 [`invert`] 做双向区间收缩；两种方式不混用，`Query::violations`
//! 已拒绝同一查询里同时出现 `domain` 与 `interval`。

use std::collections::{BTreeMap, BTreeSet};
use std::time::Instant;

use atlas_backend::BackendStatus;
use atlas_core::Unit;
use serde_json::{Map, Value};

use crate::contract::{Computation, ComputationInput, OutputResult};
use crate::evaluate::evaluate_with_values;
use crate::query::{
    BindingCandidate, BindingState, Identifiability, Query, QueryBinding, QueryOutput,
    QueryProvenance, QueryResult, QueryStatus, QueryTarget, SolutionKind,
};

mod interval;
mod invert;

/// 一个 input 的绑定模式。
#[derive(Debug, Clone, Copy)]
enum Mode {
    Bound,
    Domain(usize),
    Free,
}

/// 求解一次查询。
///
/// 返回 `Err` 只表示查询自身不合格（含 `violations` 非空、预算为 0、
/// domain 候选为空导致总赋值数为 0）；执行层面的缺失 / 失败写进结果。
pub fn solve(query: &Query) -> Result<QueryResult, String> {
    let violations = query.violations();
    if !violations.is_empty() {
        return Err(format!("查询不合格，拒绝求解：{}", violations.join("；")));
    }
    if query.limits.max_assignments < 1 {
        return Err("limits.max_assignments 必须 ≥ 1".to_string());
    }
    if let Some(result) = try_linear_formula_inverse(query)? {
        return Ok(result);
    }
    if uses_continuous_solver(query) {
        return invert::solve(query);
    }
    solve_finite(query)
}

/// A single formula node with one free scalar input and one `eq` target can be
/// inverted analytically when the formula body is affine in that input. The
/// candidate is verified by the normal finite solver (same target checks and
/// result construction); non-affine or multi-node computations return `None`
/// and fall through to the existing solvers.
fn try_linear_formula_inverse(query: &Query) -> Result<Option<QueryResult>, String> {
    if query.targets.len() != 1 || query.bindings.len() != 1 {
        return Ok(None);
    }
    let target = &query.targets[0];
    if target.op != "eq" {
        return Ok(None);
    }
    let Some(target_value) = target.value else {
        return Ok(None);
    };
    if query.computation.nodes.len() != 1 || query.computation.outputs.len() != 1 {
        return Ok(None);
    }
    let node = &query.computation.nodes[0];
    let Some(name) = node.op.strip_prefix("atlas.") else {
        return Ok(None);
    };
    let library = query.computation.formula_library()?;
    let Some(compiled) = library.get(name) else {
        return Ok(None);
    };
    let QueryBinding::Free { input: free_input } = &query.bindings[0] else {
        return Ok(None);
    };
    let Some(free) = query
        .computation
        .inputs
        .iter()
        .find(|input| input.id == *free_input)
    else {
        return Ok(None);
    };
    let inputs: BTreeMap<&str, &ComputationInput> = query
        .computation
        .inputs
        .iter()
        .map(|input| (input.id.as_str(), input))
        .collect();
    let mut env = BTreeMap::new();
    let mut target_var = None;
    for (index, param) in compiled.formula.params.iter().enumerate() {
        let arg = node
            .args
            .iter()
            .find(|arg| arg.port == param.name)
            .or_else(|| node.args.get(index));
        let Some(arg) = arg else {
            return Ok(None);
        };
        let Some(input_id) = arg.input.as_deref() else {
            return Ok(None);
        };
        let Some(input) = inputs.get(input_id) else {
            return Ok(None);
        };
        if input_id == free_input.as_str() {
            if target_var.is_some() {
                return Ok(None);
            }
            target_var = Some(param.name.clone());
        } else {
            let Some(value) = input.value.as_ref().and_then(Value::as_f64) else {
                return Ok(None);
            };
            env.insert(param.name.clone(), value);
        }
    }
    let Some(target_var) = target_var else {
        return Ok(None);
    };
    let Some(candidate) =
        atlas_formula::solve::solve_linear(compiled, &target_var, &env, &library, target_value)
    else {
        return Ok(None);
    };
    let Some(number) = serde_json::Number::from_f64(candidate) else {
        return Ok(None);
    };
    let mut relaxed = query.clone();
    relaxed.bindings = vec![QueryBinding::Domain {
        input: free_input.clone(),
        candidates: vec![BindingCandidate {
            uri: None,
            format: None,
            value: Some(Value::Number(number)),
            unit: free.unit.clone(),
            meta: Map::new(),
        }],
    }];
    let mut result = solve_finite(&relaxed)?;
    result
        .provenance
        .meta
        .insert("inverse".into(), Value::from("linear_formula"));
    result
        .provenance
        .meta
        .insert("formula".into(), Value::from(name));
    result
        .meta
        .insert("inverse".into(), Value::from("linear_formula"));
    Ok(Some(result))
}

/// 连续未知是否走区间求解：有 `interval` 绑定，或内联数值上有 `free`。
///
/// 离散 `domain` 与连续反演不能混用（校验层已拒绝 domain + interval）；
/// 若同时存在 domain，保持有限域语义，不假装做过反演。
fn uses_continuous_solver(query: &Query) -> bool {
    if query
        .bindings
        .iter()
        .any(|binding| matches!(binding, QueryBinding::Domain { .. }))
    {
        return false;
    }
    query.bindings.iter().any(|binding| match binding {
        QueryBinding::Interval { .. } => true,
        QueryBinding::Free { input } => query.computation.inputs.iter().any(|item| {
            item.id == *input && item.value.as_ref().map(Value::is_number).unwrap_or(false)
        }),
        QueryBinding::Domain { .. } => false,
    })
}

/// 有限域枚举：原求解器，语义不变。
fn solve_finite(query: &Query) -> Result<QueryResult, String> {
    let started = Instant::now();
    let computation = &query.computation;
    let (modes, domains, domain_inputs) = binding_modes(query);

    for (binding_index, candidates) in domains.iter().enumerate() {
        if candidates.is_empty() {
            return Err(format!(
                "domain 绑定 `{}` 候选为空；总赋值数为 0，无法求解",
                query.bindings[binding_index].input()
            ));
        }
    }

    let free_indices: Vec<usize> = modes
        .iter()
        .enumerate()
        .filter_map(|(index, mode)| matches!(mode, Mode::Free).then_some(index))
        .collect();
    let free_names: Vec<String> = free_indices
        .iter()
        .map(|index| computation.inputs[*index].id.clone())
        .collect();
    let free_ordinals: BTreeMap<&str, usize> = free_indices
        .iter()
        .enumerate()
        .map(|(ordinal, index)| (computation.inputs[*index].id.as_str(), ordinal))
        .collect();
    let output_free = output_free_sets(computation, &free_ordinals);

    let mut total: u64 = 1;
    for candidates in &domains {
        total = total.saturating_mul(candidates.len() as u64);
    }
    if total == 0 {
        return Err("总赋值数为 0；某个 domain 绑定没有候选".to_string());
    }
    let limit = query.limits.max_assignments as u64;
    let truncated = total > limit;

    let mut choices = vec![0usize; domains.len()];
    let mut evaluated: u64 = 0;
    let mut surviving: u64 = 0;
    let mut observations: Vec<Vec<OutputResult>> = Vec::new();
    let mut survivor_choices: Vec<Vec<usize>> = Vec::new();
    let mut miss_reasons: Vec<String> = Vec::new();
    let mut unmeasurable: Vec<(String, Option<BackendStatus>)> = Vec::new();
    let mut evaluation_error = false;

    while evaluated < limit {
        let assigned = apply_assignment(computation, &domains, &domain_inputs, &choices);
        evaluated += 1;
        match evaluate_with_values(&assigned) {
            Ok(evaluation) => match survived(&evaluation.result.outputs, &query.targets) {
                TargetCheck::Satisfied => {
                    surviving += 1;
                    observations.push(evaluation.result.outputs);
                    survivor_choices.push(choices.clone());
                }
                TargetCheck::Mismatch(reason) => miss_reasons.push(reason),
                TargetCheck::Unmeasurable(reason, status) => unmeasurable.push((reason, status)),
            },
            Err(reason) => {
                evaluation_error = true;
                miss_reasons.push(format!("求值失败：{reason}"));
            }
        }
        if !advance(&mut choices, &domains) {
            break;
        }
    }

    let mut outputs = Vec::with_capacity(computation.outputs.len());
    let mut dominant: Vec<Option<BackendStatus>> = Vec::with_capacity(computation.outputs.len());
    for (index, declared) in computation.outputs.iter().enumerate() {
        let all: Vec<&OutputResult> = observations.iter().map(|row| &row[index]).collect();
        let observable: Vec<&OutputResult> = all
            .iter()
            .copied()
            .filter(|item| item.status.is_ok() && item.value.is_some())
            .collect();
        let observed = observable.len();
        let unobserved = surviving as usize - observed;
        let mut row = QueryOutput {
            output: declared.id.clone(),
            // 输出可以省略单位；生效单位来自端口。缺节点/端口的包在契约校验就被拒了。
            unit: computation
                .output_identity(declared)
                .map(|identity| identity.unit)
                .or_else(|| declared.unit.clone())
                .unwrap_or_else(|| Unit::from_name("")),
            kind: SolutionKind::Unknown,
            value: None,
            values: Vec::new(),
            min: None,
            max: None,
            reason: None,
            observed,
            unobserved,
        };
        let mut status = None;

        if surviving == 0 {
            if !unmeasurable.is_empty() {
                let (dom, detail) = dominant_unmeasurable(&unmeasurable);
                status = dom;
                row.kind = SolutionKind::Unknown;
                row.reason = Some(format!("target 无法判定：{detail}"));
            } else if query.targets.is_empty() {
                row.reason = Some("所有赋值均无法完成求值".to_string());
            } else {
                row.kind = SolutionKind::Empty;
                let detail = miss_reasons
                    .first()
                    .cloned()
                    .unwrap_or_else(|| "没有赋值满足 targets".to_string());
                row.reason = Some(format!("没有赋值满足全部 target；首个反例：{detail}"));
            }
        } else if !output_free[index].is_empty() {
            let names: Vec<&str> = output_free[index]
                .iter()
                .filter_map(|ordinal| free_names.get(*ordinal).map(String::as_str))
                .collect();
            row.kind = SolutionKind::Region;
            row.reason = Some(format!(
                "受 free 输入 {} 影响；解是区域，不能压缩成 point 或 set",
                names.join(", ")
            ));
        } else if observed == 0 {
            let (dom, detail) = dominant_failure(&all);
            status = dom.clone();
            row.kind = SolutionKind::Unknown;
            row.reason = Some(match dom {
                Some(dom) => format!("{}：{}", dom.as_str(), detail),
                None => "存活赋值都没有产出可观测值".to_string(),
            });
        } else {
            let mut distinct: Vec<Value> = Vec::new();
            for item in &observable {
                if let Some(value) = &item.value {
                    if !distinct.contains(value) {
                        distinct.push(value.clone());
                    }
                }
            }
            if distinct.len() >= 2 {
                row.kind = SolutionKind::Set;
                if let Some(numbers) = distinct
                    .iter()
                    .map(Value::as_f64)
                    .collect::<Option<Vec<_>>>()
                {
                    let mut min = numbers[0];
                    let mut max = numbers[0];
                    for number in &numbers[1..] {
                        min = min.min(*number);
                        max = max.max(*number);
                    }
                    row.min = Some(min);
                    row.max = Some(max);
                }
                row.values = distinct;
            } else if observed == observations.len() {
                row.kind = SolutionKind::Point;
                row.value = distinct.into_iter().next();
            } else {
                row.kind = SolutionKind::Unknown;
                row.reason = Some(format!(
                    "{observed}/{} 个存活赋值可观测且观测值唯一，其余不可判定；不冒充 point",
                    observations.len()
                ));
            }
        }
        outputs.push(row);
        dominant.push(status);
    }

    let binding_states = binding_states(computation, &modes, &domains, &survivor_choices);
    let free_used = output_free.iter().any(|set| !set.is_empty());
    let identified = binding_states
        .iter()
        .all(|state| state.identified || state.kind == "free")
        && !free_used;
    let identifiability = Identifiability {
        identified,
        bindings: binding_states,
        free_inputs: free_names.clone(),
    };

    let status = derive_status(&outputs, &dominant, evaluation_error, truncated);
    let provenance = QueryProvenance {
        solver: "finite_domain".to_string(),
        assignments_total: total,
        assignments_evaluated: evaluated,
        assignments_surviving: surviving,
        truncated,
        elapsed_ms: Some(started.elapsed().as_millis() as u64),
        free_inputs: free_names,
        meta: Map::new(),
    };
    Ok(QueryResult {
        schema: crate::SCHEMA_QUERY_RESULT.to_string(),
        id: query.id.clone(),
        status,
        outputs,
        identifiability,
        provenance,
        meta: Map::new(),
    })
}

/// 把 query.bindings 落到每个 input 的模式上。
fn binding_modes<'a>(query: &'a Query) -> (Vec<Mode>, Vec<&'a [BindingCandidate]>, Vec<usize>) {
    let computation = &query.computation;
    let mut modes = vec![Mode::Bound; computation.inputs.len()];
    let mut domains: Vec<&'a [BindingCandidate]> = Vec::new();
    let mut domain_inputs: Vec<usize> = Vec::new();
    for binding in &query.bindings {
        let Some(index) = computation
            .inputs
            .iter()
            .position(|input| input.id == binding.input())
        else {
            continue;
        };
        match binding {
            QueryBinding::Domain { candidates, .. } => {
                modes[index] = Mode::Domain(domains.len());
                domains.push(candidates);
                domain_inputs.push(index);
            }
            QueryBinding::Free { .. } => modes[index] = Mode::Free,
            // 连续绑定由 `uses_continuous_solver` 分流到区间求解，不走枚举。
            QueryBinding::Interval { .. } => {}
        }
    }
    (modes, domains, domain_inputs)
}

/// 沿 NodeArg 的 input / node 引用反向传播 free 依赖，得到逐输出的 free 集合。
fn output_free_sets(
    computation: &Computation,
    free_ordinals: &BTreeMap<&str, usize>,
) -> Vec<BTreeSet<usize>> {
    let node_index: BTreeMap<&str, usize> = computation
        .nodes
        .iter()
        .enumerate()
        .map(|(index, node)| (node.id.as_str(), index))
        .collect();
    let mut taint: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); computation.nodes.len()];
    for _ in 0..=computation.nodes.len() {
        let mut changed = false;
        for (position, node) in computation.nodes.iter().enumerate() {
            let mut current = BTreeSet::new();
            for arg in &node.args {
                if let Some(input) = arg.input.as_deref() {
                    if let Some(ordinal) = free_ordinals.get(input) {
                        current.insert(*ordinal);
                    }
                }
                if let Some(id) = arg.node.as_deref() {
                    if let Some(target) = node_index.get(id) {
                        current.extend(taint[*target].iter().copied());
                    }
                }
            }
            if current != taint[position] {
                taint[position] = current;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    computation
        .outputs
        .iter()
        .map(|output| {
            node_index
                .get(output.node.as_str())
                .map(|index| taint[*index].clone())
                .unwrap_or_default()
        })
        .collect()
}

/// 按当前 choices 覆盖 domain 输入；bound / free 保留声明值。
fn apply_assignment(
    computation: &Computation,
    domains: &[&[BindingCandidate]],
    domain_inputs: &[usize],
    choices: &[usize],
) -> Computation {
    let mut assigned = computation.clone();
    for (position, input_index) in domain_inputs.iter().enumerate() {
        let candidate = &domains[position][choices[position]];
        let input = &mut assigned.inputs[*input_index];
        match (&candidate.uri, &candidate.value) {
            (Some(uri), None) => {
                input.uri = Some(uri.clone());
                input.format = candidate.format.clone();
                input.value = None;
            }
            (None, Some(value)) => {
                input.value = Some(value.clone());
                input.unit = candidate.unit.clone();
                input.uri = None;
            }
            _ => {}
        }
    }
    assigned
            }

/// 行主序递增；最后一个 domain 变化最快。返回是否还有下一个赋值。
fn advance(choices: &mut [usize], domains: &[&[BindingCandidate]]) -> bool {
    for position in (0..choices.len()).rev() {
        choices[position] += 1;
        if choices[position] < domains[position].len() {
            return true;
        }
        choices[position] = 0;
    }
    false
}

/// 检查一个赋值是否通过全部 target；失败返回首个具体原因。
/// 一个赋值对 targets 的判定结果。
enum TargetCheck {
    /// 全部 target 满足。
    Satisfied,
    /// 数值可得，但约束不满足：这是真实的“无解”证据。
    Mismatch(String),
    /// 数值本身不可得（非 ok / 非标量）：不能据此断言 empty。
    Unmeasurable(String, Option<BackendStatus>),
}

fn survived(outputs: &[OutputResult], targets: &[QueryTarget]) -> TargetCheck {
    for target in targets {
        let Some(item) = outputs.iter().find(|item| item.id == target.output) else {
            return TargetCheck::Unmeasurable(
                format!("输出 `{}` 不在求值结果里", target.output),
                Some(BackendStatus::Error),
            );
        };
        if !item.status.is_ok() {
            return TargetCheck::Unmeasurable(
                format!(
                    "输出 `{}` 不可判定（{}：{}）",
                    target.output,
                    item.status.as_str(),
                    item.reason.as_deref().unwrap_or("没有原因")
                ),
                Some(item.status.clone()),
            );
        }
        let Some(value) = item.value.as_ref().and_then(Value::as_f64) else {
            return TargetCheck::Unmeasurable(
                format!(
                    "输出 `{}` 不是标量数值；该候选对 target 不可测",
                    target.output
                ),
                None,
            );
        };
        match target.bounds() {
            Err(problem) => {
                return TargetCheck::Unmeasurable(problem, Some(BackendStatus::Error))
            }
            Ok([low, high]) => {
                if !(low..=high).contains(&value) {
                    return TargetCheck::Mismatch(format!(
                        "输出 `{}` = {value} 不在要求的区间 [{low}, {high}] 内（op `{}`）",
                        target.output, target.op
                    ));
                }
            }
            // 没有第三条分支：`bounds()` 对未知 op 与缺字段一律返回 Err，
            // 上面那条 Err 分支就是「这条约束没法判定」的唯一出口（不静默放行）。
        }
    }
    TargetCheck::Satisfied
}

/// 多个不可判定原因里取最具体的一条。
fn dominant_unmeasurable(
    items: &[(String, Option<BackendStatus>)],
) -> (Option<BackendStatus>, String) {
    let rank = |status: &Option<BackendStatus>| match status {
        Some(BackendStatus::NeedsBackend) => 3,
        Some(BackendStatus::Error) => 2,
        Some(BackendStatus::Missing) => 1,
        _ => 0,
    };
    let mut best = 0;
    let mut chosen: Option<&(String, Option<BackendStatus>)> = None;
    for item in items {
        let current = rank(&item.1);
        if chosen.is_none() || current > best {
            best = current;
            chosen = Some(item);
        }
    }
    match chosen {
        Some((reason, status)) => (status.clone(), reason.clone()),
        None => (None, "没有可判定原因".to_string()),
    }
}

/// 存活赋值中取最具体的失败原因：needs_backend > error > missing。
fn dominant_failure(items: &[&OutputResult]) -> (Option<BackendStatus>, String) {
    let mut best: Option<(u8, BackendStatus, String)> = None;
    for item in items {
        if item.status.is_ok() {
            continue;
        }
        let rank = match item.status {
            BackendStatus::NeedsBackend => 3,
            BackendStatus::Error => 2,
            BackendStatus::Missing => 1,
            _ => 0,
        };
        if best
            .as_ref()
            .map(|(current, _, _)| rank > *current)
            .unwrap_or(true)
        {
            best = Some((
                rank,
                item.status.clone(),
                item.reason
                    .clone()
                    .unwrap_or_else(|| "没有原因".to_string()),
            ));
        }
    }
    match best {
        Some((_, status, reason)) => (Some(status), reason),
        None => (None, String::new()),
    }
}

/// 候选在 identifiability.remaining 里的表示（引用或内联）。
fn candidate_value(candidate: &BindingCandidate) -> Value {
    let mut map = Map::new();
    if let Some(uri) = &candidate.uri {
        map.insert("uri".to_string(), Value::String(uri.clone()));
        if let Some(format) = &candidate.format {
            map.insert("format".to_string(), Value::String(format.clone()));
        }
    } else if let Some(value) = &candidate.value {
        map.insert("value".to_string(), value.clone());
        if let Some(unit) = &candidate.unit {
            map.insert("unit".to_string(), Value::String(unit.as_str().to_string()));
        }
    }
    Value::Object(map)
}

/// bound input 的声明表示（value+unit 或 uri+format）。
fn input_value(input: &ComputationInput) -> Value {
    let mut map = Map::new();
    if let Some(value) = &input.value {
        map.insert("value".to_string(), value.clone());
        if let Some(unit) = &input.unit {
            map.insert("unit".to_string(), Value::String(unit.as_str().to_string()));
        }
    } else if let Some(uri) = &input.uri {
        map.insert("uri".to_string(), Value::String(uri.clone()));
        if let Some(format) = &input.format {
            map.insert("format".to_string(), Value::String(format.clone()));
        }
    }
    Value::Object(map)
}

/// 逐 input 的绑定状态；domain 只用存活赋值里出现过的候选。
fn binding_states(
    computation: &Computation,
    modes: &[Mode],
    domains: &[&[BindingCandidate]],
    survivor_choices: &[Vec<usize>],
) -> Vec<BindingState> {
    let mut states = Vec::with_capacity(computation.inputs.len());
    for (index, input) in computation.inputs.iter().enumerate() {
        let state = match modes[index] {
            Mode::Bound => BindingState {
                input: input.id.clone(),
                kind: "bound".to_string(),
                identified: true,
                remaining: vec![input_value(input)],
                low: None,
                high: None,
                reason: None,
            },
            Mode::Domain(domain) => {
                let mut used = BTreeSet::new();
                for choices in survivor_choices {
                    used.insert(choices[domain]);
                }
                let mut remaining: Vec<Value> = Vec::new();
                for candidate_index in used {
                    let value = candidate_value(&domains[domain][candidate_index]);
                    if !remaining.contains(&value) {
                        remaining.push(value);
                    }
                }
                let identified = remaining.len() == 1;
                BindingState {
                    input: input.id.clone(),
                    kind: "domain".to_string(),
                    identified,
                    remaining,
                    low: None,
                    high: None,
                    reason: None,
                }
            }
            Mode::Free => BindingState {
                input: input.id.clone(),
                kind: "free".to_string(),
                identified: false,
                remaining: Vec::new(),
                low: None,
                high: None,
                reason: Some("unbounded".to_string()),
            },
        };
        states.push(state);
    }
    states
}

/// 整包状态推导：error > 全 point/set > partial > needs_backend > unknown > empty。
fn derive_status(
    outputs: &[QueryOutput],
    dominant: &[Option<BackendStatus>],
    evaluation_error: bool,
    truncated: bool,
) -> QueryStatus {
    if outputs.is_empty() {
        return QueryStatus::Unknown;
    }
    let all_unknown = outputs
        .iter()
        .all(|item| item.kind == SolutionKind::Unknown);
    let all_empty = outputs.iter().all(|item| item.kind == SolutionKind::Empty);
    let all_solved = outputs
        .iter()
        .all(|item| matches!(item.kind, SolutionKind::Point | SolutionKind::Set));
    let any_region = outputs.iter().any(|item| item.kind == SolutionKind::Region);
    let unobserved: usize = outputs.iter().map(|item| item.unobserved).sum();
    let any_error = dominant
        .iter()
        .flatten()
        .any(|status| *status == BackendStatus::Error);
    if (evaluation_error || any_error) && all_unknown {
        return QueryStatus::Error;
    }
    if all_solved && !truncated && unobserved == 0 {
        return QueryStatus::Ok;
    }
    if all_empty {
        return QueryStatus::Empty;
    }
    if all_unknown && !any_region {
        let all_needs_backend = outputs.iter().enumerate().all(|(index, _)| {
            matches!(
                dominant.get(index).and_then(|status| status.as_ref()),
                Some(BackendStatus::NeedsBackend)
            )
        });
        if all_needs_backend {
            return QueryStatus::NeedsBackend;
        }
        return QueryStatus::Unknown;
    }
    QueryStatus::Partial
}

#[cfg(test)]
mod tests;
