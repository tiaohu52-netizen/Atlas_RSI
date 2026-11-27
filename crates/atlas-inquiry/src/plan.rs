//! `inquiry.define` 与 `inquiry.plan`：定义保留、对照真实目录解析、预算截断。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::{BTreeMap, BTreeSet};

use crate::{
    Budget, Inquiry, InquiryRequest, Issue, OperationCatalog, SCHEMA_INQUIRY, SCHEMA_PLAN,
};

/// 计划里的一条已解析步骤。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlanStep {
    /// 步骤 id。
    pub id: String,
    /// 引用的 operation id（原样保留，即便未注册）。
    pub operation: String,
    /// 本步骤服务的未知量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serves: Option<String>,
    /// 端口绑定（来源引用原样保留）。
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// 声明成本；预算声明了某维度而这里缺该维度 ⇒ 记 `missing_cost`，不假设免费。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 要求的证据等级。
    pub required_evidence: String,
    /// 停止条件。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_condition: Option<String>,
    /// 计划阶段的预测；永不作为证据。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted: Option<Value>,
    /// 是否为必需步骤（沿用问题声明）。
    #[serde(default)]
    pub required: bool,
    /// 步骤状态：`planned` / `deferred` / `unregistered_operation` / `needs_backend` /
    /// `invalid_binding`。
    pub status: String,
    /// operation 在目录里的可用性实测（`ready` / `not_ready` / `absent`）。
    pub catalog_availability: String,
    /// 本步骤的具名缺陷。
    #[serde(default)]
    pub issues: Vec<Issue>,
    /// 拓扑深度（0 = 无上游依赖）；不可定序（成环）时为 `None` 并具名原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<usize>,
}

/// 计划里的一条依赖边。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PlanEdge {
    /// 上游步骤 id。
    pub from: String,
    /// 下游步骤 id。
    pub to: String,
    /// 下游消费该边的端口。
    pub port: String,
    /// 该边状态；plan 阶段一律 `unexecuted`（计划不执行任何东西）。
    pub state: String,
}

/// 计划（`atlas.inquiry_plan/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InquiryPlan {
    /// 契约标识。
    pub schema: String,
    /// 所属问题 id。
    pub inquiry: String,
    /// 计划状态：`planned` / `partial` / `needs_backend` / `undetermined`。
    pub status: String,
    /// 已解析步骤（含被预算挡掉的；定义不因预算缩小）。
    pub steps: Vec<PlanStep>,
    /// 依赖边。
    pub edges: Vec<PlanEdge>,
    /// 目录来源（`registered_catalog` / `declared`）。
    pub catalog_origin: String,
    /// 目录条目数（可核对「引用的是真目录，不是内置名单」）。
    pub catalog_operations: usize,
    /// 未注册的 operation（点名，不静默替换）。
    pub unregistered_operations: Vec<String>,
    /// 被预算截断的步骤。
    pub deferred_steps: Vec<String>,
    /// 没有步骤服务的未知量（点名缺哪条边）。
    pub unserved_unknowns: Vec<String>,
    /// 计划层声明成本合计。
    #[serde(default)]
    pub declared_cost: BTreeMap<String, f64>,
    /// 存在未知成本的资源维度（有维度但某些步骤没给成本）。
    #[serde(default)]
    pub unknown_cost_dimensions: Vec<String>,
    /// 证据义务声明：计划里的预测不是证据。
    pub evidence_note: String,
    /// 执行状态：计划本身从不执行任何东西。
    pub execution: String,
    /// 计划层缺陷。
    #[serde(default)]
    pub issues: Vec<Issue>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl InquiryPlan {
    /// 按 id 找步骤。
    pub fn step(&self, id: &str) -> Option<&PlanStep> {
        self.steps.iter().find(|step| step.id == id)
    }

    /// 尚未执行的边（`answer` 用来点名「预算截断/缺后端」留下什么）。
    pub fn unexecuted_edges(&self) -> Vec<String> {
        self.edges
            .iter()
            .filter(|edge| edge.state != "executed")
            .map(|edge| format!("step:{}->{}:{}", edge.from, edge.to, edge.port))
            .collect()
    }
}

/// `inquiry.define`：校验并保留定义。没有后端、没有步骤、没有目录都不影响定义成立。
pub fn define(inquiry: &Inquiry) -> Inquiry {
    let mut issues: Vec<Issue> = Vec::new();

    if inquiry.id.trim().is_empty() {
        issues.push(Issue::new(
            "missing_id",
            "id",
            "问题没有 id；后续计划与答案无法引用它",
            "给问题一个稳定 id",
        ));
    }
    if inquiry.statement.trim().is_empty() {
        issues.push(Issue::new(
            "missing_statement",
            "statement",
            "问题陈述为空；Atlas 不代为补写",
            "写下要回答的问题",
        ));
    }
    if inquiry.question_kind.trim().is_empty() {
        issues.push(Issue::new(
            "missing_question_kind",
            "question_kind",
            "没有问题种类（reflect / react / … 由调用方命名）",
            "声明问题种类",
        ));
    }
    if inquiry.answer_form.trim().is_empty() {
        issues.push(Issue::new(
            "missing_answer_form",
            "answer_form",
            "没有期望答案形态；无法判定答案是否合格",
            "声明 value / set / interval / constraint / …",
        ));
    }
    if inquiry.required_evidence.trim().is_empty() {
        issues.push(Issue::new(
            "missing_required_evidence",
            "required_evidence",
            "没有要求证据等级；无法判断「是否已回答」",
            "声明可接受的证据等级",
        ));
    }

    let mut names: BTreeSet<&str> = BTreeSet::new();
    for (index, unknown) in inquiry.unknowns.iter().enumerate() {
        if !names.insert(unknown.name.as_str()) {
            issues.push(Issue::new(
                "duplicate_unknown",
                &format!("unknowns[{index}].name"),
                format!("未知量 `{}` 重复声明", unknown.name),
                "去掉重复项或改名",
            ));
        }
        if unknown.quantity.trim().is_empty() {
            issues.push(Issue::new(
                "missing_quantity",
                &format!("unknowns[{index}].quantity"),
                format!("未知量 `{}` 没有目标量", unknown.name),
                "声明该未知量指向哪个量",
            ));
        }
    }
    if inquiry.unknowns.is_empty() {
        issues.push(Issue::new(
            "no_unknowns",
            "unknowns",
            "问题没有未知量；它此刻不要求任何测量（定义仍保留）",
            "补充未知量，或把它当作已绑定的陈述",
        ));
    }

    let mut step_ids: BTreeSet<&str> = BTreeSet::new();
    for (index, step) in inquiry.steps.iter().enumerate() {
        if !step_ids.insert(step.id.as_str()) {
            issues.push(Issue::new(
                "duplicate_step",
                &format!("steps[{index}].id"),
                format!("步骤 id `{}` 重复", step.id),
                "给每个步骤唯一 id",
            ));
        }
        if step.operation.trim().is_empty() {
            issues.push(Issue::new(
                "missing_operation",
                &format!("steps[{index}].operation"),
                format!("步骤 `{}` 没有声明 operation", step.id),
                "声明要调用的 operation id",
            ));
        }
    }
    for (dimension, limit) in &inquiry.budget.limits {
        if !limit.is_finite() || *limit < 0.0 {
            issues.push(Issue::new(
                "invalid_budget",
                &format!("budget.limits[{dimension}]"),
                format!("预算维度 `{dimension}` 必须是有限非负数"),
                "改成有限非负数，或删掉该维度（未声明 ≠ 0）",
            ));
        }
    }

    let blocking = issues.iter().any(|issue| issue.code != "no_unknowns");
    Inquiry {
        schema: SCHEMA_INQUIRY.into(),
        status: Some(if blocking {
            "invalid".into()
        } else {
            "defined".into()
        }),
        issues,
        ..inquiry.clone()
    }
}

/// 把来源引用 `step:<id>:<port>` 解析成上游步骤 id。
fn upstream_step(reference: &str) -> Option<String> {
    let rest = reference.strip_prefix("step:")?;
    rest.split(':').next().map(str::to_string)
}

/// 该步骤在预算内吗：预算声明的每个维度都必须有声明成本，且累加不超限。
///
/// 成本未知的维度不当作 0：缺该维度成本 ⇒ 不执行并点名（`missing_cost`）。
fn fits_budget(cost: &BTreeMap<String, f64>, used: &BTreeMap<String, f64>, budget: &Budget) -> bool {
    for (dimension, limit) in &budget.limits {
        let Some(step_cost) = cost.get(dimension) else {
            return false;
        };
        let already = used.get(dimension).copied().unwrap_or(0.0);
        if already + *step_cost > *limit {
            return false;
        }
    }
    true
}

fn accumulate(target: &mut BTreeMap<String, f64>, cost: &BTreeMap<String, f64>) {
    for (dimension, value) in cost {
        *target.entry(dimension.clone()).or_insert(0.0) += *value;
    }
}

/// `inquiry.plan`：对照**已注册 operation 目录**解析步骤，生成 DAG 并按预算截断。
///
/// `catalog` 是真实目录的数据快照（唯一入口注入或调用方声明）；本函数不含任何
/// operation 名字常量。
pub fn plan(inquiry: &Inquiry, catalog: &OperationCatalog) -> InquiryPlan {
    let binding_roles: BTreeSet<String> = inquiry
        .bindings
        .iter()
        .map(|binding| binding.role.clone())
        .collect();
    let step_ids: BTreeSet<String> = inquiry.steps.iter().map(|step| step.id.clone()).collect();

    let mut issues: Vec<Issue> = Vec::new();
    let mut unregistered: BTreeSet<String> = BTreeSet::new();
    let mut declared_cost: BTreeMap<String, f64> = BTreeMap::new();
    let mut unknown_cost: BTreeSet<String> = BTreeSet::new();
    let mut steps: Vec<PlanStep> = Vec::new();

    for declared in &inquiry.steps {
        let mut step_issues: Vec<Issue> = Vec::new();
        let entry = catalog.find(declared.operation.as_str());
        let availability = entry
            .map(|item| item.availability.clone())
            .unwrap_or_else(|| "absent".into());

        match entry {
            None => {
                unregistered.insert(declared.operation.clone());
                step_issues.push(Issue::new(
                    "unregistered_operation",
                    &format!("steps[{}].operation", declared.id),
                    format!(
                        "operation `{}` 不在已注册目录（{} 条）里；不静默替换成别的步骤，也不删掉它",
                        declared.operation,
                        catalog.operations.len()
                    ),
                    format!(
                        "注册 `{}`，或改用目录里真实存在的 operation 后重新 plan",
                        declared.operation
                    ),
                ));
            }
            Some(operation) => {
                if operation.availability != "ready" {
                    step_issues.push(Issue::new(
                        "needs_backend",
                        &format!("steps[{}].operation", declared.id),
                        format!(
                            "operation `{}` 已注册但目录自报 `availability={}`{}",
                            declared.operation,
                            operation.availability,
                            operation
                                .missing
                                .as_ref()
                                .map(|missing| format!("（缺失声明：{missing}）"))
                                .unwrap_or_default()
                        ),
                        "补上该 operation 声明的执行后端；计划保留，不删步骤",
                    ));
                }
                let known: BTreeSet<&str> = operation
                    .inputs
                    .iter()
                    .map(|port| port.name.as_str())
                    .collect();
                for (port, reference) in &declared.inputs {
                    if !known.is_empty() && !known.contains(port.as_str()) {
                        step_issues.push(Issue::new(
                            "unknown_port",
                            &format!("steps[{}].inputs[{}]", declared.id, port),
                            format!(
                                "`{}` 没有输入端口 `{}`；目录声明的端口是 {:?}",
                                declared.operation,
                                port,
                                operation
                                    .inputs
                                    .iter()
                                    .map(|item| item.name.clone())
                                    .collect::<Vec<_>>()
                            ),
                            "改成目录声明的端口名，或换 operation",
                        ));
                    }
                    if let Some(upstream) = upstream_step(reference) {
                        if upstream == declared.id {
                            step_issues.push(Issue::new(
                                "self_reference",
                                &format!("steps[{}].inputs[{}]", declared.id, port),
                                "步骤不能引用自身输出".to_string(),
                                "把该输入绑定到别的步骤或问题绑定",
                            ));
                        } else if !step_ids.contains(&upstream) {
                            step_issues.push(Issue::new(
                                "dangling_edge",
                                &format!("steps[{}].inputs[{}]", declared.id, port),
                                format!("引用了不存在的步骤 `{upstream}`"),
                                "补上该步骤，或改掉这个引用",
                            ));
                        }
                    } else if let Some(role) = reference.strip_prefix("inquiry:") {
                        if !binding_roles.contains(role) {
                            step_issues.push(Issue::new(
                                "unbound_reference",
                                &format!("steps[{}].inputs[{}]", declared.id, port),
                                format!("问题里没有角色为 `{role}` 的绑定"),
                                format!("在 inquiry.bindings 里补 `role={role}`"),
                            ));
                        }
                    }
                }
            }
        }
        if declared.serves.is_none() {
            step_issues.push(Issue::new(
                "unserved_step",
                &format!("steps[{}].serves", declared.id),
                "步骤没有声明它服务哪个未知量；它不进入任何答案的证据链".to_string(),
                "声明 serves=<unknown 名>",
            ));
        }
        // 成本：预算声明了某维度而步骤没给 ⇒ 未知，不补 0。
        for dimension in inquiry.budget.limits.keys() {
            if !declared.cost.contains_key(dimension) {
                unknown_cost.insert(dimension.clone());
            }
        }
        if !declared.cost.is_empty() {
            accumulate(&mut declared_cost, &declared.cost);
        }

        let status = if entry.is_none() {
            "unregistered_operation"
        } else if availability != "ready" {
            "needs_backend"
        } else if !step_issues.is_empty() {
            "invalid_binding"
        } else {
            "planned"
        };
        steps.push(PlanStep {
            id: declared.id.clone(),
            operation: declared.operation.clone(),
            serves: declared.serves.clone(),
            inputs: declared.inputs.clone(),
            cost: declared.cost.clone(),
            required_evidence: declared
                .required_evidence
                .clone()
                .unwrap_or_else(|| inquiry.required_evidence.clone()),
            stop_condition: declared.stop_condition.clone(),
            predicted: declared.predicted.clone(),
            required: declared.required,
            status: status.into(),
            catalog_availability: availability,
            issues: step_issues,
            depth: None,
        });
        issues.extend(steps.last().into_iter().flat_map(|step| step.issues.clone()));
    }

    let mut edges: Vec<PlanEdge> = Vec::new();
    for step in &steps {
        for (port, reference) in &step.inputs {
            if let Some(upstream) = upstream_step(reference) {
                if steps.iter().any(|item| item.id == upstream) {
                    edges.push(PlanEdge {
                        from: upstream,
                        to: step.id.clone(),
                        port: port.clone(),
                        state: "unexecuted".into(),
                    });
                }
            }
        }
    }
    edges.sort_by(|a, b| (&a.to, &a.port, &a.from).cmp(&(&b.to, &b.port, &b.from)));
    edges.dedup();

    let cycle = assign_depths(&mut steps, &edges);
    let mut status = if steps.is_empty() {
        "undetermined"
    } else {
        "planned"
    };
    if let Some(looped) = &cycle {
        status = "undetermined";
        issues.push(Issue::new(
            "cycle",
            "edges",
            format!("计划存在依赖环：{}", looped.join(" → ")),
            "删掉一条成环的输入绑定；不静默断开依赖",
        ));
    }

    // 预算截断：按拓扑序（同深度按 id 字典序）累加；超限或缺成本的步骤记 deferred 并保留。
    if inquiry.budget.declares_any() && cycle.is_none() {
        let mut used: BTreeMap<String, f64> = BTreeMap::new();
        for id in execution_order(&steps) {
            let Some(step) = steps.iter_mut().find(|item| item.id == id) else {
                continue;
            };
            if matches!(step.status.as_str(), "unregistered_operation" | "invalid_binding") {
                continue;
            }
            let missing_dimension = inquiry
                .budget
                .limits
                .keys()
                .find(|dimension| !step.cost.contains_key(*dimension))
                .cloned();
            if let Some(dimension) = missing_dimension {
                step.status = "deferred".into();
                let issue = Issue::new(
                    "missing_cost",
                    &format!("steps[{}].cost[{}]", step.id, dimension),
                    format!(
                        "预算声明了维度 `{dimension}` 但该步骤没有声明成本；不假设它免费，因此不执行、也不删除"
                    ),
                    format!("给步骤 `{}` 声明 cost.{dimension}", step.id),
                );
                step.issues.push(issue.clone());
                issues.push(issue);
                continue;
            }
            if fits_budget(&step.cost, &used, &inquiry.budget) {
                let cost = step.cost.clone();
                accumulate(&mut used, &cost);
            } else {
                step.status = "deferred".into();
                let issue = Issue::new(
                    "deferred_by_budget",
                    &format!("steps[{}]", step.id),
                    format!(
                        "预算截断：已用 {:?} + 本步骤 {:?} 超出限额 {:?}",
                        used, step.cost, inquiry.budget.limits
                    ),
                    "提高预算或降低该步骤成本；定义与依赖边都保留",
                );
                step.issues.push(issue.clone());
                issues.push(issue);
            }
        }
    }

    let deferred_steps: Vec<String> = steps
        .iter()
        .filter(|step| step.status == "deferred")
        .map(|step| step.id.clone())
        .collect();
    let served: BTreeSet<String> = steps
        .iter()
        .filter(|step| step.status != "unregistered_operation")
        .filter_map(|step| step.serves.clone())
        .collect();
    let unserved_unknowns: Vec<String> = inquiry
        .unknowns
        .iter()
        .filter(|unknown| !served.contains(&unknown.name))
        .map(|unknown| unknown.name.clone())
        .collect();
    for unknown in &unserved_unknowns {
        issues.push(Issue::new(
            "unserved_unknown",
            &format!("unknowns[{unknown}]"),
            format!("未知量 `{unknown}` 没有任何已注册步骤服务它"),
            format!("给 `{unknown}` 加一条引用已注册 operation 的步骤"),
        ));
    }

    if cycle.is_none() {
        let blocked = !unregistered.is_empty()
            || !deferred_steps.is_empty()
            || !unserved_unknowns.is_empty()
            || steps.iter().any(|step| step.status == "invalid_binding");
        let needs_backend = steps.iter().any(|step| step.status == "needs_backend");
        let unknown_dimensions: Vec<String> = unknown_cost.iter().cloned().collect();
        status = if blocked {
            "partial"
        } else if needs_backend || !unknown_dimensions.is_empty() {
            if needs_backend {
                "needs_backend"
            } else {
                "partial"
            }
        } else {
            "planned"
        };
    }

    InquiryPlan {
        schema: SCHEMA_PLAN.into(),
        inquiry: inquiry.id.clone(),
        status: status.to_string(),
        steps,
        edges,
        catalog_origin: catalog.origin.clone(),
        catalog_operations: catalog.operations.len(),
        unregistered_operations: unregistered.into_iter().collect(),
        deferred_steps,
        unserved_unknowns,
        declared_cost,
        unknown_cost_dimensions: unknown_cost.into_iter().collect(),
        evidence_note: "计划里的 predicted 值是预测，不是证据；只有 inquiry.answer 收到的执行回执才能进入证据链".into(),
        execution: "not_started".into(),
        issues,
        meta: inquiry.meta.clone(),
    }
}

/// 给步骤定拓扑深度；发现环时返回环上的步骤名。
fn assign_depths(steps: &mut [PlanStep], edges: &[PlanEdge]) -> Option<Vec<String>> {
    let mut incoming: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for step in steps.iter() {
        incoming.entry(step.id.clone()).or_default();
    }
    for edge in edges {
        incoming.entry(edge.to.clone()).or_default().push(edge.from.clone());
    }
    let mut depths: BTreeMap<String, usize> = BTreeMap::new();
    let mut cycle: Option<Vec<String>> = None;
    let mut visiting: Vec<String> = Vec::new();
    for id in steps.iter().map(|step| step.id.clone()).collect::<Vec<_>>() {
        resolve_depth(&id, &incoming, &mut depths, &mut visiting, &mut cycle);
    }
    for step in steps.iter_mut() {
        step.depth = depths.get(&step.id).copied();
    }
    cycle
}

fn resolve_depth(
    node: &str,
    incoming: &BTreeMap<String, Vec<String>>,
    depths: &mut BTreeMap<String, usize>,
    visiting: &mut Vec<String>,
    cycle: &mut Option<Vec<String>>,
) -> Option<usize> {
    if let Some(depth) = depths.get(node) {
        return Some(*depth);
    }
    if visiting.iter().any(|item| item == node) {
        let start = visiting.iter().position(|item| item == node).unwrap_or(0);
        let mut names: Vec<String> = visiting[start..].to_vec();
        names.push(node.to_string());
        if cycle.is_none() {
            *cycle = Some(names);
        }
        return None;
    }
    visiting.push(node.to_string());
    let mut depth = 0usize;
    let mut blocked = false;
    for parent in incoming.get(node).cloned().unwrap_or_default() {
        match resolve_depth(&parent, incoming, depths, visiting, cycle) {
            Some(parent_depth) => depth = depth.max(parent_depth + 1),
            None => blocked = true,
        }
    }
    visiting.pop();
    if blocked {
        return None;
    }
    depths.insert(node.to_string(), depth);
    Some(depth)
}

/// 确定性执行序：深度升序、同深度按 id 字典序（深度未知排最后）。
fn execution_order(steps: &[PlanStep]) -> Vec<String> {
    let mut items: Vec<(usize, String)> = steps
        .iter()
        .map(|step| (step.depth.unwrap_or(usize::MAX), step.id.clone()))
        .collect();
    items.sort();
    items.into_iter().map(|(_, id)| id).collect()
}

/// 计划里被声明为预测的值（供 `answer` 明确排除在证据之外）。
pub fn predictions(plan: &InquiryPlan) -> Vec<(String, Value)> {
    plan.steps
        .iter()
        .filter_map(|step| {
            step.predicted
                .clone()
                .map(|value| (step.id.clone(), value))
        })
        .collect()
}

/// 请求信封里的目录：调用方声明优先，其次注入的真实目录。
pub fn catalog_of(request: &InquiryRequest, injected: OperationCatalog) -> OperationCatalog {
    request.catalog.clone().unwrap_or(injected)
}

/// 计划与问题是否同源（`answer` 用它拒绝混用别的计划的回执）。
pub(crate) fn same_source(inquiry: &Inquiry, plan: &InquiryPlan) -> bool {
    inquiry.id == plan.inquiry
}
