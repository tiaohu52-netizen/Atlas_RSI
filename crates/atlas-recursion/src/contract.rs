//! 递归范式的两份契约：`atlas.recursion_request/1` 与 `atlas.recursion_report/1`。
//!
//! 请求是**状态**（不是命令）：调用方把已声明轴、已观测取值、种群、目标证据与
//! 能力闭包前沿写成数据。报告是**判定**：核从同一份状态重算缺口、动作与不动点，
//! 规则再独立复算一次，二者必须逐字节一致。
//!
//! 为什么请求里要带闭环：递归的动作之一是「补出能力图缺的那条边」。能力闭包
//! （`atlas.capability_closure/1`）已经是 Atlas 的既有契约，这里直接消费原件，
//! 不再定义第二份「缺什么 schema」的影子结构。

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::CapabilityClosure;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 请求契约 id。
pub const SCHEMA_RECURSION_REQUEST: &str = "atlas.recursion_request/1";

/// 报告契约 id。
pub const SCHEMA_RECURSION_REPORT: &str = "atlas.recursion_report/1";

/// 种群状态白名单：已铸造 / 已测量 / 已验证。计划态属于候选，不属于种群。
pub const POPULATION_STATUSES: [&str; 3] = ["cast", "measured", "validated"];

/// 候选状态：只能是被选中但尚未铸造的 `planned`。
pub const CANDIDATE_STATUS: &str = "planned";

/// 缺口种类白名单。
pub const GAP_KINDS: [&str; 8] = [
    "axis_coverage",
    "axis_unreachable",
    "spec_coverage",
    "evidence_gap",
    "measurement_gap",
    "capability_frontier",
    "closure_truncated",
    "action_budget",
];

/// 动作种类白名单。
pub const ACTION_KINDS: [&str; 7] = [
    "cast_spec",
    "measure_spec",
    "restore_target",
    "extend_capability",
    "extend_producer",
    "refresh_closure",
    crate::ACTION_REFRESH_MEASUREMENT_BASIS,
];

fn default_weight() -> f64 {
    1.0
}

/// 一个声明轴的状态：声明取值、已观测取值与保真权重。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AxisState {
    /// 轴名（与规格 `meta.axes` 的键同名）。
    pub name: String,
    /// 调用方声明的全部取值（穷举的定义域）。
    pub declared: Vec<String>,
    /// 当前种群已经观测到的取值（必须 ⊆ declared，且由种群推出）。
    pub observed: Vec<String>,
    /// 该轴的保真权重：覆盖增益按权重累加；非负有穷。
    #[serde(default = "default_weight")]
    pub weight: f64,
}

/// 一个目标量的证据状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TargetState {
    /// 目标量（或证书）标识。
    pub quantity: String,
    /// 调用方要求的证据状态（如 `recovered`）。
    pub required_status: String,
    /// 当前证据状态（由生产者的对账报告给出）。
    pub observed_status: String,
    /// 支撑该状态的模型数；`recovered` 且 0 个模型视为无证据。
    #[serde(default)]
    pub models: u64,
}

/// 一个规格在种群或候选里的状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpecState {
    /// 规格 id。
    pub spec_id: String,
    /// 规格文件摘要（`sha256:…`），锁住「这个 id 对应哪份声明」。
    pub spec_digest: String,
    /// 该规格的轴取值。
    #[serde(default)]
    pub axes: BTreeMap<String, String>,
    /// 生命周期状态；种群用 [`POPULATION_STATUSES`]，候选用 [`CANDIDATE_STATUS`]。
    pub status: String,
}

/// 递归范围：轴覆盖（结构切片）或穷举（所有声明候选都要铸造）。
pub const SCOPE_AXIS_COVERAGE: &str = "axis_coverage";

/// 递归范围：穷举——不动点要求候选为空。
pub const SCOPE_EXHAUSTIVE: &str = "exhaustive";

/// 范围白名单。
pub const SCOPE_KINDS: [&str; 2] = [SCOPE_AXIS_COVERAGE, SCOPE_EXHAUSTIVE];

/// 不动点范围：决定「怎样才算穷尽」。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionScope {
    /// `axis_coverage` 只要求声明轴取值全部观测；`exhaustive` 还要求候选为空。
    #[serde(default = "default_scope_kind")]
    pub kind: String,
}

fn default_scope_kind() -> String {
    SCOPE_EXHAUSTIVE.into()
}

impl Default for RecursionScope {
    fn default() -> Self {
        RecursionScope {
            kind: default_scope_kind(),
        }
    }
}

fn default_scope() -> RecursionScope {
    RecursionScope::default()
}

/// 单轮动作预算。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionBudget {
    /// 本轮最多排出的动作数（含全部种类）。
    pub max_actions: usize,
    /// 本轮最多新铸造的规格数。
    pub max_new_specs: usize,
    /// 本轮最多新测量的规格数。
    pub max_measurements: usize,
}

/// `atlas.recursion_request/1` 根对象：一轮递归的完整状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionRequest {
    /// 格式版本；必须等于 [`SCHEMA_RECURSION_REQUEST`]。
    pub schema: String,
    /// 递归链 id（同一实验线共享）。
    pub id: String,
    /// 轮次，从 1 开始。
    pub round: u64,
    /// 上一轮报告的 `report_digest`；第 1 轮为空。
    #[serde(default)]
    pub prior_report: Option<String>,
    /// 声明轴及其观测状态。
    pub axes: Vec<AxisState>,
    /// 目标量及其证据状态。
    pub targets: Vec<TargetState>,
    /// 已铸造/已测量/已验证的种群。
    #[serde(default)]
    pub population: Vec<SpecState>,
    /// 可铸造但尚未铸造的候选（`status = planned`）。
    #[serde(default)]
    pub candidates: Vec<SpecState>,
    /// 能力闭包原件（`atlas.capability_closure/1`）；用于「补组件协作边」的缺口。
    #[serde(default)]
    pub closure: Option<CapabilityClosure>,
    /// 不动点范围：`exhaustive`（默认，候选为空才算穷尽）或 `axis_coverage`（结构切片）。
    #[serde(default = "default_scope")]
    pub scope: RecursionScope,
    /// 本轮预算。
    pub budget: RecursionBudget,
    /// 开放元数据（生产者可写保真目标说明；核不解释它）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 一条具名缺口。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionGap {
    /// 缺口种类；必须属于 [`GAP_KINDS`]。
    pub kind: String,
    /// 缺口主体（`axis:<name>` / `spec:<id>` / `target:<quantity>` / `schema:<id>`）。
    pub subject: String,
    /// 事实描述（已观测多少、缺什么）。
    pub detail: String,
    /// 可执行修补：具体到「铸造哪个取值 / 测量哪个规格 / 声明哪个操作」。
    pub remedy: String,
}

/// 一条下一轮动作。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionAction {
    /// 动作种类；必须属于 [`ACTION_KINDS`]。
    pub kind: String,
    /// 动作对象（与缺口主体同一命名空间）。
    pub subject: String,
    /// 为什么排这条动作。
    pub reason: String,
    /// 怎么执行（命令或生产者改动）。
    pub remedy: String,
    /// 预期覆盖增益（按轴权重累加；非动作类为 0）。
    #[serde(default)]
    pub expected_gain: f64,
}

/// 不动点判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Convergence {
    /// 缺口为空 ⇔ 收敛。
    pub converged: bool,
    /// 未闭合缺口数。
    pub open_gaps: usize,
    /// 未被任何种群规格观测的声明轴取值数。
    pub uncovered_axis_values: usize,
    /// 未达到要求的目标量数。
    pub unmet_targets: usize,
    /// 人话见证：由状态派生——收敛时列出轴值/目标量/候选/闭包的实际取值，
    /// 未收敛时列出未观测轴值、未达标目标、候选与前沿计数。
    pub witness: String,
}

/// 实际排出的动作预算占用。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetUsed {
    /// 排出的动作总数。
    pub actions: usize,
    /// `cast_spec` 动作数。
    pub new_specs: usize,
    /// `measure_spec` 动作数。
    pub measurements: usize,
}

/// `atlas.recursion_report/1` 根对象：一轮递归的判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecursionReport {
    /// 格式版本；必须等于 [`SCHEMA_RECURSION_REPORT`]。
    pub schema: String,
    /// 递归链 id（回显请求）。
    pub id: String,
    /// 轮次（回显请求）。
    pub round: u64,
    /// 内嵌的规范化请求：规则靠它复算整份报告。
    pub request: RecursionRequest,
    /// 请求摘要 `sha256(canonical(request))`。
    pub request_digest: String,
    /// 报告摘要：`sha256(canonical(report with report_digest = ""))`。
    pub report_digest: String,
    /// 下一状态摘要：绑定请求摘要与完整动作序列。
    pub next_state_digest: String,
    /// 具名缺口（按种类与主体排序）。
    pub gaps: Vec<RecursionGap>,
    /// 下一轮动作（按优先级分层，层内确定性排序）。
    pub actions: Vec<RecursionAction>,
    /// 不动点判定。
    pub convergence: Convergence,
    /// 预算占用。
    pub budget_used: BudgetUsed,
    /// 开放元数据。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 报告违例（规则 `recursion.round_sound` 的判定核）。
///
/// 最强的一条是**复算一致**：从内嵌请求重跑核，规范序列化必须与报告逐字节相等。
/// 其余检查只负责给出可读的定位（请求先于报告就不成立时，复算差异没有意义）。
pub fn recursion_violations(report: &RecursionReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_RECURSION_REPORT {
        violations.push(format!(
            "schema 必须是 `{SCHEMA_RECURSION_REPORT}`，得到 `{}`",
            report.schema
        ));
    }
    let request = &report.request;
    if request.schema != SCHEMA_RECURSION_REQUEST {
        violations.push(format!(
            "内嵌请求 schema 必须是 `{SCHEMA_RECURSION_REQUEST}`，得到 `{}`",
            request.schema
        ));
    }
    if request.id.trim().is_empty() {
        violations.push("递归链 id 不能为空".into());
    }
    if request.round == 0 {
        violations.push("轮次从 1 开始，不能是 0".into());
    }
    if report.round != request.round {
        violations.push(format!(
            "报告轮次 {} 与请求轮次 {} 不一致",
            report.round, request.round
        ));
    }
    match (request.round, &request.prior_report) {
        (1, Some(_)) => violations.push("第 1 轮不能有 prior_report（链没有前驱）".into()),
        (n, None) if n > 1 => violations.push(format!(
            "第 {n} 轮缺少 prior_report：递归链断在这里，不能当作新链"
        )),
        (n, Some(digest)) if n > 1 && !is_sha256(digest) => violations.push(format!(
            "第 {n} 轮的 prior_report `{digest}` 不是 sha256 摘要"
        )),
        _ => {}
    }
    if request.budget.max_actions == 0 {
        violations.push("budget.max_actions 必须 > 0（0 动作预算会让缺口永远排不出来）".into());
    }
    if !SCOPE_KINDS.contains(&request.scope.kind.as_str()) {
        violations.push(format!(
            "scope `{}` 不在白名单 {:?}",
            request.scope.kind, SCOPE_KINDS
        ));
    }
    if request.budget.max_new_specs > request.budget.max_actions
        || request.budget.max_measurements > request.budget.max_actions
    {
        violations.push("budget 的分项上限不得超过 max_actions".into());
    }

    check_object_state(request, &mut violations);
    check_gaps(report, &mut violations);
    check_actions(report, &mut violations);
    check_convergence(report, &mut violations);
    check_budget_used(report, &mut violations);
    check_digests(report, &mut violations);

    // 复算一致放在最后：前面结构性违例不影响复算，但复算失败一定是硬违例。
    let recomputed = crate::round::next_round(request);
    if canonical(&recomputed) != canonical(report) {
        violations.push(
            "报告与从内嵌请求复算的结果不一致：缺口 / 动作 / 收敛 / 摘要必须由核重算得到，不能手改"
                .into(),
        );
    }
    violations
}

pub(crate) fn check_object_state(request: &RecursionRequest, violations: &mut Vec<String>) {
    check_axes(request, violations);
    check_targets(request, violations);
    check_population(request, violations);
}

fn check_axes(request: &RecursionRequest, violations: &mut Vec<String>) {
    let mut names = BTreeSet::new();
    let mut declared_total = 0usize;
    for axis in &request.axes {
        if axis.name.trim().is_empty() {
            violations.push("轴名不能为空".into());
            continue;
        }
        if !names.insert(axis.name.as_str()) {
            violations.push(format!("轴 `{}` 重复", axis.name));
        }
        if axis.declared.is_empty() {
            violations.push(format!(
                "轴 `{}` 没有声明取值（空定义域不能参与穷举）",
                axis.name
            ));
        }
        if axis.observed.is_empty() {
            // 空观测合法（新链），但必须与种群一致；不在这里报错。
        }
        if !axis.weight.is_finite() || axis.weight < 0.0 {
            violations.push(format!(
                "轴 `{}` 的权重必须是有限非负数，得到 {}",
                axis.name, axis.weight
            ));
        }
        let declared: BTreeSet<&str> = axis.declared.iter().map(String::as_str).collect();
        if declared.len() != axis.declared.len() {
            violations.push(format!("轴 `{}` 的声明取值有重复", axis.name));
        }
        declared_total += declared.len();
        for value in &axis.observed {
            if !declared.contains(value.as_str()) {
                violations.push(format!(
                    "轴 `{}` 的观测值 `{value}` 不在声明取值内（观测不能越过定义域）",
                    axis.name
                ));
            }
        }
        let observed: BTreeSet<&str> = axis.observed.iter().map(String::as_str).collect();
        if observed.len() != axis.observed.len() {
            violations.push(format!("轴 `{}` 的观测取值有重复", axis.name));
        }
    }
    if !request.axes.is_empty() && declared_total == 0 {
        violations.push("声明轴没有任何取值，递归没有可穷举的定义域".into());
    }
}

fn check_targets(request: &RecursionRequest, violations: &mut Vec<String>) {
    let mut quantities = BTreeSet::new();
    for target in &request.targets {
        if target.quantity.trim().is_empty() {
            violations.push("目标量名不能为空".into());
            continue;
        }
        if !quantities.insert(target.quantity.as_str()) {
            violations.push(format!("目标量 `{}` 重复", target.quantity));
        }
        if target.required_status.trim().is_empty() || target.observed_status.trim().is_empty() {
            violations.push(format!(
                "目标量 `{}` 的 required_status / observed_status 不能为空",
                target.quantity
            ));
        }
        if target.observed_status == target.required_status && target.models == 0 {
            violations.push(format!(
                "目标量 `{}` 声称 `{}` 但没有任何模型支撑（0 个模型不构成证据）",
                target.quantity, target.observed_status
            ));
        }
    }
}

fn check_population(request: &RecursionRequest, violations: &mut Vec<String>) {
    let mut ids = BTreeSet::new();
    for spec in &request.population {
        if spec.spec_id.trim().is_empty() {
            violations.push("种群规格 id 不能为空".into());
            continue;
        }
        if !ids.insert(spec.spec_id.as_str()) {
            violations.push(format!(
                "规格 `{}` 重复（种群与候选共享同一命名空间）",
                spec.spec_id
            ));
        }
        if spec.spec_digest.trim().is_empty() {
            violations.push(format!("种群规格 `{}` 缺 spec_digest", spec.spec_id));
        }
        if !POPULATION_STATUSES.contains(&spec.status.as_str()) {
            violations.push(format!(
                "种群规格 `{}` 的状态 `{}` 不在 {:?}（计划态属于候选）",
                spec.spec_id, spec.status, POPULATION_STATUSES
            ));
        }
    }
    for spec in &request.candidates {
        if spec.spec_id.trim().is_empty() {
            violations.push("候选规格 id 不能为空".into());
            continue;
        }
        if !ids.insert(spec.spec_id.as_str()) {
            violations.push(format!(
                "规格 `{}` 重复（种群与候选共享同一命名空间）",
                spec.spec_id
            ));
        }
        if spec.status != CANDIDATE_STATUS {
            violations.push(format!(
                "候选规格 `{}` 的状态必须是 `{CANDIDATE_STATUS}`，得到 `{}`",
                spec.spec_id, spec.status
            ));
        }
    }
    // 观测值必须由种群推出：状态不是第二个事实源，而是种群轴的投影。
    for axis in &request.axes {
        let derived: BTreeSet<String> = request
            .population
            .iter()
            .filter_map(|spec| spec.axes.get(&axis.name).cloned())
            .collect();
        let observed: BTreeSet<String> = axis.observed.iter().cloned().collect();
        if derived != observed {
            let missing: Vec<&String> = derived.difference(&observed).collect();
            let extra: Vec<&String> = observed.difference(&derived).collect();
            violations.push(format!(
                "轴 `{}` 的 observed 与种群不一致：种群有但未记录 {:?}，记录了但种群没有 {:?}",
                axis.name, missing, extra
            ));
        }
    }
}

fn check_gaps(report: &RecursionReport, violations: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    for gap in &report.gaps {
        if !GAP_KINDS.contains(&gap.kind.as_str()) {
            violations.push(format!(
                "缺口种类 `{}` 不在白名单 {:?}",
                gap.kind, GAP_KINDS
            ));
        }
        if gap.subject.trim().is_empty() || gap.detail.trim().is_empty() {
            violations.push(format!("缺口 `{}` 的 subject / detail 不能为空", gap.kind));
        }
        if gap.remedy.trim().is_empty() {
            violations.push(format!(
                "缺口 `{}:{}` 没有可执行修补（remedy 为空）",
                gap.kind, gap.subject
            ));
        }
        if !seen.insert((gap.kind.clone(), gap.subject.clone())) {
            violations.push(format!("缺口 `{}:{}` 重复", gap.kind, gap.subject));
        }
    }
}

fn check_actions(report: &RecursionReport, violations: &mut Vec<String>) {
    let mut seen = BTreeSet::new();
    for action in &report.actions {
        if !ACTION_KINDS.contains(&action.kind.as_str()) {
            violations.push(format!(
                "动作种类 `{}` 不在白名单 {:?}",
                action.kind, ACTION_KINDS
            ));
        }
        if action.subject.trim().is_empty() {
            violations.push(format!("动作 `{}` 的 subject 不能为空", action.kind));
        }
        if action.reason.trim().is_empty() || action.remedy.trim().is_empty() {
            violations.push(format!(
                "动作 `{}:{}` 缺 reason / remedy",
                action.kind, action.subject
            ));
        }
        if !action.expected_gain.is_finite() || action.expected_gain < 0.0 {
            violations.push(format!(
                "动作 `{}:{}` 的 expected_gain 必须是有限非负数",
                action.kind, action.subject
            ));
        }
        if !seen.insert((action.kind.clone(), action.subject.clone())) {
            violations.push(format!("动作 `{}:{}` 重复", action.kind, action.subject));
        }
    }
}

fn check_convergence(report: &RecursionReport, violations: &mut Vec<String>) {
    let convergence = &report.convergence;
    let expected = report.gaps.is_empty();
    if convergence.converged != expected {
        violations.push(format!(
            "converged={} 但缺口数为 {}（收敛 ⇔ 缺口为空）",
            convergence.converged,
            report.gaps.len()
        ));
    }
    if convergence.open_gaps != report.gaps.len() {
        violations.push(format!(
            "open_gaps={} 与逐条缺口数 {} 不等",
            convergence.open_gaps,
            report.gaps.len()
        ));
    }
    if convergence.witness.trim().is_empty() {
        violations.push("收敛判定缺 witness（必须给出人话见证）".into());
    }
    if convergence.converged {
        if !report.actions.is_empty() {
            violations.push("已收敛但仍有动作：收敛声明不能掩盖待办".into());
        }
        if convergence.uncovered_axis_values != 0 || convergence.unmet_targets != 0 {
            violations.push(format!(
                "已收敛但 uncovered_axis_values={} / unmet_targets={}",
                convergence.uncovered_axis_values, convergence.unmet_targets
            ));
        }
        for axis in &report.request.axes {
            let declared: BTreeSet<&str> = axis.declared.iter().map(String::as_str).collect();
            let observed: BTreeSet<&str> = axis.observed.iter().map(String::as_str).collect();
            if !declared.is_subset(&observed) {
                violations.push(format!("已收敛但轴 `{}` 仍有未观测声明取值", axis.name));
            }
        }
        for target in &report.request.targets {
            if target.observed_status != target.required_status || target.models == 0 {
                violations.push(format!(
                    "已收敛但目标量 `{}` 的状态是 `{}`（要求 `{}`，{} 个模型）",
                    target.quantity, target.observed_status, target.required_status, target.models
                ));
            }
        }
        if report.request.scope.kind == SCOPE_EXHAUSTIVE && !report.request.candidates.is_empty() {
            violations.push(format!(
                "scope=exhaustive 已收敛，但仍有 {} 个候选未铸造（穷举不动点要求候选为空）",
                report.request.candidates.len()
            ));
        }
    }
}

fn check_budget_used(report: &RecursionReport, violations: &mut Vec<String>) {
    let used = &report.budget_used;
    let budget = &report.request.budget;
    let casts = report
        .actions
        .iter()
        .filter(|a| a.kind == "cast_spec")
        .count();
    let measures = report
        .actions
        .iter()
        .filter(|a| a.kind == "measure_spec")
        .count();
    if used.actions != report.actions.len() {
        violations.push(format!(
            "budget_used.actions={} 与实际动作数 {} 不等",
            used.actions,
            report.actions.len()
        ));
    }
    if used.new_specs != casts {
        violations.push(format!(
            "budget_used.new_specs={} 与实际 cast_spec 数 {} 不等",
            used.new_specs, casts
        ));
    }
    if used.measurements != measures {
        violations.push(format!(
            "budget_used.measurements={} 与实际 measure_spec 数 {} 不等",
            used.measurements, measures
        ));
    }
    if used.actions > budget.max_actions
        || used.new_specs > budget.max_new_specs
        || used.measurements > budget.max_measurements
    {
        violations.push(format!(
            "预算超支：动作 {}/{}、新规格 {}/{}、测量 {}/{}",
            used.actions,
            budget.max_actions,
            used.new_specs,
            budget.max_new_specs,
            used.measurements,
            budget.max_measurements
        ));
    }
}

fn check_digests(report: &RecursionReport, violations: &mut Vec<String>) {
    let request_digest = sha256_text(&canonical(&report.request));
    if report.request_digest != request_digest {
        violations.push(format!(
            "request_digest 不是内嵌请求的摘要（声明 {}，重算 {request_digest}）",
            report.request_digest
        ));
    }
    let next_state = sha256_text(&format!("{request_digest}|{}", canonical(&report.actions)));
    if report.next_state_digest != next_state {
        violations.push(format!(
            "next_state_digest 不是「请求摘要 + 动作序列」的摘要（声明 {}，重算 {next_state}）",
            report.next_state_digest
        ));
    }
    let mut bare = report.clone();
    bare.report_digest = String::new();
    let recomputed = sha256_text(&canonical(&bare));
    if report.report_digest != recomputed {
        violations.push(format!(
            "report_digest 不是报告自身的摘要（声明 {}，重算 {recomputed}）",
            report.report_digest
        ));
    }
}

fn is_sha256(text: &str) -> bool {
    text.len() == 71
        && text.starts_with("sha256:")
        && text[7..].chars().all(|ch| ch.is_ascii_hexdigit())
}

/// 规范序列化：结构体字段顺序固定，`BTreeMap` 键有序，递归稳定。
pub(crate) fn canonical<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_default()
}

/// 文本摘要。
pub(crate) fn sha256_text(text: &str) -> String {
    use sha2::{Digest, Sha256};
    format!("sha256:{}", hex::encode(Sha256::digest(text.as_bytes())))
}
