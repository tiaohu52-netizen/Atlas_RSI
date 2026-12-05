//! 三态债务台账：`needs_backend` / `missing` / `undetermined` 不是兜底终态，是待消除的债务工单。
//!
//! `role=request` 与环境绑定（模型引用、词元流、原始值、声明、阈值等）是**调用入口**，
//! 不是待取事实。入口由调用方构造，缺它们不建工单；入口数单独记账，不折叠进燃烧率。
//! 真正的事实债是：不是调用入口、没有只读确定生产者、且尚未持有的必需输入。
//!
//! 宗旨（2026-11-16 用户裁定）：Atlas 的核心是 RSI 的科研基座。三态一旦出现，
//! 必须携带「缺什么、谁能补、补上能走到哪」的解决路径，并进入台账由回路逐轮消除；
//! **没有解决路径的三态输出本身就是缺陷**，不是「待实现」的遮羞布。
//!
//! 债务分三类，消除方式不同：
//! - [`DEBT_NEEDS_BACKEND`]（工程债）：缺算子 / 缺生产者边 → 建生产者（[`RESOLVE_BUILD_PRODUCER`]）；
//! - [`DEBT_MISSING`]（事实债）：缺测量 / 缺外部事实 → 取数（[`RESOLVE_MEASURE`]）；
//! - [`DEBT_UNDETERMINED`]（参照 / 界债或数学边界）：补参照 / 补界（[`RESOLVE_REFERENCE`]），
//!   数学不可识别的则算出精确边界陈述（[`RESOLVE_BOUNDARY`]）——边界陈述本身是正面答案。
//!
//! 台账不是手填的：它从一份能力闭包请求 [`CapabilityClosureRequest`] **重算**得到。
//! 闭包的 `missing_producer` 前沿是工程债（想算但生产者链不完整）；无生产者的必需输入
//! 是事实债（要取的事实）。`debt_ledger_violations` 重放闭包并逐字段比对，手改工单 /
//! 计数 / 燃烧率 / 摘要都会被抓出来。消除债务靠把能力建出来，不是把状态抹掉、编造数值。

use std::collections::{BTreeMap, BTreeSet};

use atlas_capability::{capability_closure, CapabilityClosureRequest};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};

/// 债务工单契约 id。
pub const SCHEMA_DEBT_TICKET: &str = "atlas.debt_ticket/1";
/// 债务台账契约 id。
pub const SCHEMA_DEBT_LEDGER: &str = "atlas.debt_ledger/1";

/// 工程债：缺算子 / 缺后端 / 缺生产者边。
pub const DEBT_NEEDS_BACKEND: &str = "needs_backend";
/// 事实债：缺测量 / 缺外部事实。
pub const DEBT_MISSING: &str = "missing";
/// 参照 / 界债或数学边界。
pub const DEBT_UNDETERMINED: &str = "undetermined";
/// 债务种类白名单（即三态）。
pub const DEBT_KINDS: [&str; 3] = [DEBT_NEEDS_BACKEND, DEBT_MISSING, DEBT_UNDETERMINED];

/// 消除路径：建生产者 / 接后端。
pub const RESOLVE_BUILD_PRODUCER: &str = "build_producer";
/// 消除路径：取数 / 测量。
pub const RESOLVE_MEASURE: &str = "measure";
/// 消除路径：补参照 / 补不确定度界。
pub const RESOLVE_REFERENCE: &str = "provide_reference";
/// 消除路径：算出精确边界陈述（数学不可识别量的正面答案）。
pub const RESOLVE_BOUNDARY: &str = "boundary_statement";
/// 消除路径种类白名单。
pub const RESOLVE_KINDS: [&str; 4] = [
    RESOLVE_BUILD_PRODUCER,
    RESOLVE_MEASURE,
    RESOLVE_REFERENCE,
    RESOLVE_BOUNDARY,
];

/// 工单状态：未消除。
pub const STATUS_OPEN: &str = "open";
/// 工单状态：已消除（带证据）。
pub const STATUS_RESOLVED: &str = "resolved";
/// 工单状态：数学边界已证（带边界陈述证据）。
pub const STATUS_BOUNDARY: &str = "boundary_proven";
/// 工单状态白名单。
pub const STATUSES: [&str; 3] = [STATUS_OPEN, STATUS_RESOLVED, STATUS_BOUNDARY];

/// 一条解决路径：缺什么、谁来补、补上能走到哪。每一项都必须非空可执行。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct ResolutionPath {
    /// 消除路径种类（[`RESOLVE_KINDS`] 之一）。
    pub kind: String,
    /// 补救动作种类（对应 `atlas.action_registry/1` 的动作，如 `extend_producer` / `measure_spec`）。
    pub remedy_action: String,
    /// 已知能产出缺失值的生产者 operation id（若存在）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub producer: Option<String>,
    /// 需要取 / 建的输入 schema（缺失的边）。
    pub missing_inputs: Vec<String>,
    /// 消除后变得可算的量（schema 或描述）。
    pub reachable_after: String,
}

/// 一张债务工单：一个三态出现点 + 它的解决路径。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DebtTicket {
    /// 契约 id。
    pub schema: String,
    /// 稳定身份（`<kind>:<schema>`）。
    pub id: String,
    /// 债务种类（[`DEBT_KINDS`] 之一）。
    pub kind: String,
    /// 出现点：组件 / operation / schema。
    pub locus: String,
    /// 缺什么（非空人话描述）。
    pub missing: String,
    /// 解决路径（必须有，否则工单非法）。
    pub resolution: ResolutionPath,
    /// 状态（[`STATUSES`] 之一）。
    pub status: String,
    /// 消除证据摘要（resolved / boundary_proven 必具）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// 台账计数：全部从工单重算，不接受外部数字。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct DebtCounts {
    /// 工单总数。
    pub total: usize,
    /// 未消除数。
    pub open: usize,
    /// 已消除数。
    pub resolved: usize,
    /// 数学边界已证数。
    pub boundary_proven: usize,
    /// 工程债数。
    pub needs_backend: usize,
    /// 事实债数。
    pub missing: usize,
    /// 参照 / 界债数。
    pub undetermined: usize,
    /// 闭包可达 schema 数（当前可穷尽计算的面）。
    pub reachable: usize,
}

/// 债务燃烧读数：消除是否划算、还剩多少。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DebtBurn {
    /// 已消除（resolved + boundary_proven）。
    pub burned: usize,
    /// 未消除。
    pub open: usize,
    /// 燃烧率 = burned / total（total=0 时为 1.0：无债即完全燃烧）。
    pub burn_rate: f64,
    /// 人话见证：由计数派生。
    pub witness: String,
}

/// 一份可复算的债务台账。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DebtLedger {
    /// 契约 id。
    pub schema: String,
    /// 内嵌闭包请求：台账只靠它重算。
    pub request: CapabilityClosureRequest,
    /// 工单（按 id 排序、去重）。
    pub tickets: Vec<DebtTicket>,
    /// 计数（重算）。
    pub counts: DebtCounts,
    /// 燃烧读数（重算）。
    pub burn: DebtBurn,
    /// 识别出的调用入口 schema 数（不是工单，不进燃烧率）。
    #[serde(default)]
    pub entry_ports: usize,
    /// 台账摘要。
    pub ledger_digest: String,
}

/// 调用入口 schema 白名单（与 `role=="request"`、`atlas.value.*` 共同构成入口面）。
/// 这些 schema 是调用方构造或环境绑定，不是目录内部待取事实。
pub const CALLER_ROOT_SCHEMAS: &[&str] = &[
    "atlas.acceptance_reading/1",
    "atlas.activation_comparison_input/1",
    "atlas.arch_declaration/1",
    "atlas.audit_map/1",
    "atlas.backend_manifest_set/1",
    "atlas.backend_result/1",
    "atlas.behavior_contract/1",
    "atlas.budget_problem/1",
    "atlas.capability_ledger_entry/1",
    "atlas.capcurve_eval_extract/1",
    "atlas.capcurve_extract_meta/1",
    "atlas.capcurve_scaling_input/1",
    "atlas.composition_request/1",
    "atlas.computation/2",
    "atlas.cooperative_edit_recipe/1",
    "atlas.coupling_problem/1",
    "atlas.curvature_spectrum/1",
    "atlas.declaration/4",
    "atlas.draft_divergence_reading/1",
    "atlas.executability_map/1",
    "atlas.experiment_definition/1",
    "atlas.experiment_execution/1",
    "atlas.explore_delta_set/1",
    "atlas.explore_readout/1",
    "atlas.field.probe/1",
    "atlas.fitness_test/1",
    "atlas.fitness_thresholds/1",
    "atlas.fusion.capture/1",
    "atlas.fusion_thresholds/1",
    "atlas.implementation_equivalence/1",
    "atlas.instrument_faces/1",
    "atlas.length_extrapolation/1",
    "atlas.model_graph/1",
    "atlas.model_ref/1",
    "atlas.model_space/1",
    "atlas.norm_dynamics/1",
    "atlas.obligation_ledger/1",
    "atlas.operator_registry/1",
    "atlas.partition_response/1",
    "atlas.pattern_set/1",
    "atlas.plan/1",
    "atlas.probe/1",
    "atlas.process_batch/1",
    "atlas.process_benchmark_arm/1",
    "atlas.process_region_measures/1",
    "atlas.query/1",
    "atlas.query_candidates/1",
    "atlas.role.impacts.input/1",
    "atlas.routing_case/1",
    "atlas.selfmeasure_plan_budget/1",
    "atlas.semantic_evaluation_inputs/1",
    "atlas.semantic_run/1",
    "atlas.specimen_round_observation/1",
    "atlas.token_stream/1",
    "atlas.token_streams/1",
    "atlas.traj_trace/1",
    "atlas.value.bool/1",
    "atlas.value.count/1",
    "atlas.value.json/1",
    "atlas.value.number/1",
    "atlas.value.string/1",
    "atlas.value.string_array/1",
    "atlas.variance_set/1",
    "atlas.weight_index/1",
];

/// 是否调用入口：请求端口、原始值、或环境绑定 schema。
/// 入口由调用方给出；它们不出现在债务工单里。
pub fn is_caller_root(schema: &str, role: &str) -> bool {
    if role == "request" {
        return true;
    }
    if schema.starts_with("atlas.value.") {
        return true;
    }
    CALLER_ROOT_SCHEMAS.binary_search(&schema).is_ok()
}

/// 把全部调用入口 schema 注入 `available`（去重排序）。
/// 返回本次新注入的数量。RSI 闭环用这一步把工作集从「空手持」
/// 切到「改进器可构造任意请求」的真实能力面。
pub fn seed_caller_roots(closure: &mut CapabilityClosureRequest) -> usize {
    let mut roots: BTreeSet<String> = BTreeSet::new();
    for operation in &closure.operations {
        for port in &operation.inputs {
            if port.required && is_caller_root(&port.schema, &port.role) {
                roots.insert(port.schema.clone());
            }
        }
    }
    let mut added = 0usize;
    for schema in roots {
        if !closure.available.contains(&schema) {
            closure.available.push(schema);
            added += 1;
        }
    }
    closure.available.sort();
    closure.available.dedup();
    added
}

/// 从一份能力闭包请求重算债务台账。
///
/// 调用入口（role=request、atlas.value.*、环境绑定）不建工单，只记 `entry_ports`。
/// 两类工单：
/// - 不是入口、无生产者的必需输入 schema（不在 `available` 里）→ 事实债（取数）；
/// - 闭包 `missing_producer` 前沿 → 工程债（建生产者边）。
///
/// 每张工单都带解决路径；`budget_truncated` 不是债务（加大预算即可），不建工单。
pub fn inventory_debts(request: &CapabilityClosureRequest) -> DebtLedger {
    let closure = capability_closure(request);
    let available: BTreeSet<&str> = request.available.iter().map(String::as_str).collect();

    // 生产者索引：output_schema ->  producing op ids（只读确定性）。
    let mut producers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut produced: BTreeSet<&str> = BTreeSet::new();
    for operation in &request.operations {
        if !operation.read_only || !operation.deterministic {
            continue;
        }
        produced.insert(operation.output_schema.as_str());
        producers
            .entry(operation.output_schema.as_str())
            .or_default()
            .push(operation.id.as_str());
    }

    // 消费者索引：input schema -> consuming op ids。
    let mut consumers: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for operation in &request.operations {
        for port in &operation.inputs {
            if port.required {
                consumers
                    .entry(port.schema.as_str())
                    .or_default()
                    .push(operation.id.as_str());
            }
        }
    }

    let mut tickets: Vec<DebtTicket> = Vec::new();
    let mut entry_port_schemas: BTreeSet<&str> = BTreeSet::new();

    // 事实债：不是调用入口、无生产者的必需输入，且尚未持有。
    let mut fact_schemas: BTreeSet<&str> = BTreeSet::new();
    for operation in &request.operations {
        for port in &operation.inputs {
            if !port.required {
                continue;
            }
            if is_caller_root(port.schema.as_str(), &port.role) {
                entry_port_schemas.insert(port.schema.as_str());
                continue;
            }
            if !produced.contains(port.schema.as_str()) && !available.contains(port.schema.as_str())
            {
                fact_schemas.insert(port.schema.as_str());
            }
        }
    }
    for schema in fact_schemas {
        let mut consuming = consumers.get(schema).cloned().unwrap_or_default();
        consuming.sort();
        consuming.dedup();
        let enables: Vec<&str> = request
            .operations
            .iter()
            .filter(|operation| {
                operation
                    .inputs
                    .iter()
                    .any(|port| port.required && port.schema == schema)
            })
            .map(|operation| operation.output_schema.as_str())
            .collect();
        let mut enables_sorted: Vec<String> = enables.iter().map(|s| s.to_string()).collect();
        enables_sorted.sort();
        enables_sorted.dedup();
        tickets.push(DebtTicket {
            schema: SCHEMA_DEBT_TICKET.into(),
            id: format!("{DEBT_MISSING}:{schema}"),
            kind: DEBT_MISSING.into(),
            locus: consuming.join(","),
            missing: format!("必需输入 `{schema}` 无生产者且未持有：要取的事实"),
            resolution: ResolutionPath {
                kind: RESOLVE_MEASURE.into(),
                remedy_action: "measure_spec".into(),
                producer: None,
                missing_inputs: vec![schema.to_string()],
                reachable_after: enables_sorted.join(","),
            },
            status: STATUS_OPEN.into(),
            evidence: None,
        });
    }

    // 工程债：闭包 missing_producer 前沿（想算但生产者链不完整）。
    for schema in &closure.missing_producer {
        let producing = producers.get(schema.as_str()).cloned().unwrap_or_default();
        let mut absent: BTreeSet<String> = BTreeSet::new();
        for operation in &request.operations {
            if &operation.output_schema == schema {
                for port in &operation.inputs {
                    if port.required
                        && !available.contains(port.schema.as_str())
                        && !closure
                            .reachable
                            .iter()
                            .any(|witness| witness.schema == port.schema)
                    {
                        absent.insert(port.schema.clone());
                    }
                }
            }
        }
        tickets.push(DebtTicket {
            schema: SCHEMA_DEBT_TICKET.into(),
            id: format!("{DEBT_NEEDS_BACKEND}:{schema}"),
            kind: DEBT_NEEDS_BACKEND.into(),
            locus: producing.join(","),
            missing: format!("`{schema}` 在闭包前沿：生产者链缺输入边"),
            resolution: ResolutionPath {
                kind: RESOLVE_BUILD_PRODUCER.into(),
                remedy_action: "extend_producer".into(),
                producer: producing.first().map(|id| id.to_string()),
                missing_inputs: absent.into_iter().collect(),
                reachable_after: schema.clone(),
            },
            status: STATUS_OPEN.into(),
            evidence: None,
        });
    }

    tickets.sort_by(|left, right| left.id.cmp(&right.id));
    tickets.dedup_by(|left, right| left.id == right.id);

    let counts = compute_counts(&tickets, closure.reachable.len());
    let burn = compute_burn(&counts);
    let mut ledger = DebtLedger {
        schema: SCHEMA_DEBT_LEDGER.into(),
        request: request.clone(),
        tickets,
        counts,
        burn,
        entry_ports: entry_port_schemas.len(),
        ledger_digest: String::new(),
    };
    ledger.ledger_digest = sha256_text(&canonical(&ledger));
    ledger
}

/// 从工单重算计数。
pub fn compute_counts(tickets: &[DebtTicket], reachable: usize) -> DebtCounts {
    let mut counts = DebtCounts {
        total: tickets.len(),
        open: 0,
        resolved: 0,
        boundary_proven: 0,
        needs_backend: 0,
        missing: 0,
        undetermined: 0,
        reachable,
    };
    for ticket in tickets {
        match ticket.status.as_str() {
            STATUS_OPEN => counts.open += 1,
            STATUS_RESOLVED => counts.resolved += 1,
            STATUS_BOUNDARY => counts.boundary_proven += 1,
            _ => {}
        }
        match ticket.kind.as_str() {
            DEBT_NEEDS_BACKEND => counts.needs_backend += 1,
            DEBT_MISSING => counts.missing += 1,
            DEBT_UNDETERMINED => counts.undetermined += 1,
            _ => {}
        }
    }
    counts
}

/// 从计数重算燃烧读数。
pub fn compute_burn(counts: &DebtCounts) -> DebtBurn {
    let burned = counts.resolved + counts.boundary_proven;
    let burn_rate = if counts.total == 0 {
        1.0
    } else {
        burned as f64 / counts.total as f64
    };
    let witness = format!(
        "债务 {} 张：未消除 {}、已消除 {}、边界已证 {}；燃烧率 {burn_rate:.4}；当前可穷尽可达 {} 个 schema",
        counts.total, counts.open, counts.resolved, counts.boundary_proven, counts.reachable,
    );
    DebtBurn {
        burned,
        open: counts.open,
        burn_rate,
        witness,
    }
}

/// 校验单张工单：种类 / 状态合法，解决路径齐全，消除带证据。
pub fn debt_ticket_violations(ticket: &DebtTicket) -> Vec<String> {
    let mut out = Vec::new();
    let label = format!("ticket[{}]", ticket.id);
    if ticket.schema != SCHEMA_DEBT_TICKET {
        out.push(format!("{label}: schema 不是 `{SCHEMA_DEBT_TICKET}`"));
    }
    if ticket.id.trim().is_empty() {
        out.push(format!("{label}: id 不能为空"));
    }
    if !DEBT_KINDS.contains(&ticket.kind.as_str()) {
        out.push(format!("{label}: 未知债务种类 `{}`", ticket.kind));
    }
    if ticket.locus.trim().is_empty() {
        out.push(format!("{label}: locus 不能为空"));
    }
    if ticket.missing.trim().is_empty() {
        out.push(format!("{label}: missing 不能为空（必须说清缺什么）"));
    }
    if !STATUSES.contains(&ticket.status.as_str()) {
        out.push(format!("{label}: 未知状态 `{}`", ticket.status));
    }
    // 核心硬规则：没有解决路径的三态是缺陷。
    let resolution = &ticket.resolution;
    if !RESOLVE_KINDS.contains(&resolution.kind.as_str()) {
        out.push(format!("{label}: 未知解决路径种类 `{}`", resolution.kind));
    }
    if resolution.remedy_action.trim().is_empty() {
        out.push(format!("{label}: 解决路径缺 remedy_action（缺口必须可执行）"));
    }
    if resolution.reachable_after.trim().is_empty() {
        out.push(format!("{label}: 解决路径缺 reachable_after（必须说清补上能走到哪）"));
    }
    if resolution.kind == RESOLVE_BUILD_PRODUCER && resolution.missing_inputs.is_empty() {
        out.push(format!("{label}: build_producer 必须点名缺失的输入边"));
    }
    // 消除必须带证据；边界已证必须是边界陈述路径。
    match ticket.status.as_str() {
        STATUS_RESOLVED => {
            if ticket.evidence.as_deref().unwrap_or("").trim().is_empty() {
                out.push(format!("{label}: resolved 必须带消除证据"));
            }
        }
        STATUS_BOUNDARY => {
            if resolution.kind != RESOLVE_BOUNDARY {
                out.push(format!("{label}: boundary_proven 的解决路径必须是 boundary_statement"));
            }
            if ticket.evidence.as_deref().unwrap_or("").trim().is_empty() {
                out.push(format!("{label}: boundary_proven 必须带边界陈述证据"));
            }
        }
        _ => {}
    }
    out
}

/// 复算台账并逐字段比对；返回所有违规项。
pub fn debt_ledger_violations(ledger: &DebtLedger) -> Vec<String> {
    let mut out = Vec::new();
    if ledger.schema != SCHEMA_DEBT_LEDGER {
        out.push(format!("schema 不是 `{SCHEMA_DEBT_LEDGER}`：{}", ledger.schema));
    }
    let mut ids: BTreeSet<&str> = BTreeSet::new();
    let mut previous: Option<&str> = None;
    for ticket in &ledger.tickets {
        if !ids.insert(ticket.id.as_str()) {
            out.push(format!("工单 id 重复 `{}`", ticket.id));
        }
        if let Some(last) = previous {
            if last >= ticket.id.as_str() {
                out.push(format!("工单未按 id 排序：`{last}` 在 `{}` 之前", ticket.id));
            }
        }
        previous = Some(ticket.id.as_str());
        out.extend(debt_ticket_violations(ticket));
    }
    let recomputed = inventory_debts(&ledger.request);
    if ledger.request != recomputed.request {
        out.push("内嵌请求与复算请求不一致".into());
    }
    // 债务结构由闭包决定：id 集合与每张工单的 kind/locus/missing/路径目标必须与重算一致。
    // status/evidence 是销账 overlay，允许从 open 推进到 resolved/boundary_proven；
    // 数学边界销账允许把解决路径种类改成 boundary_statement。
    let fresh_by_id: BTreeMap<&str, &DebtTicket> = recomputed
        .tickets
        .iter()
        .map(|ticket| (ticket.id.as_str(), ticket))
        .collect();
    if ledger.tickets.len() != recomputed.tickets.len() {
        out.push(format!(
            "工单数量 {} 与闭包重算 {} 不一致",
            ledger.tickets.len(),
            recomputed.tickets.len()
        ));
    }
    if ledger.entry_ports != recomputed.entry_ports {
        out.push(format!(
            "调用入口数 {} 与闭包重算 {} 不一致",
            ledger.entry_ports, recomputed.entry_ports
        ));
    }
    for ticket in &ledger.tickets {
        let Some(fresh) = fresh_by_id.get(ticket.id.as_str()) else {
            out.push(format!("工单 `{}` 不是闭包重算产生的债务", ticket.id));
            continue;
        };
        for (label, claimed, truth) in [
            ("kind", ticket.kind.as_str(), fresh.kind.as_str()),
            ("locus", ticket.locus.as_str(), fresh.locus.as_str()),
            ("missing", ticket.missing.as_str(), fresh.missing.as_str()),
            (
                "resolution.remedy_action",
                ticket.resolution.remedy_action.as_str(),
                fresh.resolution.remedy_action.as_str(),
            ),
            (
                "resolution.reachable_after",
                ticket.resolution.reachable_after.as_str(),
                fresh.resolution.reachable_after.as_str(),
            ),
        ] {
            if claimed != truth {
                out.push(format!("工单 `{}` 的 {label} 与闭包重算不一致", ticket.id));
            }
        }
        if ticket.resolution.missing_inputs != fresh.resolution.missing_inputs {
            out.push(format!("工单 `{}` 的缺失输入边与闭包重算不一致", ticket.id));
        }
        let boundary_reclass = ticket.status == STATUS_BOUNDARY
            && ticket.resolution.kind == RESOLVE_BOUNDARY;
        if ticket.resolution.kind != fresh.resolution.kind && !boundary_reclass {
            out.push(format!("工单 `{}` 的解决路径种类与闭包重算不一致", ticket.id));
        }
    }
    // 计数 / 燃烧从实际工单（含销账状态）重算；可达面由闭包决定。
    let expected_counts = compute_counts(&ledger.tickets, recomputed.counts.reachable);
    if ledger.counts != expected_counts {
        out.push("计数与工单重算不一致".into());
    }
    let expected_burn = compute_burn(&expected_counts);
    if ledger.burn != expected_burn {
        out.push("燃烧读数与计数重算不一致".into());
    }
    let mut claimed = ledger.clone();
    let digest = std::mem::take(&mut claimed.ledger_digest);
    if sha256_text(&canonical(&claimed)) != digest {
        out.push("台账摘要与内容不一致".into());
    }
    out
}

/// 把一张工单标记为已消除（带证据）；返回新台账（重算计数 / 燃烧 / 摘要）。
///
/// 这是回路销账的入口：消除一张债不是改一个字符串，而是提交证据后整本台账重算。
pub fn resolve_ticket(
    ledger: &DebtLedger,
    ticket_id: &str,
    evidence: &str,
    boundary: bool,
) -> Result<DebtLedger, String> {
    if evidence.trim().is_empty() {
        return Err("消除债务必须带证据，不能空手销账".into());
    }
    let mut next = ledger.clone();
    let mut found = false;
    for ticket in &mut next.tickets {
        if ticket.id == ticket_id {
            found = true;
            if boundary {
                ticket.status = STATUS_BOUNDARY.into();
                ticket.resolution.kind = RESOLVE_BOUNDARY.into();
            } else {
                ticket.status = STATUS_RESOLVED.into();
            }
            ticket.evidence = Some(evidence.to_string());
        }
    }
    if !found {
        return Err(format!("台账里没有工单 `{ticket_id}`"));
    }
    next.counts = compute_counts(&next.tickets, next.counts.reachable);
    next.burn = compute_burn(&next.counts);
    next.ledger_digest = String::new();
    next.ledger_digest = sha256_text(&canonical(&next));
    Ok(next)
}

#[cfg(test)]
mod tests;