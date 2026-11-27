//! 观测记录 `atlas.observation/1`：**观测到了什么**。
//!
//! 一个观测计划执行后产出一组 [`ObservationRecord`]；每条记录对应计划里的
//! 一个 (节点, 端口) 对，携带真实值 / 单位 / 状态 / 溯源，以及流式推进状态。
//!
//! 设计取向：
//! - `status` 复用 [`atlas_backend::BackendStatus`]，不另造一套词表；
//! - `unit` 复用 [`atlas_core::Unit`]（开放词表，未知单位原样携带）；
//! - `provenance.target` 用字符串记录「实际打到哪里」，因为计划里的目标可能
//!   是角色或路径模式，只有实际触达的对象才能用来复核；
//! - 计划里声明了 `state` 的节点，带 ok 值的记录必须回填 `state_version`
//!   （哪一版状态）；计划要求 `checkpoint` 时还必须给 `freshness`（检查点摘要）。

use std::collections::{BTreeMap, BTreeSet};

use atlas_backend::BackendStatus;
use atlas_compute::Level;
use atlas_core::{open_enum, Unit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::plan::{
    default_capture, default_level, default_phase, default_port_kind, default_progress,
    CapturePolicy, ObservationNode, ObservationPhase, ObservationPlan, ObservationPort, PortKind,
    RecordProgress,
};
use crate::violation::Violation;
use crate::SCHEMA_OBSERVATION;

// 结构类违规的 code。
const CODE_SCHEMA: &str = "schema.unsupported";
const CODE_ID: &str = "observe.id";
const CODE_RECORD: &str = "observe.record";
const CODE_NAME: &str = "observe.name";
const CODE_REF: &str = "observe.reference";
const CODE_SAMPLE: &str = "observe.sample";
const CODE_STATE: &str = "observe.state";
const CODE_COST: &str = "observe.cost";

open_enum! {
    /// 一份观测产物整体处于什么状态。
    ///
    /// 与 [`BackendStatus`] 的区别：它是**计划级**的汇总，额外有流式中间态
    /// （pending / running）与「被丢弃」（dropped）。这些不能被折叠进 missing：
    /// 「还没到」「被预算砍掉」「确实没有」是三种不同的事实。
    pub enum ObservationStatus {
        /// 所有节点的主值都报出了 ok。
        Ok => "ok",
        /// 有值，但部分节点 / 端口未覆盖，或混有 undetermined / missing。
        Partial => "partial",
        /// 已确认没有（节点都报过，但没有 ok）。
        Missing => "missing",
        /// 值在，但缺参照 / 口径，不能下结论。
        Undetermined => "undetermined",
        /// 需要外部后端能力。
        NeedsBackend => "needs_backend",
        /// 计划本身不自洽，或执行失败。
        Error => "error",
        /// 流式尚未开始，或有记录尚未开始。
        Pending => "pending",
        /// 流式进行中。
        Running => "running",
        /// 因预算 / 采样 / 取消被丢弃。
        Dropped => "dropped",
    }
}

impl ObservationStatus {
    /// 是否是终态（`pending` / `running` 返回 `false`）。
    pub fn is_terminal(&self) -> bool {
        !matches!(self, Self::Pending | Self::Running)
    }
}

/// 记录覆盖的窗口，半开区间 `[start, end)`。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, JsonSchema)]
pub struct Window {
    /// 起点（含）。
    pub start: u64,
    /// 终点（不含）。
    pub end: u64,
}

impl Window {
    /// 窗口是否合法：不得为空（`start == end`）、不得反向。
    pub fn is_valid(&self) -> bool {
        self.start < self.end
    }

    /// 窗口覆盖的长度。
    pub fn len(&self) -> u64 {
        self.end.saturating_sub(self.start)
    }

    /// 是否为空窗口（等价于 `!is_valid()` 的严格子集：只有 `start == end`）。
    pub fn is_empty(&self) -> bool {
        self.end <= self.start
    }
}

/// 一条记录的溯源：这条值**实际**是怎么来的。
///
/// 手写 `Default` 而不是 `derive`：`phase` / `capture` / `progress` 都是开放枚举
/// （没有 `Default` 实现），而这里的默认值必须是**声明过的语义**
/// （`forward` / `stats_only` / `done`），不能依赖枚举的第一个变体。
/// `done` 是刻意的：老产物没有 `progress` 字段，说明它确实已经算完了。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RecordProvenance {
    /// 实际触达的目标定位串（`module:blocks.0.attn#out`）；计划里的模式解析后的结果。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub target: String,
    /// 模型内部模块路径（框架自己的命名）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub module_path: String,
    /// 实际发生的阶段。
    #[serde(default = "default_phase")]
    pub phase: ObservationPhase,
    /// 实际采用的采集策略。
    #[serde(default = "default_capture")]
    pub capture: CapturePolicy,
    /// 执行后端 id（空 = 进程内 / 未声明）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub backend: String,
    /// 记录推进状态；默认 `done`（老产物没有这个字段，视为已到终态）。
    #[serde(default = "default_progress")]
    pub progress: RecordProgress,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Default for RecordProvenance {
    fn default() -> Self {
        Self {
            target: String::new(),
            module_path: String::new(),
            phase: default_phase(),
            capture: default_capture(),
            backend: String::new(),
            progress: default_progress(),
            meta: Map::new(),
        }
    }
}

/// 一条观测记录：某个节点某个端口的实际产出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationRecord {
    /// 节点 id（计划里的 `nodes[].id`）。
    pub node: String,
    /// 观测算子（回显计划的 `op`，便于脱离计划阅读）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub op: String,
    /// 级别（回显计划的 `level`）。
    #[serde(default = "default_level")]
    pub level: Level,
    /// 端口名（计划里该节点的 `outputs[].name`）；空 = 该节点唯一端口。
    pub port: String,
    /// 端口种类。
    #[serde(default = "default_port_kind")]
    pub kind: PortKind,
    /// 结果状态。
    pub status: BackendStatus,
    /// 真实值；只有 `ok` 允许出现。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 值的单位；`ok` 且带值时必须给出（开放词表）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 样本数；默认 0（未声明）。
    #[serde(default)]
    pub sample_count: u64,
    /// 值覆盖的窗口（流式 / 批量观测）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<Window>,
    /// 读到的状态版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub state_version: Option<u64>,
    /// 新鲜度标识（检查点摘要 / 时间戳 / 任意稳定串）；缺 = 无法判断新鲜度。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub freshness: Option<String>,
    /// 实际成本（单位见 `Observation.provenance.cost_unit`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost: Option<f64>,
    /// 非 `ok` 的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 这条记录的溯源。
    #[serde(default)]
    pub provenance: RecordProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl ObservationRecord {
    /// 最小记录：节点 + 端口 + 状态，其余取默认值（终态、无值、无原因）。
    pub fn new(node: impl Into<String>, port: impl Into<String>, status: BackendStatus) -> Self {
        Self {
            node: node.into(),
            op: String::new(),
            level: Level::Unknown,
            port: port.into(),
            kind: PortKind::Primary,
            status,
            value: None,
            unit: None,
            sample_count: 0,
            window: None,
            state_version: None,
            freshness: None,
            cost: None,
            reason: None,
            provenance: RecordProvenance::default(),
            meta: Map::new(),
        }
    }

    /// 一条 ok 记录：带值 + 单位，样本数默认 1。
    pub fn ok(
        node: impl Into<String>,
        port: impl Into<String>,
        value: Value,
        unit: Unit,
    ) -> Self {
        let mut record = Self::new(node, port, BackendStatus::Ok);
        record.value = Some(value);
        record.unit = Some(unit);
        record.sample_count = 1;
        record
    }

    /// 一条非 ok 的终态记录：必须写明原因。
    pub fn failed(
        node: impl Into<String>,
        port: impl Into<String>,
        status: BackendStatus,
        reason: impl Into<String>,
    ) -> Self {
        let mut record = Self::new(node, port, status);
        record.reason = Some(reason.into());
        record
    }

    /// 设置推进状态（链式）。
    pub fn with_progress(mut self, progress: RecordProgress) -> Self {
        self.provenance.progress = progress;
        self
    }

    /// 设置端口种类（链式）。
    pub fn with_kind(mut self, kind: PortKind) -> Self {
        self.kind = kind;
        self
    }

    /// 该记录是否已到达终态。
    pub fn is_terminal(&self) -> bool {
        self.provenance.progress == RecordProgress::Done
    }

    /// 校验记录自身：非 ok 必须有原因、ok 必须带值（event / artifact 例外）、
    /// 窗口与成本合法、未到达终态的记录不得声称已有结论。
    pub fn violations(&self) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.node.trim().is_empty() {
            out.push(Violation::new(
                CODE_NAME,
                "node",
                "为空；记录必须指回计划里的节点",
            ));
        }
        let terminal = self.is_terminal();
        let at = format!("{}#{}", self.node, self.port);
        if !terminal {
            // `status` 与 `reason` 在中间态都可以出现：前者是占位状态，后者是
            // 「为什么还没到」的进度说明（例如 `streaming`）。真正的**结论**是
            // `value` / `unit` —— 没到终态就给值，等于把「还在算」说成「已算完」。
            if self.value.is_some() {
                out.push(Violation::new(
                    CODE_RECORD,
                    at.clone(),
                    format!(
                        "progress 为 `{}`（阈值：done 才能给值），却已经带 value；\
                         中间态只报进度与原因，结论等到达终态再写",
                        self.provenance.progress.as_str()
                    ),
                ));
            }
            if self.unit.is_some() {
                out.push(Violation::new(
                    CODE_RECORD,
                    format!("{at}.unit"),
                    format!(
                        "progress 为 `{}`（阈值：done 才能给单位），却已经带 unit；\
                         单位属于结论，请随 value 一起在终态给出",
                        self.provenance.progress.as_str()
                    ),
                ));
            }
        } else {
            match &self.status {
                BackendStatus::Ok => {
                    let value_optional =
                        matches!(self.kind, PortKind::Event | PortKind::Artifact);
                    if self.value.is_none() && !value_optional {
                        out.push(Violation::new(
                            CODE_RECORD,
                            at.clone(),
                            format!(
                                "状态为 ok 却没有 value（阈值：{} 端口必须有值）；\
                                 补上真实值，或改为 undetermined / missing 并写明原因",
                                self.kind.as_str()
                            ),
                        ));
                    }
                    if self.value.is_some() && self.unit.is_none() {
                        out.push(Violation::new(
                            CODE_RECORD,
                            at.clone(),
                            format!(
                                "有值却没有 unit（阈值：必须有单位）；值必须带单位 —— \
                                 无量纲量写 `{}`",
                                Unit::Scalar.as_str()
                            ),
                        ));
                    }
                    if self
                        .reason
                        .as_deref()
                        .is_some_and(|reason| !reason.trim().is_empty())
                    {
                        out.push(Violation::new(
                            CODE_RECORD,
                            at.clone(),
                            "状态为 ok 却带 reason（阈值：ok 的 reason 为空）；\
                             删掉 reason，或把状态改成非 ok",
                        ));
                    }
                }
                status => {
                    if self
                        .reason
                        .as_deref()
                        .map_or(true, |reason| reason.trim().is_empty())
                    {
                        out.push(Violation::new(
                            CODE_RECORD,
                            at.clone(),
                            format!(
                                "状态为 `{}` 却没有 reason（阈值：非空原因）；非 ok 必须写明为什么",
                                status.as_str()
                            ),
                        ));
                    }
                    if self.value.is_some() {
                        out.push(Violation::new(
                            CODE_RECORD,
                            at.clone(),
                            format!(
                                "状态为 `{}` 却带 value（阈值：只有 ok 带值）；\
                                 删掉 value，或把状态改成 ok",
                                status.as_str()
                            ),
                        ));
                    }
                }
            }
        }
        if let Some(window) = &self.window {
            if !window.is_valid() {
                out.push(Violation::new(
                    CODE_SAMPLE,
                    format!("{at}.window"),
                    format!(
                        "为 [{}, {})（阈值：start < end）；窗口必须 start < end —— 调整边界",
                        window.start, window.end
                    ),
                ));
            }
        }
        if let Some(cost) = self.cost {
            if !cost.is_finite() || cost < 0.0 {
                out.push(Violation::new(
                    CODE_COST,
                    format!("{at}.cost"),
                    format!("为 {cost}（阈值：≥ 0 的有限数）；实际成本不能为负或非有限"),
                ));
            }
        }
        out
    }
}

/// 观测产物的溯源与汇总。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObservationProvenance {
    /// 执行者（后端 id / 脚本 / 人）。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub evaluator: String,
    /// 实际耗时（毫秒）。
    #[serde(default)]
    pub elapsed_ms: u64,
    /// 计划里的节点总数。
    #[serde(default)]
    pub nodes_total: u64,
    /// 已上报的节点数（去重后）。
    #[serde(default)]
    pub nodes_reported: u64,
    /// 实际总成本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cost_actual: Option<f64>,
    /// 成本单位；空 = 未声明。不同单位的成本不可相加。
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub cost_unit: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// `atlas.observation/1`：一次观测执行的产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Observation {
    /// schema 标识（必须是 `atlas.observation/1`）。
    pub schema: String,
    /// 观测 id（通常等于本次执行 id）。
    pub id: String,
    /// 对应的观测计划 id。
    pub plan: String,
    /// 观测记录。
    #[serde(default)]
    pub events: Vec<ObservationRecord>,
    /// 执行溯源与汇总。
    #[serde(default)]
    pub provenance: ObservationProvenance,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Observation {
    /// 空产物（只有 schema / id / plan），便于逐步追加记录。
    pub fn empty(id: impl Into<String>, plan: impl Into<String>) -> Self {
        Self {
            schema: SCHEMA_OBSERVATION.to_string(),
            id: id.into(),
            plan: plan.into(),
            events: Vec::new(),
            provenance: ObservationProvenance::default(),
            meta: Map::new(),
        }
    }

    /// 结构违规：schema 版本、id，以及「记录必须指回计划的节点 / 端口」。
    ///
    /// 计划级推导（覆盖度、整体状态）请用 [`ObservationPlan::status_of`]。
    /// 每条记录自身的字段校验请用 [`ObservationRecord::violations`]（这里也会调用）。
    pub fn violations(&self, plan: &ObservationPlan) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.schema != SCHEMA_OBSERVATION {
            out.push(Violation::new(
                CODE_SCHEMA,
                "schema",
                format!(
                    "必须是 `{SCHEMA_OBSERVATION}`，收到 `{}`（阈值：精确相等）；请写对版本或升级 Atlas",
                    self.schema
                ),
            ));
        }
        if self.id.trim().is_empty() {
            out.push(Violation::new(
                CODE_ID,
                "id",
                "为空（阈值：非空）；观测产物必须有 id",
            ));
        }
        if self.plan != plan.id {
            out.push(Violation::new(
                CODE_REF,
                "plan",
                format!(
                    "为 `{}`，计划 id 为 `{}`（阈值：两者相等）；观测必须指回它所执行的计划",
                    self.plan, plan.id
                ),
            ));
        }
        let nodes: BTreeMap<&str, &ObservationNode> =
            plan.nodes.iter().map(|node| (node.id.as_str(), node)).collect();
        let mut seen: BTreeSet<(&str, &str)> = BTreeSet::new();
        for (index, record) in self.events.iter().enumerate() {
            let at = format!("events[{index}]");
            out.extend(record.violations().into_iter().map(|item| {
                Violation::new(item.code, format!("{at}: {}", item.subject), item.message)
            }));
            let Some(node) = nodes.get(record.node.as_str()) else {
                if !record.node.trim().is_empty() {
                    out.push(Violation::new(
                        CODE_REF,
                        format!("{at}.node"),
                        format!(
                            "`{}` 不在计划 `{}` 里（阈值：必须是计划里的节点 id）；记录必须指回真实节点",
                            record.node, plan.id
                        ),
                    ));
                }
                continue;
            };
            let Some(port) = find_port(node, &record.port) else {
                if !record.port.trim().is_empty() {
                    out.push(Violation::new(
                        CODE_REF,
                        format!("{at}.port"),
                        format!(
                            "`{}` 不在节点 `{}` 的 outputs 里（阈值：必须是该节点的端口名）；\
                             记录必须指回真实端口",
                            record.port, node.id
                        ),
                    ));
                } else if node.outputs.len() > 1 {
                    out.push(Violation::new(
                        CODE_REF,
                        format!("{at}.port"),
                        format!(
                            "为空，但节点 `{}` 有 {} 个端口（阈值：多端口必须写端口名）；请写清是哪一端口",
                            node.id,
                            node.outputs.len()
                        ),
                    ));
                }
                continue;
            };
            if port.kind != record.kind {
                out.push(Violation::new(
                    CODE_REF,
                    format!("{at}.kind"),
                    format!(
                        "为 `{}`，计划里端口 `{}` 是 `{}`（阈值：两者相等）；种类必须与计划一致",
                        record.kind.as_str(),
                        port.name,
                        port.kind.as_str()
                    ),
                ));
            }
            if !seen.insert((node.id.as_str(), port.name.as_str())) && record.is_terminal() {
                out.push(Violation::new(
                    CODE_RECORD,
                    at.clone(),
                    format!(
                        "与前面的记录重复（同一节点 `{}` 端口 `{}`，阈值：终态记录唯一）；\
                         多次采样请用 window 表达，不要重复终态记录",
                        node.id, port.name
                    ),
                ));
            }
            if !record.provenance.target.trim().is_empty() && node.target.is_none() {
                out.push(Violation::new(
                    CODE_REF,
                    format!("{at}.provenance.target"),
                    format!(
                        "为 `{}`，但节点 `{}` 在计划里没有 target（阈值：有 target 才可回填）；\
                         溯源不得凭空发明观测对象 —— 删掉它，或给节点补 target",
                        record.provenance.target, node.id
                    ),
                ));
            }
            // 状态回填：计划声明了 state 的节点，ok 记录必须说明读到哪一版。
            if let Some(state) = &node.state {
                if record.is_terminal() && record.status == BackendStatus::Ok {
                    if record.state_version.is_none() {
                        out.push(Violation::new(
                            CODE_STATE,
                            format!("{at}.state_version"),
                            format!(
                                "缺失（阈值：状态 `{}` 的 ok 记录必须回填）；\
                                 有值的状态读取必须说明读到的是哪一版",
                                state.id
                            ),
                        ));
                    }
                    if state.checkpoint
                        && record
                            .freshness
                            .as_deref()
                            .map_or(true, |freshness| freshness.trim().is_empty())
                    {
                        out.push(Violation::new(
                            CODE_STATE,
                            format!("{at}.freshness"),
                            format!(
                                "缺失（阈值：状态 `{}` 要求 checkpoint 时必须给摘要）；\
                                 补上 `StreamState::checkpoint_digest()`，或删掉 state.checkpoint",
                                state.id
                            ),
                        ));
                    }
                }
            }
        }
        if let Some(actual) = self.provenance.cost_actual {
            if !actual.is_finite() || actual < 0.0 {
                out.push(Violation::new(
                    CODE_COST,
                    "provenance.cost_actual",
                    format!("为 {actual}（阈值：≥ 0 的有限数）；实际成本不能为负或非有限"),
                ));
            }
        }
        out
    }

    /// 结构违规的渲染文本（每条一行 `[code] subject: message`）。
    pub fn violation_messages(&self, plan: &ObservationPlan) -> Vec<String> {
        self.violations(plan)
            .iter()
            .map(Violation::render)
            .collect()
    }
}

/// 在节点里找端口：端口名为空且节点只有一个端口时命中那个端口。
///
/// 端口名非空时按名字精确匹配；名字为空且节点有多个端口时返回 `None`
/// （多端口记录必须写清端口名）。
pub fn find_port<'a>(node: &'a ObservationNode, name: &str) -> Option<&'a ObservationPort> {
    if name.trim().is_empty() {
        match node.outputs.as_slice() {
            [only] => Some(only),
            _ => None,
        }
    } else {
        node.outputs.iter().find(|port| port.name == name)
    }
}
