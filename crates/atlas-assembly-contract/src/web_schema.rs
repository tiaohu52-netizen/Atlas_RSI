//! Web 面板声明与诚实校验五份产物的 JSON Schema 契约（`atlas.web_*/1`）。
//!
//! 这五份产物由 web 组件（`atlas-assembly` 的 `web_components`）声明与产出：
//! 面板声明是工作区界面的唯一权威来源，两份报告是逐条校验的结果，
//! 缺口行与面板快照是宿主提交给组件校验的载荷。
//!
//! **契约只在这里声明一次**：Rust 类型 → `atlas schema --all --out schemas`
//! → Python 生成表。Python 侧只查 `schema_id(kind)`，不写 `atlas.x/N` 字面量。
//!
//! 为什么住在这个 crate 而不是 `atlas-assembly`：`atlas-assembly` 依赖
//! `atlas-registry`，而注册表要消费这些类型。类型住在装配契约 crate 里，
//! 装配层与注册表都看得见，才不会造出依赖环——这正是本 crate 的定位
//! （只放数据契约，装配与注册在别的 crate）。
//!
//! 写法纪律（照已登记 kind 的风格）：
//!
//! * 键集合已知的对象一律 `deny_unknown_fields` ⇒ JSON Schema 里
//!   `additionalProperties: false`；比真实产物更松的写法一律不许。
//! * 「键恒在、值可为 null」的字段用 [`Nullable`]：它 required 且 nullable；
//!   裸 `Option` 在 serde 里有隐式默认值，schema 会允许键**缺失**，那比真实
//!   产物更松。
//! * 词表封闭的字段（缺口来源 / 缺口状态 / 读数层级）写成封闭枚举；
//!   枚举与词表常量同集，由单元测试守住（两份名单不许漂）。
//!
//! 字段与类型全部来自真实产物样本（样本出处见本批报告），不是从数据表推的。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 面板声明契约 id。
pub const SCHEMA_WEB_PANELS: &str = "atlas.web_panels/1";
/// 一行缺口的契约 id。
pub const SCHEMA_WEB_GAP: &str = "atlas.web_gap/1";
/// 缺口校验报告契约 id。
pub const SCHEMA_WEB_GAP_REPORT: &str = "atlas.web_gap_report/1";
/// 面板快照契约 id。
pub const SCHEMA_WEB_SNAPSHOT: &str = "atlas.web_snapshot/1";
/// 快照校验报告契约 id。
pub const SCHEMA_WEB_SNAPSHOT_REPORT: &str = "atlas.web_snapshot_report/1";

/// 缺口来源词表（`atlas.web_gap/1` 的 `source` 字段）。
pub const GAP_SOURCES: [&str; 6] = ["task", "step", "attempt", "live", "handcalc", "host"];

/// 诚实的缺口状态词表（`ok` 不是缺口）。
pub const GAP_STATUSES: [&str; 5] = [
    "needs_backend",
    "undetermined",
    "missing",
    "error",
    "budget_exhausted",
];

/// 读数层级词表。
pub const READING_LEVELS: [&str; 4] = ["L1", "L2", "L3", "unknown"];

/// 「键恒在、值可为 null」的字段类型。
///
/// 为什么不用裸 `Option<T>`：`Option` 在 serde 里有隐式默认值，schemars 因此
/// 不把它列进 `required`，JSON Schema 就会允许键**缺失**——那比真实产物更松。
/// 这里用 `#[serde(untagged)]` 枚举表达「null 或 T」：枚举既不是 `Option`、也没有
/// serde 默认值，所以字段是 **required**，而值仍然是 `null` 或 T。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum Nullable<T> {
    /// 没有值（键仍在）。
    Null,
    /// 有值。
    Value(T),
}

/// 缺口来源（封闭词表，与 [`GAP_SOURCES`] 同集）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebGapSource {
    /// 任务。
    #[serde(rename = "task")]
    Task,
    /// 步骤。
    #[serde(rename = "step")]
    Step,
    /// 一次执行。
    #[serde(rename = "attempt")]
    Attempt,
    /// 实时帧。
    #[serde(rename = "live")]
    Live,
    /// 手算 loop。
    #[serde(rename = "handcalc")]
    Handcalc,
    /// 宿主自身。
    #[serde(rename = "host")]
    Host,
}

impl WebGapSource {
    /// 词表全集（与 [`GAP_SOURCES`] 同序）。
    pub const ALL: [Self; 6] = [
        Self::Task,
        Self::Step,
        Self::Attempt,
        Self::Live,
        Self::Handcalc,
        Self::Host,
    ];
}

/// 诚实的缺口状态（封闭词表，与 [`GAP_STATUSES`] 同集；`ok` 不是缺口）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebGapStatus {
    /// 需要的后端没有注册。
    #[serde(rename = "needs_backend")]
    NeedsBackend,
    /// 跑完了但状态未裁定。
    #[serde(rename = "undetermined")]
    Undetermined,
    /// 缺输入 / 没有回执。
    #[serde(rename = "missing")]
    Missing,
    /// 执行失败。
    #[serde(rename = "error")]
    Error,
    /// 预算用尽。
    #[serde(rename = "budget_exhausted")]
    BudgetExhausted,
}

impl WebGapStatus {
    /// 词表全集（与 [`GAP_STATUSES`] 同序）。
    pub const ALL: [Self; 5] = [
        Self::NeedsBackend,
        Self::Undetermined,
        Self::Missing,
        Self::Error,
        Self::BudgetExhausted,
    ];
}

/// 读数层级（封闭词表，与 [`READING_LEVELS`] 同集）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebReadingLevel {
    /// L1：来源原样读出。
    #[serde(rename = "L1")]
    L1,
    /// L2：宿主按声明规则投影。
    #[serde(rename = "L2")]
    L2,
    /// L3：宿主聚合。
    #[serde(rename = "L3")]
    L3,
    /// 来源没给层级，不得猜测。
    #[serde(rename = "unknown")]
    Unknown,
}

impl WebReadingLevel {
    /// 词表全集（与 [`READING_LEVELS`] 同序）。
    pub const ALL: [Self; 4] = [Self::L1, Self::L2, Self::L3, Self::Unknown];
}

/// 面板声明里的一条来源（HTTP 端点与其请求体样例）。
///
/// `body_schema` 与 `body` 只有带请求体的来源才有（GET 来源没有这两个键），
/// 所以它们可缺省；其余四项恒在。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebPanelSource {
    /// 来源种类（`http`）。
    pub kind: String,
    /// HTTP 方法。
    pub method: String,
    /// 路径。
    pub path: String,
    /// 需要调用方先填的路径参数名；空数组表示这条来源可以直接取址。
    #[serde(default)]
    pub parameters: Vec<String>,
    /// 这条来源说明什么。
    pub note: String,
    /// 请求体口径（可缺省）。
    pub body_schema: Option<String>,
    /// 请求体样例（可缺省）。
    pub body: Option<WebCursorBody>,
}

/// 动态时间线的游标请求体。
///
/// 三个键恒在：`stream` 为 `null` 表示从头读。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebCursorBody {
    /// 流名；`null` 表示从头读。
    pub stream: Nullable<String>,
    /// 从哪一条之后读。
    pub after: u64,
    /// 等多久（毫秒）。
    pub wait_ms: u64,
}

/// 面板声明里的一个字段（名字、层级、是否可空）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebPanelField {
    /// 字段名。
    pub name: String,
    /// 层级（封闭词表）。
    pub level: WebReadingLevel,
    /// 值是否可空。
    pub nullable: bool,
    /// 单位（可缺省）。
    pub unit: Option<String>,
}

/// 一个面板的声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebPanel {
    /// 面板 id。
    pub id: String,
    /// 面板标题。
    pub title: String,
    /// 面板目的。
    pub purpose: String,
    /// 面板的数据来源。
    pub sources: Vec<WebPanelSource>,
    /// 面板的诚实规则。
    pub honesty: Vec<String>,
    /// 没有数据时的显示。
    pub empty_state: String,
    /// 面板声明的字段。
    pub fields: Vec<WebPanelField>,
    /// 这一面板可发起的工具行；只有发起面板声明这个键。
    pub actions: Option<Vec<WebPanelAction>>,
}

/// 面板声明里一行的发起方式（封闭词表）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebPanelLaunch {
    /// 由 inputSchema 的标量属性渲染成表单。
    #[serde(rename = "form")]
    Form,
    /// 零入参：一个按钮直接发起。
    #[serde(rename = "button")]
    Button,
    /// 只声明原因与路线，不渲染发起控件。
    #[serde(rename = "declared_only")]
    DeclaredOnly,
}

/// 一次调用对宿主的影响（封闭词表）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebPanelEffect {
    /// 只读：不改状态、不执行模型。
    #[serde(rename = "read_only")]
    ReadOnly,
    /// 改状态。
    #[serde(rename = "writes_state")]
    WritesState,
    /// 长任务或占 GPU。
    #[serde(rename = "long_or_gpu")]
    LongOrGpu,
    /// 需要宿主本机凭据或本机文件。
    #[serde(rename = "needs_credential")]
    NeedsCredential,
}

/// 一次调用的开销档（封闭词表）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub enum WebPanelCost {
    /// 轻：一次调用返回快。
    #[serde(rename = "light")]
    Light,
    /// 重：响应可达数百 KB 或十余秒。
    #[serde(rename = "heavy")]
    Heavy,
}

/// 面板声明里的一行工具。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebPanelAction {
    /// 工具名（GET /api/tools 公布的名字）。
    pub tool: String,
    /// 发起方式（封闭词表）。
    pub launch: WebPanelLaunch,
    /// 这次调用的影响（封闭词表）。
    pub effects: Vec<WebPanelEffect>,
    /// 开销档（封闭词表）。
    pub cost: WebPanelCost,
    /// 这一行说明什么：可发起时是口径，declared_only 时是原因。
    pub note: String,
    /// 命令行路线。
    pub route: String,
}

/// 面板声明（`atlas.web_panels/1`）。
///
/// 组件自己产出的声明只有两个键；宿主往同一个对象里塞的资产清单是宿主自己的
/// 东西，不在这份契约里。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebPanels {
    /// 契约 id。
    pub schema: String,
    /// 面板清单。
    pub panels: Vec<WebPanel>,
}

/// 一行缺口（`atlas.web_gap/1`）。
///
/// 八个键恒在：`next_edge` / `route` / `evidence_ref` 没有值时是 `null`
/// 而不是缺键——缺失与「有键但没值」是两回事，不许折成同一个。
/// 缺口行不带数值字段：没有读数就没有数字。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebGap {
    /// 契约 id。
    pub schema: String,
    /// 缺口来自哪里（封闭词表）。
    pub source: WebGapSource,
    /// 诚实的状态（封闭词表；`ok` 不是缺口）。
    pub status: WebGapStatus,
    /// 缺的是哪件事。
    pub subject: String,
    /// 为什么没有读数。
    pub reason: String,
    /// 补齐它要补的那条边；没有就是 `null`。
    pub next_edge: Nullable<String>,
    /// 补齐它要走的那条路；没有就是 `null`。
    pub route: Nullable<String>,
    /// 证据引用；没有就是 `null`。
    pub evidence_ref: Nullable<String>,
}

/// 一条违例（校验报告里的每一条）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebViolation {
    /// 违例代号。
    pub code: String,
    /// 违例位置。
    pub path: String,
    /// 说了什么。
    pub message: String,
    /// 怎么解开。
    pub unlock: String,
}

/// 缺口校验报告（`atlas.web_gap_report/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebGapReport {
    /// 契约 id。
    pub schema: String,
    /// 没有违例才是 `true`。
    pub ok: bool,
    /// 逐条违例。
    pub violations: Vec<WebViolation>,
}

/// 快照校验报告（`atlas.web_snapshot_report/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSnapshotReport {
    /// 契约 id。
    pub schema: String,
    /// 没有违例才是 `true`。
    pub ok: bool,
    /// 逐条违例。
    pub violations: Vec<WebViolation>,
}

/// 快照里的一个字段读数（`atlas.web_snapshot/1`）。
///
/// `value` 恒在：没有值时是 `null`。缺失的字段必须写 `missing` 与原因，
/// 不许写成 0。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSnapshotField {
    /// 字段名。
    pub name: String,
    /// 读数；没有值就是 `null`。
    pub value: Nullable<Value>,
    /// 层级（封闭词表；必须有）。
    pub level: WebReadingLevel,
    /// 为什么没有这个读数；没有原因就是 `null`。
    pub reason: Nullable<String>,
    /// 是否声明为缺失（可缺省）。
    pub missing: Option<bool>,
}

/// 快照里的一条读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSnapshotReading {
    /// 读数名（可缺省）。
    pub name: Option<String>,
    /// 读数；没有值就是 `null`（键也可缺省）。
    pub value: Option<Nullable<Value>>,
    /// 层级（封闭词表；必须有）。
    pub level: WebReadingLevel,
}

/// 快照里的转述卡。
///
/// `verified` 与 `evidence_digest` 必须同时出现或同时缺席：宿主核对证据字节
/// 之后才标 verified。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSnapshotNarration {
    /// 是否已核对证据（可缺省）。
    pub verified: Option<bool>,
    /// 证据摘要；没有就是 `null`（键也可缺省）。
    pub evidence_digest: Option<Nullable<String>>,
}

/// 一个面板快照（`atlas.web_snapshot/1`）。
///
/// `fields` / `readings` / `narration` / `executed` / `n_forward` 按快照
/// 带的东西出现，可缺省；`panel` 恒在——没有面板名的快照不知道在说什么。
/// 载荷里没有契约 id 字段：快照的 id 由端口声明携带（组件不校验它）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct WebSnapshot {
    /// 面板 id。
    pub panel: String,
    /// 字段读数（可缺省）。
    pub fields: Option<Vec<WebSnapshotField>>,
    /// 是否执行过（可缺省）。
    pub executed: Option<bool>,
    /// 前向步数（可缺省）。
    pub n_forward: Option<u64>,
    /// 读数条目（可缺省）。
    pub readings: Option<Vec<WebSnapshotReading>>,
    /// 转述卡（可缺省；`null` 与缺省同义）。
    pub narration: Option<Nullable<WebSnapshotNarration>>,
}

/// 本家族声明的全部 kind。
pub const SCHEMA_KINDS: [&str; 5] = [
    "web_panels",
    "web_gap",
    "web_gap_report",
    "web_snapshot",
    "web_snapshot_report",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 5] = [
    ("web_panels", SCHEMA_WEB_PANELS),
    ("web_gap", SCHEMA_WEB_GAP),
    ("web_gap_report", SCHEMA_WEB_GAP_REPORT),
    ("web_snapshot", SCHEMA_WEB_SNAPSHOT),
    ("web_snapshot_report", SCHEMA_WEB_SNAPSHOT_REPORT),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "web_panels" => schema_for!(WebPanels),
        "web_gap" => schema_for!(WebGap),
        "web_gap_report" => schema_for!(WebGapReport),
        "web_snapshot" => schema_for!(WebSnapshot),
        "web_snapshot_report" => schema_for!(WebSnapshotReport),
        _ => return None,
    };
    Some(serde_json::to_value(schema).expect("web schema is JSON serializable"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names<T: Serialize>(values: &[T]) -> Vec<String> {
        values
            .iter()
            .map(|value| {
                serde_json::to_value(value)
                    .expect("词表可序列化")
                    .as_str()
                    .expect("词表是字符串")
                    .to_string()
            })
            .collect()
    }

    /// 词表常量与封闭枚举是同一份名单：两份名单漂了，schema 就会放行词表外的值。
    #[test]
    fn vocabularies_match_the_word_lists() {
        assert_eq!(names(&WebGapSource::ALL), GAP_SOURCES.to_vec());
        assert_eq!(names(&WebGapStatus::ALL), GAP_STATUSES.to_vec());
        assert_eq!(names(&WebReadingLevel::ALL), READING_LEVELS.to_vec());
    }

    #[test]
    fn every_kind_generates_a_schema() {
        for kind in SCHEMA_KINDS {
            assert!(schema_of(kind).is_some(), "kind {kind} 生成不出 schema");
        }
        assert!(schema_of("not_a_kind").is_none());
    }

    #[test]
    fn schema_id_round_trips_to_kind() {
        for (kind, id) in SCHEMA_IDS {
            assert_eq!(kind_of_schema(id), Some(kind));
        }
    }

    /// 纪律的机器检查：这五份产物的键集合完全已知，schema 必须
    /// `additionalProperties: false`，且必填字段非空。
    ///
    /// 比真实产物更松的 schema（顶层允许任意附加属性）会在这里被挡住。
    #[test]
    fn every_schema_is_closed_and_has_required_fields() {
        for kind in SCHEMA_KINDS {
            let schema = schema_of(kind).expect("schema");
            assert_eq!(
                schema.get("additionalProperties"),
                Some(&Value::Bool(false)),
                "kind {kind} 的 schema 允许任意附加属性：比真实产物更松"
            );
            let required = schema
                .get("required")
                .and_then(|value| value.as_array())
                .expect("schema 缺 required 列表：缺失必须具名报错，不折成 0")
                .len();
            assert!(required > 0, "kind {kind} 的 schema 没有必填字段");
        }
    }

    /// 「键恒在、值可为 null」的字段必须 required（裸 Option 会漏掉这点）。
    #[test]
    fn nullable_but_present_fields_are_required() {
        let root = schema_of("web_gap").expect("schema");
        // WebGap 没有嵌套结构类型：schemars 把它的属性直接内联在根上。
        let properties = root
            .get("properties")
            .and_then(|value| value.as_object())
            .expect("WebGap 的属性");
        let required = root
            .get("required")
            .and_then(|value| value.as_array())
            .cloned()
            .unwrap_or_default();
        for name in ["next_edge", "route", "evidence_ref"] {
            let property = properties.get(name).expect("属性");
            assert!(
                allows_null(property, &root),
                "{name} 必须允许 null：{:?}",
                property
            );
            assert!(
                required.iter().any(|item| item == name),
                "{name} 键恒在，必须出现在 required 里：{:?}",
                required
            );
        }
    }

    /// 沿 allOf / $ref 展开一个 schema 允许的形状集合。
    fn resolve<'a>(schema: &'a Value, root: &'a Value) -> Vec<&'a Value> {
        let mut out = Vec::new();
        if let Some(items) = schema.get("allOf").and_then(|value| value.as_array()) {
            for item in items {
                out.extend(resolve(item, root));
            }
            return out;
        }
        if let Some(reference) = schema.get("$ref").and_then(|value| value.as_str()) {
            if let Some(name) = reference.rsplit('/').next() {
                if let Some(target) = root.get("definitions").and_then(|defs| defs.get(name)) {
                    return resolve(target, root);
                }
            }
        }
        out.push(schema);
        out
    }

    /// 一个 schema 是否允许 null（直接写在 type 里，或经 anyOf 之一）。
    fn allows_null(schema: &Value, root: &Value) -> bool {
        resolve(schema, root).iter().any(|item| {
            item.get("type").and_then(|value| value.as_str()) == Some("null")
                || item
                    .get("type")
                    .and_then(|value| value.as_array())
                    .is_some_and(|types| types.iter().any(|kind| kind == "null"))
                || item
                    .get("anyOf")
                    .and_then(|value| value.as_array())
                    .is_some_and(|items| items.iter().any(|sub| allows_null(sub, root)))
        })
    }
}
