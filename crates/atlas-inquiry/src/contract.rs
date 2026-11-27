//! 问题、operation 目录快照与请求信封的类型。全部字段都是调用方声明的数据。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

use crate::{SCHEMA_INQUIRY, SCHEMA_OPERATION_CATALOG};

/// 一条命名问题绑定：`role` 是开放词表（model / corpus / task / condition /
/// variable / …），Atlas 不按 role 名拒绝绑定，也不按 role 名推断语义。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Binding {
    /// 绑定角色；开放词表。
    pub role: String,
    /// 引用（产物 id、URI、库摘要……由调用方定义）。
    pub reference: String,
    /// 引用所声称的契约；未知时留空，不猜。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
}

/// 一个未知量：问题要求 Atlas 去确定的东西。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Unknown {
    /// 未知量名（在问题内唯一）。
    pub name: String,
    /// 目标量；开放词表（`readout.nll`、`parameter.norm`、……）。
    pub quantity: String,
    /// 期望的答案形态（value / set / interval / constraint / equivalence_class / …）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub answer_form: Option<String>,
    /// 可接受的证据等级名单；空 = 继承问题的 `required_evidence`。
    /// 名单内容由调用方声明，本组件不含证据等级偏序。
    #[serde(default)]
    pub acceptable_evidence: Vec<String>,
    /// 该未知量需要什么才能成立（人话；不影响判定）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// 预算：只限制**执行**，不缩小语义。键是开放词表（steps / forwards / tokens /
/// seconds / …），值由调用方给出。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Budget {
    /// 限额表；缺失 = 未声明该维度（不是 0，也不是无限）。
    #[serde(default)]
    pub limits: BTreeMap<String, f64>,
    /// 预算口径的来源声明。
    #[serde(default)]
    pub basis: Map<String, Value>,
}

impl Budget {
    /// 是否声明了任何限额。
    pub fn declares_any(&self) -> bool {
        !self.limits.is_empty()
    }
}

/// 一条具名问题/计划缺陷：`code` + 位置 + 解锁条件。缺什么必须说得出名字。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct Issue {
    /// 机器可读码：`unregistered_operation` / `deferred_by_budget` / `missing_cost` /
    /// `cycle` / `needs_backend` / `no_evidence` / ……
    pub code: String,
    /// 出问题的位置（`steps[eval_a].inputs[out]` 这类可寻址路径）。
    pub path: String,
    /// 说明。
    pub message: String,
    /// 解锁条件：补什么才能让这一步成立。
    pub unlock: String,
}

impl Issue {
    /// 构造一条具名缺陷。
    pub fn new(
        code: impl Into<String>,
        path: impl Into<String>,
        message: impl Into<String>,
        unlock: impl Into<String>,
    ) -> Self {
        Self {
            code: code.into(),
            path: path.into(),
            message: message.into(),
            unlock: unlock.into(),
        }
    }
}

/// 调用方声明的一个计划步骤意图（尚未对照目录）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DeclaredStep {
    /// 步骤 id（问题内唯一）。
    pub id: String,
    /// 要调用的 operation id（`compute.evaluate` 这样的全名）。
    pub operation: String,
    /// 本步骤服务的未知量名；空 = 未声明服务哪个未知量。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub serves: Option<String>,
    /// 端口绑定：端口名 → 来源引用（`inquiry:<role>` / `step:<id>:<port>` /
    /// `literal:<JSON>` / 任意调用方定义的前缀）。
    #[serde(default)]
    pub inputs: BTreeMap<String, String>,
    /// 声明成本：资源名 → 数量（`{"forwards": 2}`）。未声明 = 成本未知，不补 0。
    #[serde(default)]
    pub cost: BTreeMap<String, f64>,
    /// 该步骤要求的证据等级（覆盖问题默认值）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub required_evidence: Option<String>,
    /// 停止条件（人话或可核对表达式）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stop_condition: Option<String>,
    /// 预测值：计划阶段的猜测，**不是证据**。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predicted: Option<Value>,
    /// 是否为必需步骤；未声明按必需处理（缺步骤不能假装完整）。
    #[serde(default = "default_required")]
    pub required: bool,
}

fn default_required() -> bool {
    true
}

/// 问题定义（`atlas.inquiry/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Inquiry {
    /// 契约标识。
    pub schema: String,
    /// 问题 id。
    pub id: String,
    /// 问题种类；开放词表（reflect / react / interact / judge / …）。
    pub question_kind: String,
    /// 问题陈述（原样保留）。
    pub statement: String,
    /// 已知绑定。
    #[serde(default)]
    pub bindings: Vec<Binding>,
    /// 待确定的未知量。
    #[serde(default)]
    pub unknowns: Vec<Unknown>,
    /// 期望答案形态。
    pub answer_form: String,
    /// 要求证据等级（默认口径；未知量可覆盖）。
    pub required_evidence: String,
    /// 预算：只限制执行。
    #[serde(default)]
    pub budget: Budget,
    /// 调用方声明的步骤意图；计划阶段对照真实目录解析。
    #[serde(default)]
    pub steps: Vec<DeclaredStep>,
    /// 修订序号；`inquiry.refine` 递增。
    #[serde(default)]
    pub revision: u32,
    /// 本问题精化自哪个问题（`refine` 写出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub refines: Option<String>,
    /// 定义状态：`defined` / `invalid`（无效也保留定义）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
    /// 定义层的具名缺陷。
    #[serde(default)]
    pub issues: Vec<Issue>,
    /// 溯源（谁声明、依据什么）。
    #[serde(default)]
    pub provenance: Map<String, Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl Default for Inquiry {
    fn default() -> Self {
        Self {
            schema: SCHEMA_INQUIRY.into(),
            id: String::new(),
            question_kind: String::new(),
            statement: String::new(),
            bindings: Vec::new(),
            unknowns: Vec::new(),
            answer_form: String::new(),
            required_evidence: String::new(),
            budget: Budget::default(),
            steps: Vec::new(),
            revision: 0,
            refines: None,
            status: None,
            issues: Vec::new(),
            provenance: Map::new(),
            meta: Map::new(),
        }
    }
}

/// 目录里一条 operation 的端口声明。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct PortDecl {
    /// 端口名。
    pub name: String,
    /// 端口契约（`atlas.computation/2` 之类）。
    pub schema: String,
    /// 是否必需。
    #[serde(default = "default_required")]
    pub required: bool,
}

/// operation 目录里的一条已注册 operation。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct OperationDecl {
    /// operation id（`compute.evaluate`）。
    pub id: String,
    /// 拥有它的组件（只用于展示与具名缺失，不参与匹配）。
    pub component: String,
    /// 声明版本。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    /// 输入端口。
    #[serde(default)]
    pub inputs: Vec<PortDecl>,
    /// 输出端口。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<PortDecl>,
    /// 可用性：`ready` / `not_ready`（来自目录实测，不是本组件的推断）。
    pub availability: String,
    /// 该 operation 自报的缺失说明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub missing: Option<String>,
}

/// 已注册 operation 的目录快照（`atlas.operation_catalog/1`）。
///
/// 这就是「从注册表取真目录」的落点：目录内容作为**输入数据**进来，
/// 本 crate 内不存在任何组件名或 operation 名的白名单。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperationCatalog {
    /// 契约标识。
    pub schema: String,
    /// 目录来源：`registered_catalog`（唯一入口实测）/ `declared`（调用方自报）。
    pub origin: String,
    /// 生成目录的命令（可复算凭据）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub generated_by: Option<String>,
    /// 目录条目。
    #[serde(default)]
    pub operations: Vec<OperationDecl>,
}

impl OperationCatalog {
    /// 空目录（没有任何已注册 operation 时的真实状态；不视为「全部可用」）。
    pub fn empty() -> Self {
        Self {
            schema: SCHEMA_OPERATION_CATALOG.into(),
            origin: "declared".into(),
            generated_by: None,
            operations: Vec::new(),
        }
    }

    /// 按 id 查一条 operation。
    pub fn find(&self, id: &str) -> Option<&OperationDecl> {
        self.operations.iter().find(|item| item.id == id)
    }
}

impl Default for OperationCatalog {
    fn default() -> Self {
        Self::empty()
    }
}

/// 一条执行回执：某个步骤某个端口的实际产出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Observation {
    /// 步骤 id。
    pub step: String,
    /// 端口名。
    pub port: String,
    /// 实际值；缺失值不会被补成 0。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    /// 证据等级：`measured` / `computed` / `declared` / `predicted` / 任意声明值。
    pub evidence: String,
    /// 参照（比较基准、理想模型、留出集……）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 溯源（哪个后端/回执/产物）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub provenance: Option<Value>,
    /// 执行状态声明：`ok` / `needs_backend` / `failed` / `missing`。
    /// 未声明 = 未知，不当成成功。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<String>,
}

/// 请求信封：`inquiry.plan` / `inquiry.answer` / `inquiry.refine` 的输入。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct InquiryRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 问题定义（plan / answer / refine 都需要它；定义永不丢）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub inquiry: Option<Inquiry>,
    /// 已解析的计划（answer / refine 需要）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub plan: Option<crate::InquiryPlan>,
    /// operation 目录快照；缺省时由唯一入口注入真实目录。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub catalog: Option<OperationCatalog>,
    /// 执行回执。
    #[serde(default)]
    pub observations: Vec<Observation>,
    /// 后端可用性声明（`atlas backend list` 之类的事实）；未声明 = 未知。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}
