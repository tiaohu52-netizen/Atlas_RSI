//! atlas-space —— **模型空间**的开放契约（`atlas.model_space/1`）。
//!
//! 解决的问题：Atlas 要接受任何模型、任何架构、任何参数、任何向量、
//! 任何理想模型 / 理想轨迹 / 投影，而不是只认某几个已知家族。
//! 这里不预建层类型、不预建算子表、不预建探针名 —— 只定义**可被指认的
//! 实体**（节点 / 参数 / 向量 / 变量 / 条件 / 理想 / 轨迹 / 投影 / 后端）
//! 与它们之间的引用。
//!
//! 三条纪律：
//! 1. **开放词表**：`kind` / `role` / `operator` 都可以是未知名，原样保留；
//! 2. **grounded**：每个实体必须能指回真实节点或真实通路，悬空引用是违规，
//!    不是「忽略」；
//! 3. **缺就写缺**：声明了但没提供值 → `missing`；Atlas 不理解 dtype /
//!    操作符且没有后端 → `needs_backend`。两者都不补 0、不猜。
//!
//! 消费方：`atlas space check`（诊断）、声明 v4（把空间作为自报架构的一部分）、
//! 投影 / 理想轨迹（按 id 引用空间实体）。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod diagnose;
pub mod response;
pub mod schema;
pub mod geometry;

use std::collections::BTreeMap;

use atlas_core::open_enum;
use atlas_core::{Axis, Caliber, DType, OpenName, Unit, ValueRef};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// 模型空间的 schema 标识。
pub const SCHEMA_MODEL_SPACE: &str = "atlas.model_space/1";

/// 空间诊断的 schema 标识。
pub const SCHEMA_SPACE_DIAGNOSIS: &str = "atlas.space_diagnosis/1";

open_enum! {
    /// 实体能否被当前 Atlas 计算。
    pub enum SpaceStatus {
        /// 声明、grounded，且当前后端能计算。
        Ready => "ready",
        /// 声明里**没有任何可取 / 可构造的边**：既不内联，也没有 `store` + `digest`
        /// 内容寻址，构造类实体也没有构造器输入。Atlas 不补 0、不凭名字猜。
        Missing => "missing",
        /// 需要 Atlas 当前没有的后端或 dtype 支持。
        NeedsBackend => "needs_backend",
    }
}

/// 模型身份：只放可核对的事实，不限制家族。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelIdentity {
    /// 模型 id（调用方定义的稳定名字）。
    pub id: String,
    /// 家族名；未知名原样保留。
    #[serde(default)]
    pub family: String,
    /// 架构名；未知名原样保留。
    #[serde(default)]
    pub architecture: String,
    /// 参数总数；未提供为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_parameters: Option<u64>,
    /// 主要 dtype；未提供为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DType>,
    /// 谁声明的（脚本 / 人 / 导出器）。
    #[serde(default)]
    pub declared_by: String,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 空间里的一个节点：层、模块、通路、算子，或任何模型自己命名的结构。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpaceNode {
    /// 全局唯一 id（如 `model.layers.0.attn`）。
    pub id: String,
    /// 节点种类；开放词表（`attention` / `ssm` / `moe` / 任意）。
    pub kind: OpenName,
    /// 语义角色；开放词表。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<OpenName>,
    /// 层号；不是层就为 null。负数允许（相对位置 / 前缀）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<i64>,
    /// 模块路径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub module: Option<String>,
    /// 该节点输出的形状；未提供为 `[]`。
    #[serde(default)]
    pub shape: Vec<u64>,
    /// 该节点的主要 dtype。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DType>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 节点之间的有向连接（残差 / 路由 / 状态递推 / 任意）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpaceEdge {
    /// 起点节点 id。
    pub from: String,
    /// 终点节点 id。
    pub to: String,
    /// 连接种类；开放词表。
    pub kind: OpenName,
    /// 权重 / 系数；未提供为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight: Option<f64>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 参数切片：模型真实持有的权重块（不必展开成逐元素）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParameterSlice {
    /// 全局唯一 id（如 `model.layers.0.attn.q_proj.weight`）。
    pub id: String,
    /// 所属节点 id；悬空即违规。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// 形状。
    #[serde(default)]
    pub shape: Vec<u64>,
    /// 数值类型；未知 dtype 被接受，但下游报 `needs_backend`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DType>,
    /// 元素数；未提供为 null（可由 shape 推出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n: Option<u64>,
    /// 是否可训练；未知为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trainable: Option<bool>,
    /// 坐标系身份（DESIGN_INTERNAL_SPACE_20261025 §2.3：`<run_or_checkpoint_id>/<transform_chain>`）。
    ///
    /// 三态必须可区分：缺键 = 没声明；空字符串 = 按 §2.3 同样视为**未声明**（Atlas 不猜两个空
    /// frame 是否同系）；非空字符串 = 声明了该坐标系。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// 从原始载荷到当前切片的**有序**变换链（`dequant` / `rotate_half` / 任意，开放词表）。
    ///
    /// 三态必须可区分：缺键 = 没声明（`None`）；`[]` = 声明了「没有变换」（`Some(vec![])`）。
    /// 两者在可比性判断上不是同一件事，因此这里不能用 `Vec` 的默认空值折叠掉。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transforms: Option<Vec<String>>,
    /// 内联值（小切片）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 值 blob 的摘要（大切片）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 值所在的 store 根。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<String>,
    /// 自由补充（量化口径、分组大小等）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 向量 / 激活 / 基：模型真实提供的任何一维或多维量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VectorSlice {
    /// 全局唯一 id。
    pub id: String,
    /// 所属节点 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub node: Option<String>,
    /// 基 / 口径名（如 `hidden` / `grad.fisher` / 任意）。
    #[serde(default)]
    pub basis: String,
    /// 形状。
    #[serde(default)]
    pub shape: Vec<u64>,
    /// 数值类型。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<DType>,
    /// 轴（与 bundle 同一套 Axis）。
    #[serde(default)]
    pub axes: BTreeMap<String, Axis>,
    /// 坐标系身份（DESIGN_INTERNAL_SPACE_20261025 §3.3：
    /// `<model_digest>/<run_id>/<module_path>/<position_spec>`）。
    ///
    /// 三态可区分：缺键 = 没声明；空字符串 = 按 §3.3 视为未声明（未声明的切片只允许同 id
    /// 自比较）；非空字符串 = 声明了该坐标系。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// 从原始激活到当前向量的**有序**变换链；缺键 = 没声明（`None`），`[]` = 声明为未变换。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transforms: Option<Vec<String>>,
    /// 内联值（小向量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 值 blob 的摘要（大向量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 值所在的 store 根。与 `ParameterSlice.store` 同义：`store` + `digest` 是内容寻址
    /// 载荷地址，Atlas 自己按 `atlas-store` 取字节、按 `dtype` 解码。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub store: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 变量 `A`：任何可挂载 / 可干预 / 可替换的算子实例。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VariableDecl {
    /// 全局唯一 id。
    pub id: String,
    /// 变量种类；开放词表（`low_rank_addition` / `sparse_ternary` / ...）。
    pub kind: OpenName,
    /// 算子类；开放词表。Atlas 不认识也接受。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub operator: Option<OpenName>,
    /// 作用目标（节点 id）。
    #[serde(default)]
    pub targets: Vec<String>,
    /// 算子的参数（rank / alpha / eps / ...）；原样携带。
    #[serde(default)]
    pub parameters: Map<String, Value>,
    /// 匹配 null 的引用 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 数据条件 `D`：模型要反映的那份真实数据条件。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConditionDecl {
    /// 全局唯一 id。
    pub id: String,
    /// 条件种类；开放词表（`corpus` / `rowset` / `prompt` / `mask` / ...）。
    pub kind: OpenName,
    /// 数据来源（路径 / 快照 / 查询）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    /// 行 / 样本数；未提供为 null。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rows: Option<u64>,
    /// 该条件上读数的单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 条件补充（截断长度、行集口径等）。
    #[serde(default)]
    pub fields: Map<String, Value>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 理想模型 / 理想参照：零训练、只读、绝不进 loss。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct IdealDecl {
    /// 全局唯一 id。
    pub id: String,
    /// 构造种类；开放词表（`empirical_saturated` / `class_optimal` / ...）。
    pub kind: OpenName,
    /// 参照来源（哪个语料 / 哪个构造器）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference: Option<String>,
    /// 内联值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 值 blob 的摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 理想轨迹的一档。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryRung {
    /// 档位 id。
    pub id: String,
    /// 该档的读数 / 命题；原样携带。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 该档的 blob 摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 档位口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<Caliber>,
}

/// 理想轨迹：按档位嵌套的集合值路径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryDecl {
    /// 全局唯一 id。
    pub id: String,
    /// 轨迹种类；开放词表。
    pub kind: OpenName,
    /// 依据的理想模型 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ideal: Option<String>,
    /// 档位（由粗到细）。
    #[serde(default)]
    pub rungs: Vec<TrajectoryRung>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 投影：一个真实量到另一个真实量 / 节点的映射。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionDecl {
    /// 全局唯一 id。
    pub id: String,
    /// 定义域实体 id（节点 / 参数 / 向量 / 变量 / 条件 / 理想 / 轨迹）。
    pub source: String,
    /// 值域实体 id。
    pub target: String,
    /// 估计器名；开放词表。
    pub estimator: String,
    /// 内联值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub value: Option<ValueRef>,
    /// 值 blob 的摘要。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub digest: Option<String>,
    /// 投影口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<Caliber>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 可插拔后端：GPU / DCU / CPU / 探针程序，都只是提案。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BackendDecl {
    /// 后端 id。
    pub id: String,
    /// 后端种类；开放词表。
    pub kind: OpenName,
    /// 当前是否可用。
    pub available: bool,
    /// 能处理的 dtype；空表示未声明。
    #[serde(default)]
    pub dtypes: Vec<DType>,
    /// 设备名。
    #[serde(default)]
    pub devices: Vec<String>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

/// 可计算性声明：模型 / 导出器对某个量给出的状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityDecl {
    /// 量名；开放词表。
    pub quantity: String,
    /// 通路模式或节点 id。
    pub pathway: String,
    /// 状态。
    pub status: SpaceStatus,
    /// 原因（缺少什么 / 需要什么后端）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 证据（产物 / 脚本）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<String>,
}

/// `atlas.model_space/1`：一份完整的、开放的模型空间声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSpace {
    /// schema 标识。
    #[serde(default = "default_schema")]
    pub schema: String,
    /// 模型身份。
    pub model: ModelIdentity,
    /// 结构节点。
    #[serde(default)]
    pub nodes: Vec<SpaceNode>,
    /// 节点连接。
    #[serde(default)]
    pub edges: Vec<SpaceEdge>,
    /// 参数切片。
    #[serde(default)]
    pub parameters: Vec<ParameterSlice>,
    /// 向量 / 激活。
    #[serde(default)]
    pub vectors: Vec<VectorSlice>,
    /// 变量 `A`。
    #[serde(default)]
    pub variables: Vec<VariableDecl>,
    /// 数据条件 `D`。
    #[serde(default)]
    pub conditions: Vec<ConditionDecl>,
    /// 理想参照。
    #[serde(default)]
    pub ideals: Vec<IdealDecl>,
    /// 理想轨迹。
    #[serde(default)]
    pub trajectories: Vec<TrajectoryDecl>,
    /// 投影。
    #[serde(default)]
    pub projections: Vec<ProjectionDecl>,
    /// 可插拔后端。
    #[serde(default)]
    pub backends: Vec<BackendDecl>,
    /// 可计算性声明。
    #[serde(default)]
    pub capabilities: Vec<CapabilityDecl>,
    /// 局部单位声明。
    #[serde(default)]
    pub units: Vec<UnitDecl>,
    /// 自由补充。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

fn default_schema() -> String {
    SCHEMA_MODEL_SPACE.to_string()
}

impl ModelSpace {
    /// 从 JSON 读入；未知字段保留在 `meta` 之外由 serde 忽略（开放读取）。
    pub fn from_json_value(value: &Value) -> Result<Self, SpaceError> {
        Ok(serde_json::from_value(value.clone())?)
    }

    /// 是否为本契约版本。
    pub fn is_model_space(&self) -> bool {
        self.schema == SCHEMA_MODEL_SPACE
    }

    /// 全部实体 id → 种类，用于引用检查与投影寻址。
    pub fn entity_kinds(&self) -> BTreeMap<String, &'static str> {
        let mut out = BTreeMap::new();
        for node in &self.nodes {
            out.entry(node.id.clone()).or_insert("node");
        }
        for parameter in &self.parameters {
            out.entry(parameter.id.clone()).or_insert("parameter");
        }
        for vector in &self.vectors {
            out.entry(vector.id.clone()).or_insert("vector");
        }
        for variable in &self.variables {
            out.entry(variable.id.clone()).or_insert("variable");
        }
        for condition in &self.conditions {
            out.entry(condition.id.clone()).or_insert("condition");
        }
        for ideal in &self.ideals {
            out.entry(ideal.id.clone()).or_insert("ideal");
        }
        for trajectory in &self.trajectories {
            out.entry(trajectory.id.clone()).or_insert("trajectory");
        }
        for projection in &self.projections {
            out.entry(projection.id.clone()).or_insert("projection");
        }
        for unit in &self.units {
            out.entry(unit.id.clone()).or_insert("unit");
        }
        out
    }
}

/// 空间契约错误。
#[derive(Debug, thiserror::Error)]
pub enum SpaceError {
    /// JSON 解析失败。
    #[error("模型空间不是合法 JSON 契约：{0}")]
    Json(#[from] serde_json::Error),
}

#[cfg(test)]
mod tests;

/// `atlas.unit/1`: a local unit declaration with an explicit region.
pub const SCHEMA_UNIT: &str = "atlas.unit/1";

/// One unit port.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitPort {
    /// Port id.
    pub id: String,
    /// Value schema id.
    pub schema: String,
    /// Unit of the value.
    pub unit: Unit,
}

/// Declared boundary of a unit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitBoundary {
    /// Input ports.
    #[serde(default)]
    pub in_ports: Vec<UnitPort>,
    /// Output ports.
    #[serde(default)]
    pub out_ports: Vec<UnitPort>,
    /// Upstream unit ids.
    #[serde(default)]
    pub upstream_units: Vec<String>,
    /// Downstream unit ids.
    #[serde(default)]
    pub downstream_units: Vec<String>,
    /// Known bypass unit/node ids.
    #[serde(default)]
    pub bypasses: Vec<String>,
    /// Whether an unobserved bypass may exist.
    #[serde(default)]
    pub bypass_undeclared: bool,
}

/// Optional unit budget and coverage declaration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitBudget {
    /// Maximum observations.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_observations: Option<u64>,
    /// Estimated input coverage.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub coverage_fraction: Option<f64>,
    /// Declared uncertainty bound.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub uncertainty_bound: Option<f64>,
    /// Known failure domain.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_domain: Option<String>,
}

/// A local unit of the model: region + input domain + history + observation functional.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct UnitDecl {
    /// Schema id.
    pub schema: String,
    /// Stable unit id.
    pub id: String,
    /// Open kind (structure/state/process/function/domain/implementation/...).
    pub kind: OpenName,
    /// Human label; not part of identity.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub label: Option<String>,
    /// Referenced node/parameter/vector ids.
    pub region: Vec<String>,
    /// Input domain (condition id or explicit declaration).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_domain: Option<String>,
    /// History window (open name).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub history_window: Option<OpenName>,
    /// Observation quantity name.
    pub observation_quantity: String,
    /// Observation unit.
    pub observation_unit: Unit,
    /// Declared boundary.
    pub boundary: UnitBoundary,
    /// Optional budget.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget: Option<UnitBudget>,
    /// Open metadata.
    #[serde(default)]
    pub meta: Map<String, Value>,
}
