use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::cost::{default_cost, Cost};
use crate::reliability::{Band, Reliability};

/// 三索引角色卡产物的 schema 标识。
pub const SCHEMA_ROLE: &str = "atlas.role/1";

/// 变量组：一组可训练变量的 Gauss–Newton 度量 `G_vv = J_v^T J_v`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VariableGroup {
    /// 变量组 id，例如 `lora.attn_mlp` 或 `ssm.state`。
    pub id: String,
    /// `G_vv`，按行存储的方阵。
    pub g_vv: Vec<Vec<f64>>,
}

/// 任务梯度：`g_f` 在变量组上的分块。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskGradient {
    /// 任务 slice id，例如 `body` / `recent64`。
    pub id: String,
    /// 变量组 id → `g_f` 分块。
    pub gradients: BTreeMap<String, Vec<f64>>,
}

/// 单个 datum 的测量记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DataPoint {
    /// datum id。
    pub id: String,
    /// teacher-forced loss。
    pub loss: f64,
    /// 变量组 id → `g_z` 分块。
    pub gradients: BTreeMap<String, Vec<f64>>,
    /// influence 剖面（按目标 slice 顺序的读数）。
    #[serde(default)]
    pub influence_profile: Vec<f64>,
    /// 新颖度（可选）。
    #[serde(default)]
    pub novelty: Option<f64>,
    /// 冗余度（可选）。
    #[serde(default)]
    pub redundancy: Option<f64>,
    /// 独立 seed 数；缺省表示只测了一次。
    #[serde(default)]
    pub n_seeds: Option<usize>,
    /// 测量所用 seed（用于 provenance）。
    #[serde(default)]
    pub seed: Option<u64>,
    /// 多 seed 的统计 band。
    #[serde(default)]
    pub band: Option<Band>,
    /// 测量成本。
    #[serde(default = "default_cost")]
    pub cost: Cost,
    /// 该 datum 的匹配 null（可选，原样保留）。
    #[serde(default)]
    pub null: Option<Value>,
}

/// 显式标量投影声明：任务权重 × 变量权重。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ScalarProjection {
    /// 投影名，例如 `body_lora`。
    pub name: String,
    /// 任务 id → 权重。
    pub task_weights: BTreeMap<String, f64>,
    /// 变量组 id → 权重。
    pub variable_weights: BTreeMap<String, f64>,
}

/// 卡片状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RoleStatus {
    /// 已算出 `R`。
    Computed,
    /// 缺少 `g_z` 或 `g_f`。
    MissingFactors,
    /// 维度不一致。
    DimensionMismatch,
    /// `G_vv` 奇异。
    Singular,
    /// 条件数超过阈值（`R` 仍报，但可靠性降为 `U`）。
    CondExceeded,
}

/// 缺因子的三元组（不伪造卡片）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MissingTriple {
    /// datum id。
    pub data: String,
    /// 任务 id。
    pub task: String,
    /// 变量组 id。
    pub variable: String,
    /// 缺哪些因子。
    pub missing: Vec<String>,
}

/// 单张 data × task × variable 卡。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoleCard {
    /// 卡片 id，固定 `role:{data}:{task}:{variable}`。
    pub id: String,
    /// datum id。
    pub data: String,
    /// 任务 id。
    pub task: String,
    /// 变量组 id。
    pub variable: String,
    /// datum 的 loss。
    pub loss: f64,
    /// `g_z` 分块。
    pub g_z: Vec<f64>,
    /// `g_f` 分块。
    pub g_f: Vec<f64>,
    /// `G_vv`。
    pub g_vv: Vec<Vec<f64>>,
    /// influence 剖面。
    pub influence_profile: Vec<f64>,
    /// 新颖度。
    #[serde(default)]
    pub novelty: Option<f64>,
    /// 冗余度。
    #[serde(default)]
    pub redundancy: Option<f64>,
    /// `R`；算不出时为 null。多 seed 聚合时为各 seed `R` 的均值。
    pub role: Option<f64>,
    /// 多 seed 聚合时每个 seed 的 `R`；单次测量为空。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub role_samples: Vec<f64>,
    /// 显式投影后的标量；未声明投影时为 null。
    pub scalar: Option<f64>,
    /// 投影名；未声明时为 null。
    pub projection: Option<String>,
    /// `cond(G_vv)`；奇异时为 null（`role` 也为 null）。
    pub cond_g: Option<f64>,
    /// 一阶有效半径（来自产物级声明）。
    #[serde(default)]
    pub radius: Option<f64>,
    /// 可靠性。
    pub reliability: Reliability,
    /// 状态。
    pub status: RoleStatus,
    /// 解释性备注（为何没有 R、为何降级）。
    #[serde(default)]
    pub note: Option<String>,
    /// 匹配 null（从 datum 原样带过来）。
    #[serde(default)]
    pub null: Option<Value>,
    /// 测量成本。
    pub cost: Cost,
}

/// 声明投影下的数据级标量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DataScalar {
    /// datum id。
    pub data: String,
    /// 投影名。
    pub projection: String,
    /// 卡片标量之和。
    pub value: f64,
    /// 参与求和的卡片数。
    pub n_cards: usize,
}

/// 产物：既可作为输入（`cards` 为空），也可作为输出。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoleArtifact {
    /// schema 标识。
    #[serde(default = "role_schema")]
    pub schema: String,
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 条件数阈值；超过则 `R` 降为 `U`。
    #[serde(default = "default_cond_threshold")]
    pub cond_threshold: f64,
    /// 一阶有效半径（可选，原样写进卡片）。
    #[serde(default)]
    pub linearization_radius: Option<f64>,
    /// 变量组。
    pub variables: Vec<VariableGroup>,
    /// 任务梯度。
    pub tasks: Vec<TaskGradient>,
    /// 数据点。
    pub data: Vec<DataPoint>,
    /// 显式标量投影。
    #[serde(default)]
    pub projection: Option<ScalarProjection>,
    /// 计算出的卡片。
    #[serde(default)]
    pub cards: Vec<RoleCard>,
    /// 缺因子的三元组。
    #[serde(default)]
    pub missing: Vec<MissingTriple>,
    /// 声明投影下的数据级标量（未声明投影时为空）。
    #[serde(default)]
    pub data_scalars: Vec<DataScalar>,
    /// 聚合来源（逐 seed 输入文件）；单次测量为空。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub replicas: Vec<String>,
}

fn role_schema() -> String {
    SCHEMA_ROLE.to_string()
}

fn default_cond_threshold() -> f64 {
    1e8
}
