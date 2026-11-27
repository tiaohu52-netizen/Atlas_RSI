//! 场景规格（模型空间）。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

// ---------------------------------------------------------------------------
// 场景规格（模型空间）
// ---------------------------------------------------------------------------

/// 三维向量：位置 / 尺寸 / 颜色共用一个形状。
pub type Vec3 = [f64; 3];

/// 场景规格：几何 + 场 + 动效 + 视图 + 挂载物 + 内部。
///
/// 纪律是「几何只能来自声明、强度只能来自剖面」，
/// 所以每个实例 / 连线 / 场都带 provenance —— 「禁止手绘」的机器化形式。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SceneSpec {
    /// 格式版本（`atlas.scene/1`）。
    pub schema: String,
    /// 模型摘要。
    pub model: ModelSpec,
    /// 空间里的实体：模型自己的每一块。
    pub instances: Vec<Instance>,
    /// 连线（残差主干 / MoE 路由 / 注意力流）。
    pub edges: Vec<Edge>,
    /// 场：实测出来的量。
    pub fields: Vec<Field>,
    /// 动效脚本。
    pub timeline: Timeline,
    /// 预设机位。
    pub views: Vec<View>,
    /// 挂到模型上的东西 ⇒ 模型自己的反应（人话 + 口径 + 出处）。
    #[serde(default)]
    pub mounts: Vec<Card>,
    /// 模型自己内部长什么样（逐层表示 / 逐头分工）。
    #[serde(default)]
    pub internals: Vec<Card>,
}

/// 模型摘要：模型自己说的（前端标题栏与几何标尺都用它）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModelSpec {
    /// 模型名。
    pub name: String,
    /// 类别（自由串）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub class: Option<String>,
    /// 参数量。
    pub n_params: u64,
    /// 层数。
    pub n_layers: u64,
    /// 模块数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_modules: Option<u64>,
    /// 词表大小。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vocab: Option<u64>,
    /// 是否 MoE。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub is_moe: Option<bool>,
    /// 专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_experts: Option<u64>,
    /// 权重哈希。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_hash: Option<String>,
    /// 角色计数（角色名 → 个数）。
    #[serde(default)]
    pub role_counts: Map<String, Value>,
    /// 权重 dtype（自由串：不同底座的写法不统一）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dtype: Option<String>,
}

/// 出处：这个量是从哪个字段 / 产物来的。
///
/// 实例、连线、场三处共用一个类型：它们的 provenance 形状一样，
/// 只是实例多一个 role。共用能保证「出处」这件事只有一种写法。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SourceRef {
    /// 来源路径（如 `declaration.structure.layers[0].blocks.attn.params`）。
    pub source: String,
    /// 来源字段名。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub field: Option<String>,
    /// 语义角色（实例用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
}

/// 位置与体积。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Transform {
    /// 位置。
    pub position: Vec3,
    /// 体积（∝ 参数量）。
    pub scale: Vec3,
}

/// 外观。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Style {
    /// 颜色（RGB）。
    pub color: Vec3,
    /// 数据流方向（lateral / recurrent / local / routed …）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flow: Option<String>,
    /// 不透明度 0..1。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opacity: Option<f64>,
}

/// 空间里的一个实体：模型自己的每一块。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Instance {
    /// 唯一 id。
    pub id: String,
    /// 几何种类（slab / spire / cube / branch / splitter / ring / gate / funnel / hub）。
    pub kind: String,
    /// 语义角色（attention-like / mlp-like / moe-expert …）。
    pub role: String,
    /// 层号 = 深度。
    pub layer: u64,
    /// 参数量（体积 ∝ 参数量）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_params: Option<u64>,
    /// 位置与体积。
    pub transform: Transform,
    /// 外观。
    pub style: Style,
    /// 出处：几何量必须能报出来源字段。
    pub provenance: SourceRef,
}

/// 一条连线（残差主干 / MoE 路由 / 注意力流）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Edge {
    /// 唯一 id。
    pub id: String,
    /// 起点实例 id。
    #[serde(rename = "from")]
    pub from_id: String,
    /// 终点实例 id。
    #[serde(rename = "to")]
    pub to_id: String,
    /// 连线种类。
    pub kind: String,
    /// 权重。
    pub weight: f64,
    /// 出处。
    pub provenance: SourceRef,
}

/// 场的形状类别。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum FieldKind {
    /// 逐层矩阵。
    PerLayerMatrix,
    /// 逐层向量。
    PerLayerVector,
    /// 逐模块向量。
    PerModule,
    /// 注意力流（逐 query→key 边）。
    AttnFlow,
    /// 标量。
    Scalar,
    /// 向量。
    Vector,
    /// 矩阵。
    Matrix,
}

/// 场的轴：可以是名字列表，也可以是单个名字。
///
/// 协议里两种都出现过（`["layer"]` 与 `"layer"`），所以两种都得能读。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(untagged)]
pub enum FieldAxis {
    /// 轴名列表。
    Names(Vec<String>),
    /// 单个轴名。
    Single(String),
}

/// 场：实测出来的量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Field {
    /// 唯一 id。
    pub id: String,
    /// 形状类别。
    pub kind: FieldKind,
    /// 轴名列表（或单个名字）。
    pub axis: FieldAxis,
    /// 值本体（内部结构由 kind 决定，协议不约束）。
    pub values: Value,
    /// 标签。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub labels: Option<Vec<Value>>,
    /// 层号列表（逐层场用）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer_ids: Option<Vec<u64>>,
    /// 单位（自由串：场的单位比 bundle 的形式层单位更杂，如 frobenius）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<Map<String, Value>>,
    /// 自由元信息。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<Map<String, Value>>,
    /// 出处。
    pub provenance: SourceRef,
}

/// 动效脚本：一次前向 = 一道波沿深度推进。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Timeline {
    /// 动效模型名（如 `forward_pass`）。
    pub model: String,
    /// 时长（秒）。
    pub duration_s: f64,
    /// 深度方向。
    pub depth: Depth,
    /// 注意力流段（自由 JSON）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub attention: Option<Map<String, Value>>,
    /// 参数段（自由 JSON）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub params: Option<Map<String, Value>>,
}

/// 深度方向：z = 深度 = 层号。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Depth {
    /// 深度轴名（`z`）。
    pub axis: String,
    /// 层数。
    pub n_layers: u64,
    /// 驱动场 id。`None` = 没有实测场 ⇒ 前端降级，不编。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub driver: Option<String>,
}

/// 预设机位：每个都说明「这一眼看到什么」（人话）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct View {
    /// 唯一 id。
    pub id: String,
    /// 标题。
    pub title: String,
    /// 这一眼看到什么（人话，界面直接显示）。
    pub what_it_says: String,
    /// 机位（以方向为主，距离由引擎按模型尺寸算 ⇒ 换模型不用改机位）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<Camera>,
    /// 绑定的实例 / 连线 / 场 id。
    #[serde(default)]
    pub binds: Vec<String>,
}

/// 机位。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Camera {
    /// 视线方向。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dir: Option<Vec<f64>>,
    /// 位置。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pos: Option<Vec3>,
    /// 目标点。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub target: Option<Vec3>,
}

/// 卡片：挂载物与内部剖面共用的「人话 + 口径 + 出处」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Card {
    /// 名称。
    pub name: String,
    /// 种类。
    pub kind: String,
    /// 人话说明。
    pub plain: String,
    /// 数字条目。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numbers: Option<Vec<CardNumber>>,
    /// 曲线。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub series: Option<Vec<CardSeries>>,
    /// 口径。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub caliber: Option<Map<String, Value>>,
    /// 出处（bundle 引用列表）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Vec<String>>,
}

/// 卡片里的一个数字条目（值是字符串，因为带单位、带量级）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CardNumber {
    /// 条目名。
    pub label: String,
    /// 条目值。
    pub value: String,
}

/// 卡片里的一条曲线。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CardSeries {
    /// 曲线标题。
    pub title: String,
    /// 单位。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    /// 数据点。
    pub points: Vec<SeriesPoint>,
}

/// 曲线上的一个点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SeriesPoint {
    /// 点的标签（如层号）。
    pub label: String,
    /// 点的值。
    pub value: f64,
}
