//! 契约类型：图 / 数值口径 / 空模型声明与三份读数数据模型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum SpectrumError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要特征分解后端。
    NeedsBackend(String),
}

impl SpectrumError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        SpectrumError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        SpectrumError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        SpectrumError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            SpectrumError::Missing(reason)
            | SpectrumError::Undetermined(reason)
            | SpectrumError::NeedsBackend(reason) => reason,
        }
    }
}

/// 一条声明的边。`a -> b`；`directed=true` 时方向是数据事实。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EdgeDecl {
    /// 起点节点 id。
    pub a: String,
    /// 终点节点 id。
    pub b: String,
    /// 权重（必须有限且非负）。
    pub weight: f64,
    /// 是否是有向边。
    #[serde(default)]
    pub directed: bool,
}

/// 声明图。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct GraphDecl {
    /// 节点 id（只用于寻址；换标签不改谱）。
    pub node_ids: Vec<String>,
    /// 边。
    #[serde(default)]
    pub edges: Vec<EdgeDecl>,
    /// 权重单位（组合约定的特征值单位；缺省记 missing）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weight_unit: Option<String>,
}

/// 闭式图族声明（只用于精确核对；内核不认识任何具体图名以外的东西）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FamilyDecl {
    /// `"path"` / `"cycle"` / `"complete"` / `"star"`。
    pub kind: String,
    /// 节点数。
    pub n: usize,
    /// 统一边权。
    pub weight: f64,
}

/// 数值口径（全部由调用方声明，没有默认门限）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NumericsDecl {
    /// 收敛容差。
    pub tol: f64,
    /// 幂迭代上限。
    pub max_iterations: u32,
    /// 平移余量：`alpha = lambda_max * (1 + shift_margin)`。
    pub shift_margin: f64,
}

/// 空模型参照（调用方声明的参考值；内核不自造系综）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullModelDecl {
    /// 参照的 λ₂。
    pub lambda2: f64,
    /// 参照散布（标准差）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sd: Option<f64>,
    /// 显著性倍数 k（声明 `|delta| > k*sd` 为显著）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub k: Option<f64>,
    /// 参照依据。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
}

/// 请求（输入端口 `atlas.spectrum_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SpectrumRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 声明图。
    pub graph: GraphDecl,
    /// 拉普拉斯约定：`"combinatorial"` / `"normalized_sym"`。
    pub laplacian: String,
    /// symmetrization：`declared_undirected` / `sum` / `max` / `mean` / `refuse`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symmetrization: Option<String>,
    /// 闭式图族（可选；声明后走精确核对）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<FamilyDecl>,
    /// 数值口径（无闭式族时必需）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numerics: Option<NumericsDecl>,
    /// 空模型参照（可选；没有就不出显著性结论）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_model: Option<NullModelDecl>,
    /// Cheeger 子集枚举预算（节点数上限）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_search_n: Option<u32>,
    /// 幂迭代随机起点的种子（缺省用度向量作起点）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<u64>,
    /// Cheeger 界种类：`"chung_normalized"` / `"mohar_combinatorial"`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bracket: Option<String>,
}

/// 拉普拉斯读数（`atlas.spectrum_laplacian/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LaplacianReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 约定回显。
    pub convention: String,
    /// 特征值单位。
    pub unit: String,
    /// 节点 id。
    pub node_ids: Vec<String>,
    /// 度向量。
    pub degrees: Vec<f64>,
    /// 总体积。
    pub total_volume: f64,
    /// 连通分量数。
    pub components: usize,
    /// 拉普拉斯矩阵（行主序 flat）。
    pub matrix: Vec<f64>,
    /// 零度节点。
    #[serde(default)]
    pub zero_degree_nodes: Vec<String>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 空模型参照读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullReference {
    /// 参照 λ₂。
    pub lambda2_reference: f64,
    /// 差值 `lambda2 - reference`。
    pub delta: f64,
    /// 显著（`|delta| > k*sd`）；缺 k/sd 时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub significant: Option<bool>,
    /// 依据。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub basis: Option<String>,
}

/// Fiedler 读数（`atlas.spectrum_fiedler/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FiedlerReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 约定回显。
    pub convention: String,
    /// 代数连通度 λ₂。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda2: Option<f64>,
    /// Fiedler 向量（λ₂ 简单时给出）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fiedler: Option<Vec<f64>>,
    /// 符号规约说明。
    #[serde(default)]
    pub fiedler_sign_note: String,
    /// 零特征值重数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub zero_multiplicity: Option<usize>,
    /// 连通分量数。
    pub components: usize,
    /// 估计器：`closed_form` / `power_deflated`。
    pub estimator: String,
    /// 残差 `‖Lx − λ₂x‖`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub residual: Option<f64>,
    /// 迭代次数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub iterations: Option<u32>,
    /// 闭式族回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub family: Option<String>,
    /// 空模型参照。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub null_reference: Option<NullReference>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// Cheeger 读数（`atlas.spectrum_cheeger/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CheegerReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 界种类回显。
    pub bracket_kind: String,
    /// 约定回显。
    pub convention: String,
    /// λ₂。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lambda2: Option<f64>,
    /// 连通率 h。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub h: Option<f64>,
    /// 下界 `h²/2`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower_bound: Option<f64>,
    /// 上界 `2h`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper_bound: Option<f64>,
    /// 双向界是否夹住 λ₂。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub holds: Option<bool>,
    /// 取到 h 的 partition。
    #[serde(default)]
    pub partition: Vec<String>,
    /// 检查的子集数。
    pub subsets_examined: usize,
    /// 是否穷尽。
    pub exhaustive: bool,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
