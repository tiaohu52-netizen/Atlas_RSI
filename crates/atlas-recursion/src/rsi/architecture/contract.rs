use atlas_foundry::{Architecture, TruthRow};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::topology_meta::TopologyMeta;

/// 拓扑真实报告契约 id。
pub const SCHEMA_TOPOLOGY_REAL: &str = "atlas.topology_real/1";
/// Typed port for the existing TopologyRealRequest payload.
pub const SCHEMA_TOPOLOGY_REAL_REQUEST: &str = "atlas.topology_real_request/1";

/// 参数模式：虚构种植（永远不是真实权重）。
pub const PARAMS_FICTIONAL: &str = "fictional_planted";

/// 参数模式：结构来自**真实容器张量形状的观测**（`--weights` 路径）——总量/专家数是真实读数，
/// 但种植权重值仍虚构。如实区分来源，不把真实观测冒充成虚构种植（§4.4 不折叠来源）。
pub const PARAMS_REAL_OBSERVED: &str = "real_structure_observed";

/// loss 相关性：无（Atlas 测结构非性能）。
pub const LOSS_RELEVANCE_NONE: &str = "none";

/// 种植内存界：单张量元素数超过此值则跳过种植（结构读数不受影响）。
/// 真实大模型 layer-0 权重可达上亿元素，全量种植本地不可行；结构读数才是架构研究的主值。
pub const MAX_PLANT_ENTRIES: usize = 1_000_000;

/// 拓扑真实导入请求：HF 风格 config（只读架构元数据，不读权重 payload）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyRealRequest {
    /// 拓扑来源标识（模型名 / config 路径 / 摘要）。
    pub source: String,
    /// HF config 字段（hidden_size / num_attention_heads / …）。
    pub config: Map<String, Value>,
    /// 虚构参数种植种子。
    pub seed: u64,
    /// 每元素存储字节（缺省 2 = BF16）。
    #[serde(default = "default_bytes")]
    pub bytes_per_element: u64,
}

fn default_bytes() -> u64 {
    2
}

/// 一条架构结构读数：闭式精确值 + 公式来源。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArchReadout {
    /// 量名。
    pub quantity: String,
    /// 闭式值（从拓扑整数精确算出）。
    pub value: f64,
    /// 闭式公式（人话）。
    pub formula: String,
}

/// 一个种植权重张量：形状 + 构造真值 + 数据摘要（不存全量数据）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PlantedWeight {
    /// HF 张量名。
    pub name: String,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// `mean_abs` 构造真值（行幅度均值）。
    pub mean_abs_truth: f64,
    /// 种植数据摘要。
    pub data_digest: String,
}

/// 拓扑真实证书：界定哪些轴真实、哪些虚构、哪些声明有效。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyRealCertificate {
    /// 契约 id。
    pub schema: String,
    /// 拓扑来源。
    pub topology_source: String,
    /// 拓扑摘要（架构 + 元数据）。
    pub topology_digest: String,
    /// 参数模式：[`PARAMS_FICTIONAL`]（config 拓扑 + 虚构种植）或
    /// [`PARAMS_REAL_OBSERVED`]（`--weights`：结构总量来自真实容器形状观测，权重值仍虚构）。
    pub params_mode: String,
    /// 取自真实的架构轴。
    pub real_axes: Vec<String>,
    /// 虚构的轴。
    pub fictional_axes: Vec<String>,
    /// 有效声明范围。
    pub valid_claims: Vec<String>,
    /// 排除的声明（越界即缺陷）。
    pub excluded_claims: Vec<String>,
    /// loss 相关性（恒 [`LOSS_RELEVANCE_NONE`]）。
    pub loss_relevance: String,
}

/// 一份可复算的拓扑真实报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TopologyReal {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: TopologyRealRequest,
    /// 导入的架构拓扑（model_spec）。
    pub architecture: Architecture,
    /// 拓扑派生元数据。
    pub meta: TopologyMeta,
    /// 架构结构读数（闭式）。
    pub readouts: Vec<ArchReadout>,
    /// 种植权重（layer-0 注意力 / MLP；embedding 不取）。
    pub planted_weights: Vec<PlantedWeight>,
    /// 构造真值行。
    pub truth_rows: Vec<TruthRow>,
    /// 种植披露：layer-0 张量总数 / 实际种植数 / 内存界（大张量跳过，结构读数不受影响）。
    pub planting_note: String,
    /// 拓扑真实证书。
    pub certificate: TopologyRealCertificate,
    /// 未确定量（缺事实/缺后端/数学不可识别）：混合线性架构的 total_params 等在此列出，
    /// 不补 0、不猜测（Atlas 三态纪律）。空 = 全部结构读数已闭式确定。
    #[serde(default)]
    pub undetermined: Vec<String>,
    /// 报告摘要。
    pub topology_real_digest: String,
}
