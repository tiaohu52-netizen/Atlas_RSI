//! 版本化数据模型：路由快照、单层度量、整报、跨 run 对比。
//!
//! 新前缀 `atlas.routestat_*`（提交前全仓 grep 命中 0）：
//!
//! | kind | 回答什么 |
//! |---|---|
//! | `routestat_snapshot` | 输入：每次 run 的逐层专家使用（直方图或摘要） |
//! | `routestat_layer` | 单层：熵、有效专家、死专家、CV |
//! | `routestat_report` | 整报：均值、最差层、完整性状态 |
//! | `routestat_compare` | 两次 run 的同层 JS 散度与（声明阈值下的）判定 |
//!
//! `missing` 字段是硬约束：不可计算的量写进 `missing`，绝不补 0、
//! 绝不把「没有直方图」当成「分布均匀」。

use schemars::{schema_for, JsonSchema};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 快照 schema 标识。
pub const SCHEMA_SNAPSHOT: &str = "atlas.routestat_snapshot/1";
/// 单层度量 schema 标识。
pub const SCHEMA_LAYER: &str = "atlas.routestat_layer/1";
/// 整报 schema 标识。
pub const SCHEMA_REPORT: &str = "atlas.routestat_report/1";
/// 跨 run 对比 schema 标识。
pub const SCHEMA_COMPARE: &str = "atlas.routestat_compare/1";

/// 可导出的 kind 名单。
pub const SCHEMA_KINDS: [&str; 4] = [
    "routestat_snapshot",
    "routestat_layer",
    "routestat_report",
    "routestat_compare",
];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 4] = [
    ("routestat_snapshot", SCHEMA_SNAPSHOT),
    ("routestat_layer", SCHEMA_LAYER),
    ("routestat_report", SCHEMA_REPORT),
    ("routestat_compare", SCHEMA_COMPARE),
];

/// 由 `schema` 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    match kind {
        "routestat_snapshot" => serde_json::to_value(schema_for!(RouteSnapshot)).ok(),
        "routestat_layer" => serde_json::to_value(schema_for!(LayerMetrics)).ok(),
        "routestat_report" => serde_json::to_value(schema_for!(RouteReport)).ok(),
        "routestat_compare" => serde_json::to_value(schema_for!(RouteCompare)).ok(),
        _ => None,
    }
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

/// 后端导出的逐层摘要（没有直方图时的降级输入）。
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct RouteUsageSummary {
    /// 归一化使用熵（`H / ln E`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_entropy_norm: Option<f64>,
    /// 使用熵（nat）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_entropy_nats: Option<f64>,
    /// 死专家数（使用量为 0 的专家）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_experts: Option<usize>,
    /// 使用占比最小的专家。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_freq_expert: Option<f64>,
    /// 使用占比最大的专家。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_freq_expert: Option<f64>,
}

/// 一次 run 里的一层输入。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteLayerInput {
    /// 层号。
    pub layer: u32,
    /// 专家数。
    pub n_experts: usize,
    /// 该层处理的 token 数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_tokens: Option<u64>,
    /// 该层的路由分配次数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assignments: Option<u64>,
    /// 专家使用量直方图（未归一化也可，内部归一化）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Vec<f64>>,
    /// 只有摘要时的输入。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<RouteUsageSummary>,
}

/// 一次 run 的快照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteSnapshot {
    /// 契约标识。
    pub schema: String,
    /// 模型或实验对象。
    pub model: String,
    /// run 名（例如 `m1_a4s`）。
    pub run: String,
    /// 逐层输入，按层号排序或乱序均可。
    pub layers: Vec<RouteLayerInput>,
}

impl RouteSnapshot {
    /// 构造快照。
    pub fn new(model: impl Into<String>, run: impl Into<String>, layers: Vec<RouteLayerInput>) -> Self {
        Self {
            schema: SCHEMA_SNAPSHOT.to_string(),
            model: model.into(),
            run: run.into(),
            layers,
        }
    }
}

/// 单层度量的来源。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MetricsSource {
    /// 由完整直方图计算。
    Histogram,
    /// 只由后端摘要降级计算。
    Summary,
    /// 两项都没有，无法计算。
    Absent,
}

/// 单层度量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerMetrics {
    /// 契约标识。
    pub schema: String,
    /// 层号。
    pub layer: u32,
    /// 专家数。
    pub n_experts: usize,
    /// 数据来源。
    pub source: MetricsSource,
    /// 使用熵（nat）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_entropy_nats: Option<f64>,
    /// 归一化使用熵。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage_entropy_norm: Option<f64>,
    /// 有效专家数 `exp(H)`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_experts: Option<f64>,
    /// 死专家数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_experts: Option<usize>,
    /// 死专家占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dead_fraction: Option<f64>,
    /// 负载变异系数。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_cv: Option<f64>,
    /// 最大使用占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_share: Option<f64>,
    /// 最小使用占比。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_share: Option<f64>,
    /// 无法计算的量名（例如 `usage_histogram`、`load_cv`）。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
}

/// 整报完整性。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ReportStatus {
    /// 每层都有熵、有效专家与死专家。
    Complete,
    /// 至少一层缺字段；`missing` 里有清单。
    Partial,
}

/// 整报。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteReport {
    /// 契约标识。
    pub schema: String,
    /// 模型。
    pub model: String,
    /// run 名。
    pub run: String,
    /// 层数。
    pub n_layers: usize,
    /// 逐层度量。
    pub per_layer: Vec<LayerMetrics>,
    /// 有效专家数均值（只对有值的层求平均）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_effective_experts: Option<f64>,
    /// 归一化熵均值（只对有值的层求平均）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_entropy_norm: Option<f64>,
    /// 死专家总数；只有所有层都给出死专家数时才填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_dead_experts: Option<usize>,
    /// 有效专家数最少的层（并列取层号小者）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worst_layer: Option<u32>,
    /// 完整性状态。
    pub status: ReportStatus,
}

/// 单层 JS 散度。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerJs {
    /// 层号。
    pub layer: u32,
    /// JS 散度（nat）。
    pub js: f64,
}

/// 被跳过的层及原因。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SkippedLayer {
    /// 层号。
    pub layer: u32,
    /// 原因（`missing_in_run_a` / `missing_in_run_b` / `no_usage_histogram_in_a` /
    /// `no_usage_histogram_in_b` / `n_experts_mismatch`）。
    pub reason: String,
}

/// 对比判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CompareVerdict {
    /// 声明阈值下未漂移。
    Same,
    /// 声明阈值下漂移。
    Drifted,
    /// 没有可比层或没有声明阈值，拒绝下结论。
    Undetermined,
}

/// 跨 run 对比结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteCompare {
    /// 契约标识。
    pub schema: String,
    /// 左侧 run。
    pub run_a: String,
    /// 右侧 run。
    pub run_b: String,
    /// 可比层数。
    pub comparable_layers: usize,
    /// 被跳过的层。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub skipped_layers: Vec<SkippedLayer>,
    /// 逐层 JS。
    pub per_layer_js: Vec<LayerJs>,
    /// 可比层 JS 均值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mean_js: Option<f64>,
    /// 可比层 JS 最大值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_js: Option<f64>,
    /// 调用方声明的阈值。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threshold: Option<f64>,
    /// 判定。
    pub verdict: CompareVerdict,
    /// 判定依据（人类可读，不替代数字）。
    pub verdict_reason: String,
}

#[cfg(test)]
mod tests;
