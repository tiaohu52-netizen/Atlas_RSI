//! 耦合路的数据模型：契约类型、调用方参数与参数校验。
//!
//! 这里只描述输出契约与请求口径，不含选路的组合逻辑；选路在 `route.rs`。
//! 类型由 `route.rs` 再导出，因此 `crate::coupling::route::…` 路径不变。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::coupling::types::{CouplingSolution, SiteSolution, SiteStatus};

/// 路由家族。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RouteFamily {
    /// 单遍流水线：tap 随生成层非递减，大塔前缀只算一次。
    Monotone,
    /// 逐层独立：每层各自取最优 tap，允许 tap 回退。
    Independent,
    /// 不设注入幅度门时的增益上界路（只作对照，不是可执行主路）。
    UnconstrainedGain,
}

/// 一层上的选择结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteLayer {
    /// 小塔生成层。
    pub small_layer: usize,
    /// 选中的大塔 tap；没有可解格点时为 null（该层只能靠改权重）。
    pub big_tap: Option<usize>,
    /// 选中格点的有效绝对增益（nat/token）。
    pub gain: f64,
    /// 捕获率 `gain / d_norm2`。
    pub capture: f64,
    /// 零分布 z 值。
    pub null_z: f64,
    /// 未被桥覆盖的方向份额 `1 − capture`（降维截断下 capture 是下界，
    /// 因此这是**上界**；跨层比较要同时读 `d` 的截断份额）。
    pub residual_share: f64,
    /// 该层没有任何可行格点，只能改权重。
    pub weight_update: bool,
    /// 该层若有被拒格点，给出最接近可执行的那个的读数。
    pub best_rejected: Option<RejectedSite>,
}

/// 一个被拒格点的读数：说明这一层为什么没有交换。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RejectedSite {
    /// 大塔 tap。
    pub big_tap: usize,
    /// 判定。
    pub status: SiteStatus,
    /// 未约束绝对增益。
    pub gain: f64,
    /// 有效绝对增益（路径约束生效时取约束后）。
    pub effective_gain: f64,
    /// 零分布 z 值。
    pub null_z: f64,
    /// 路径约束是否显著生效。
    pub path_binding: bool,
    /// 注入幅度与 residual 的比值。
    pub displacement_ratio: f64,
}

/// 一个交换点。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Exchange {
    /// 小塔层。
    pub small_layer: usize,
    /// 大塔 tap。
    pub big_tap: usize,
    /// 有效绝对增益。
    pub gain: f64,
    /// 捕获率。
    pub capture: f64,
    /// 达到 `gain_rule` 所需秩。
    pub required_rank: usize,
    /// 注入幅度与 residual 的比值。
    pub displacement_ratio: f64,
    /// 注入幅度超过该层 residual RMS（比值 > 1，无量纲参照 1）。
    pub amplitude_risk: bool,
    /// 路径约束后的裕量；无约束时为 null。
    pub path_margin_after: Option<f64>,
}

/// 路的一段（人读用；tower 与层区间都来自测量覆盖）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteSegment {
    /// 段 id。
    pub id: String,
    /// 谁来算：`big` / `small` / `bridge` / `small_weights`。
    pub tower: String,
    /// 起始层（含）。
    pub from: usize,
    /// 结束层（不含）。
    pub to: usize,
    /// 说明。
    pub note: String,
}

/// 一条路。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RoutePlan {
    /// 路 id。
    pub id: String,
    /// 家族。
    pub family: RouteFamily,
    /// 逐层选择（按 `small_layer` 升序，覆盖测量到的全部生成层）。
    pub layers: Vec<RouteLayer>,
    /// 交换点。
    pub exchanges: Vec<Exchange>,
    /// 一阶可省增益之和（nat/token，按层相加；不是训练收益）。
    pub total_gain_linearized: f64,
    /// 有交换的层数。
    pub covered_layers: usize,
    /// 只能改权重的层数。
    pub weight_layers: usize,
    /// 只能改权重的层列表。
    pub weight_update_layers: Vec<usize>,
    /// 覆盖层上的残余份额均值（`1 − capture`，上界）。
    pub residual_share_mean: f64,
    /// 交换点的最大注入幅度比。
    pub max_displacement_ratio: f64,
    /// 是否有交换点注入幅度超过该层 RMS（比值 > 1）。
    pub amplitude_risk: bool,
    /// 大塔前缀深度（最大 tap + 1）；没有交换时为 0。
    pub big_depth_used: usize,
    /// 测量覆盖到的大塔深度（最大 tap + 1）。
    pub big_depth_available: usize,
    /// 前缀占测量深度的比例。
    pub big_prefix_frac: f64,
    /// 小塔层数（测量覆盖）。
    pub small_layers_total: usize,
    /// 段划分。
    pub segments: Vec<RouteSegment>,
}

/// 证书。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum RouteCertificateKind {
    /// 至少一条路上有交换点。
    Feasible,
    /// 没有任何 `solved` 格点：桥路不可行，只能改权重。
    NoSolvedSite,
    /// 有 solved 格点，但全部被显式注入幅度上限挡掉。
    AmplitudeInfeasible,
}

/// 可行性证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RouteCertificate {
    /// 证书类型。
    pub kind: RouteCertificateKind,
    /// 人话结论。
    pub statement: String,
    /// 用于复核的格点（若有）。
    pub witness: Option<(usize, usize)>,
}

/// `atlas.coupling_route/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingRoute {
    /// schema 标识。
    pub schema: String,
    /// run 标识，取输入解所在目录名。
    pub run: String,
    /// 联合模型 id。
    pub model: String,
    /// 语料 id。
    pub corpus: String,
    /// 主目标（来自解）。
    pub objective: String,
    /// 注入幅度上限；null 表示不设门。
    pub displacement_ceiling: Option<f64>,
    /// 因幅度上限被挡掉的 solved 格点数。
    pub excluded_by_amplitude: usize,
    /// 主路。
    pub primary: RoutePlan,
    /// 替代路（含另一家族与不设门的上界路）。
    pub alternatives: Vec<RoutePlan>,
    /// 证书。
    pub certificate: RouteCertificate,
    /// 未测项。
    pub missing_measurements: Vec<String>,
    /// 证据回执。
    pub evidence: Vec<String>,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间。
    pub created_at: String,
}

/// 求解上下文。
pub struct RouteContext<'a> {
    /// run 标识。
    pub run: &'a str,
    /// 创建时间。
    pub created_at: &'a str,
    /// 每族保留的替代路数（含主路）。
    pub keep: usize,
    /// 注入幅度上限（无量纲比）；None 表示不设门。
    pub displacement_ceiling: Option<f64>,
    /// 只允许这些格点（外部实测选出的子集）；None 表示全用可行格点。
    pub only: Option<BTreeSet<(usize, usize)>>,
}

pub(super) struct Lookup<'a> {
    pub(super) eligible: BTreeMap<(usize, usize), &'a SiteSolution>,
    pub(super) all_solved: BTreeMap<(usize, usize), &'a SiteSolution>,
    pub(super) unsolved_best: BTreeMap<usize, &'a SiteSolution>,
    pub(super) excluded: usize,
}

/// 从逐格点解拼路。
/// `atlas.coupling_route_request/1` 的 schema 标识。
pub const SCHEMA_COUPLING_ROUTE_REQUEST: &str = "atlas.coupling_route_request/1";

/// 选路的调用方参数（`atlas.coupling_route_request/1`）。
///
/// 与 CLI 同口径：已解出的耦合解 + run + 保留路数 + 可选幅度上限与格点白名单。
/// `keep` 必须 > 0；`only` 为空表示全用可行格点。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CouplingRouteRequest {
    /// 已解出的耦合解。
    pub solution: CouplingSolution,
    /// run 标识。
    pub run: String,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 每族保留的替代路数（含主路）；> 0。
    pub keep: usize,
    /// 注入幅度上限（无量纲比）；`None` 表示不设门。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub displacement_ceiling: Option<f64>,
    /// 只允许这些格点 `(layer, tap)`；空表示全用可行格点。
    #[serde(default)]
    pub only: Vec<(usize, usize)>,
}

/// 选路参数校验（不含解本身），便于独立锁住口径。
pub fn validate_route_params(
    keep: usize,
    displacement_ceiling: Option<f64>,
) -> Result<(), String> {
    if keep == 0 {
        return Err("每族保留路数必须 > 0".to_string());
    }
    if let Some(ceiling) = displacement_ceiling {
        if !(ceiling > 0.0 && ceiling.is_finite()) {
            return Err("注入幅度上限必须是正的有限数".to_string());
        }
    }
    Ok(())
}

impl CouplingRouteRequest {
    /// 组装内核用的上下文。
    pub fn context(&self) -> Result<RouteContext<'_>, String> {
        validate_route_params(self.keep, self.displacement_ceiling)?;
        Ok(RouteContext {
            run: &self.run,
            created_at: &self.created_at,
            keep: self.keep,
            displacement_ceiling: self.displacement_ceiling,
            only: if self.only.is_empty() {
                None
            } else {
                Some(self.only.iter().copied().collect())
            },
        })
    }
}
