//! 容量约定、负载加权方式与负载统计产物。
//!
//! 容量口径与加权方式都是**调用方声明**的词表项，不按架构名推断、不设默认值；
//! 统计产物带 `dead_experts` 等整值端口，取值后做整值与范围校验。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
/// 容量约定（**必须显式声明，不得默认**）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CapacityConvention {
    /// `C(c) = c·T·k/E`（实数，理论分析主口径）。
    PerExpertReal,
    /// `C(c) = ⌊c·T·k/E⌋`（工程惯例，GShard / Switch）。
    PerExpertFloor,
    /// `C(c) = ⌊c·T·k⌋`（全局共享容量桶）。
    GlobalFloor,
}

impl CapacityConvention {
    /// 解析声明值；未知 ⇒ `None`（调用方据此报 `missing` / `undetermined`）。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "per_expert_real" => Some(Self::PerExpertReal),
            "per_expert_floor" => Some(Self::PerExpertFloor),
            "global_floor" => Some(Self::GlobalFloor),
            _ => None,
        }
    }
}

/// 负载加权方式（**必须显式声明，不得默认**）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum LoadWeighting {
    /// 每个 token 对选中的专家计 1（`L_e = Σ_i 1[e ∈ S_i]`）。
    Count,
    /// 按 gate 概率加权（需要 router 概率，直方图与 `count` 不同）。
    GateWeight,
}

impl LoadWeighting {
    /// 解析声明值。
    pub fn parse(value: &str) -> Option<Self> {
        match value {
            "count" => Some(Self::Count),
            "gate_weight" => Some(Self::GateWeight),
            _ => None,
        }
    }
}

/// 负载统计（`q_e = L_e/(T·k)` 基础上的读数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LoadStats {
    /// 负载占比 `q_e`。
    pub shares: Vec<f64>,
    /// 使用熵 `H = −Σ q_e ln q_e`（nat）。
    pub entropy_nats: f64,
    /// 归一化熵 `H / ln E`。
    pub entropy_norm: f64,
    /// 有效专家数 `exp(H)`。
    pub effective_experts: f64,
    /// 死专家数 `#{e : L_e = 0}`。
    pub dead_experts: u32,
    /// 死专家占比。
    pub dead_fraction: f64,
    /// `CV = sqrt(max(0, E·Σ q_e² − 1))`（与 routestat `load_cv` 同公式）。
    pub load_cv: f64,
    /// 最大占比。
    pub max_share: f64,
    /// 最小占比。
    pub min_share: f64,
}
