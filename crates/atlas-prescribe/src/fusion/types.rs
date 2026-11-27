//! `atlas.fusion.plan/1`：联合模型的训练前结构规划。
//!
//! 这个契约只回答**能从已测投影场推导**的问题：
//! - small 的目标能量里，哪些是现有 LoRA 结构掩码够不到的（欠能）；
//! - big 在同一深度/角色上的任务能量份额（供给）；
//! - 跨模型几何（CKA）允许在哪些深度接桥；
//! - 接桥后结构上最多能多覆盖多少欠能，以及路径方向是否允许直通。
//!
//! 它不预测训练收益，也不替代匹配 null。收益与可辨识性由 [`crate::fitness`] 判定。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 融合规划的 schema 标识。
pub const SCHEMA_FUSION_PLAN: &str = "atlas.fusion.plan/1";

/// 跨模型 CKA 产物的 schema 标识（由测量侧写出）。
pub const SCHEMA_FUSION_CKA: &str = "atlas.fusion.capture/1";

/// `atlas.fusion.capture/1` 的 schema 标识。
pub const SCHEMA_FUSION_THRESHOLDS: &str = "atlas.fusion_thresholds/1";

/// 跨模型几何测量：big tap × small layer 的 CKA。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FusionCka {
    /// schema 标识，必须等于 [`SCHEMA_FUSION_CKA`]。
    pub schema: String,
    /// `cka[big_tap][small_layer] = cos`。
    pub cka: BTreeMap<String, BTreeMap<String, f64>>,
}

impl FusionCka {
    /// 校验 schema 与非空。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_FUSION_CKA {
            return Err(format!(
                "CKA schema 应为 {SCHEMA_FUSION_CKA}，实际 {}",
                self.schema
            ));
        }
        if self.cka.is_empty() {
            return Err("CKA 表为空".to_string());
        }
        for (tap, row) in &self.cka {
            if row.is_empty() {
                return Err(format!("CKA tap {tap} 没有 small layer 读数"));
            }
            for (layer, value) in row {
                if !value.is_finite() || !(-1.0..=1.0).contains(value) {
                    return Err(format!("CKA[{tap}][{layer}]={value} 不在 [-1,1]"));
                }
            }
        }
        Ok(())
    }
}

/// 规划阈值；全部可被 CLI 覆盖。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FusionThresholds {
    /// 可接桥的最低 CKA；低于它只能记为 `needs_probe`。
    pub cka_floor: f64,
    /// 低于该 CKA 直接判 `excluded`，连探针都不值得。
    pub probe_floor: f64,
    /// 供给方向与 A/B 路径的 cos 下限；低于它禁止直通。
    pub path_floor: f64,
    /// 低于该 cos 直接判 `excluded`（方向与理想轨迹相反且幅度大）。
    pub path_veto_floor: f64,
    /// big tap 的最早允许层；0 是 embedding，不携带上下文。
    pub min_tap: i32,
    /// 最多选几座桥。
    pub budget: usize,
    /// 输出候选上限。
    pub top: usize,
    /// 敏感度分析使用的 CKA 门限序列；由调用方显式给出。
    pub sensitivity_floors: Vec<f64>,
}

impl FusionThresholds {
    /// 阈值合法性。
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("cka_floor", self.cka_floor),
            ("probe_floor", self.probe_floor),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} 必须在 [0,1]，实际 {value}"));
            }
        }
        if !(-1.0..=0.0).contains(&self.path_floor) {
            return Err(format!(
                "path_floor 必须在 [-1,0]，实际 {}",
                self.path_floor
            ));
        }
        if !(-1.0..=0.0).contains(&self.path_veto_floor) {
            return Err(format!(
                "path_veto_floor 必须在 [-1,0]，实际 {}",
                self.path_veto_floor
            ));
        }
        if self.path_veto_floor > self.path_floor {
            return Err("path_veto_floor 必须不高于 path_floor".to_string());
        }
        if self.cka_floor < self.probe_floor {
            return Err("cka_floor 不能低于 probe_floor".to_string());
        }
        if self.min_tap < 1 {
            return Err("min_tap 必须 >= 1（tap 0 是 embedding）".to_string());
        }
        if self.budget == 0 {
            return Err("budget 必须 >= 1".to_string());
        }
        if self.sensitivity_floors.is_empty() {
            return Err("sensitivity_floors 不能为空".to_string());
        }
        for floor in &self.sensitivity_floors {
            if !floor.is_finite() || !(0.0..=1.0).contains(floor) {
                return Err(format!("sensitivity_floors 必须在 [0,1]，实际 {floor}"));
            }
        }
        Ok(())
    }
}

/// 规划写入的阈值快照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FusionAssumptions {
    /// 可接桥的最低 CKA。
    pub cka_floor: f64,
    /// 低于该 CKA 直接排除。
    pub probe_floor: f64,
    /// 路径方向下限。
    pub path_floor: f64,
    /// 路径方向否决线。
    pub path_veto_floor: f64,
    /// big tap 最早允许层。
    pub min_tap: i32,
    /// 桥预算。
    pub budget: usize,
    /// 供给份额的累计口径：`layers_0_to_tap`。
    pub supply_basis: String,
    /// 覆盖口径：`downstream_unreachable_target`。
    pub reach_basis: String,
}

/// 单个模型的场摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FusionModel {
    /// 模型 spec。
    pub id: String,
    /// 层数（不含 embed）。
    pub n_layers: i32,
    /// 目标能量总量。
    pub target_energy_total: f64,
    /// LoRA 结构掩码覆盖的能量占比。
    pub lora_reach_frac: f64,
    /// LoRA 够不到的能量占比。
    pub deficit_frac: f64,
}

/// 逐 (层, 角色) 的区域读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegionCell {
    /// 层；embed 为 -1。
    pub layer: i32,
    /// 角色。
    pub role: String,
    /// 目标能量（绝对值）。
    pub target_energy: f64,
    /// 目标能量占该模型总量的比例。
    pub target_share: f64,
    /// 响应能量占该模型总量的比例。
    pub response_share: f64,
    /// LoRA 结构掩码覆盖的目标能量比例。
    pub reach_lora: f64,
    /// LoRA 够不到的目标能量（绝对值）。
    pub deficit_energy: f64,
    /// 欠能占该模型总量的比例。
    pub deficit_share: f64,
    /// 响应与 A/B 路径的能量加权 cos；未测为 null。
    pub path_cos: Option<f64>,
    /// 是否被选中的桥在结构上覆盖（仅层 >= 桥位、且角色不可被 LoRA 覆盖的格子）。
    pub bridge_covered: bool,
}

/// 桥位引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SiteRef {
    /// small 注入层。
    pub small_layer: i32,
    /// big 读取 tap。
    pub big_tap: i32,
    /// 该配对的 CKA。
    pub cka: f64,
    /// 判定状态。
    pub status: CandidateStatus,
    /// 结构上最多能多覆盖的欠能占比。
    pub marginal_reach_frac: f64,
}

/// 候选状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CandidateStatus {
    /// 几何与路径都过门。
    Eligible,
    /// 结构上可行，但缺测量或路径需要翻转/非线性接口。
    NeedsProbe,
    /// 几何或路径明确不允许。
    Excluded,
}

/// 接口函数类建议；只由结构条件推导，不含训练收益。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum InterfaceClass {
    /// 门控残差即可：覆盖欠能只落在可被 LoRA 覆盖的角色上，且路径不反。
    GatedResidual,
    /// 因果 cross-attention：欠能落在 SSM/embed 等状态介导的角色上。
    CausalCrossAttention,
    /// 角色条件 cross-attention：多个角色/方向冲突，需要按 token 与角色选择。
    RoleConditionedCrossAttention,
}

/// 单座桥的结构候选。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BridgeCandidate {
    /// small 注入层。
    pub small_layer: i32,
    /// big 读取 tap。
    pub big_tap: i32,
    /// 该配对的 CKA。
    pub cka: f64,
    /// 该桥位自身的欠能覆盖（同层、按供给与 CKA 折算）。
    pub matched_deficit_share: f64,
    /// 下游不可达欠能占比（不加几何折扣）。
    pub downstream_deficit_share: f64,
    /// 相对 LoRA-only 的结构增量。
    pub marginal_reach_frac: f64,
    /// LoRA ∪ 桥 的结构上限。
    pub union_reach_frac: f64,
    /// 按供给份额与 CKA 折算的期望覆盖。
    pub weighted_reach_frac: f64,
    /// 覆盖欠能的角色构成（占总目标能量）。
    pub role_share: BTreeMap<String, f64>,
    /// big tap 的累计角色供给份额。
    pub supply_share: BTreeMap<String, f64>,
    /// big 累计响应与路径的 cos。
    pub supply_path_cos: Option<f64>,
    /// 接口函数类建议。
    pub interface: InterfaceClass,
    /// 判定状态。
    pub status: CandidateStatus,
    /// 理由。
    pub reasons: Vec<String>,
}

/// 选中桥。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SelectedBridge {
    /// small 注入层。
    pub small_layer: i32,
    /// big 读取 tap。
    pub big_tap: i32,
    /// CKA。
    pub cka: f64,
    /// 该步新增的覆盖（占总目标能量）。
    pub newly_covered_share: f64,
    /// 该步后的结构上限。
    pub union_reach_frac: f64,
    /// 该步后的期望覆盖。
    pub weighted_reach_frac: f64,
    /// 覆盖的角色构成。
    pub role_share: BTreeMap<String, f64>,
    /// 接口函数类。
    pub interface: InterfaceClass,
    /// big 累计路径 cos。
    pub supply_path_cos: Option<f64>,
}

/// 可能性汇总。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Possibility {
    /// LoRA-only 达到的覆盖。
    pub lora_reach_frac: f64,
    /// 不可达欠能总量占比。
    pub deficit_frac: f64,
    /// 欠能的角色构成。
    pub deficit_by_role: BTreeMap<String, f64>,
    /// 结构上可达的最大覆盖（含 needs_probe）。
    pub max_structural_reach_frac: Option<f64>,
    /// 最大结构覆盖对应的桥位。
    pub max_structural_site: Option<SiteRef>,
    /// 所有门都过的最大覆盖。
    pub gate_pass_reach_frac: Option<f64>,
    /// 门内最优桥位。
    pub gate_pass_site: Option<SiteRef>,
    /// 仅缺路径/几何确认的最大覆盖。
    pub conditional_reach_frac: Option<f64>,
    /// 条件最优桥位。
    pub conditional_site: Option<SiteRef>,
}

/// CKA 门限敏感度的一行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SensitivityRow {
    /// 该行使用的 CKA 下限。
    pub cka_floor: f64,
    /// 过线的桥位数。
    pub n_candidates: usize,
    /// 该门限下最大结构覆盖对应的桥位。
    pub best_site: Option<SiteRef>,
    /// 最大结构覆盖。
    pub union_reach_frac: Option<f64>,
}

/// `atlas.fusion.plan/1` 顶层产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FusionPlan {
    /// schema 标识。
    pub schema: String,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// small 模型摘要。
    pub small: FusionModel,
    /// big 模型摘要。
    pub big: FusionModel,
    /// 语料 id。
    pub corpus: String,
    /// 阈值快照。
    pub assumptions: FusionAssumptions,
    /// 逐区域读数。
    pub regions: Vec<RegionCell>,
    /// 可能性边界。
    pub possibility: Possibility,
    /// CKA 门限敏感度。
    pub sensitivity: Vec<SensitivityRow>,
    /// 结构候选（按状态与覆盖排序）。
    pub candidates: Vec<BridgeCandidate>,
    /// 预算内选中的桥。
    pub selected: Vec<SelectedBridge>,
    /// 还缺的测量。
    pub missing_measurements: Vec<String>,
    /// 人话理由。
    pub why: Vec<String>,
}
