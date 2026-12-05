//! `atlas.coupling_problem/1` 与 `atlas.coupling_solution/1` 的契约。
//!
//! 输入是一次联合骨架测量的**充分统计量**（降维后的协方差与置换零分布），
//! 输出是逐格点解出的线性连接算子读数。契约里没有候选表、没有位置白名单：
//! `sites` 是测量覆盖的求解域，不是待搜索的候选集合。
//!

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 输入契约的 schema 标识。
pub const SCHEMA_COUPLING_PROBLEM: &str = "atlas.coupling_problem/1";

/// 输出契约的 schema 标识。
pub const SCHEMA_COUPLING_SOLUTION: &str = "atlas.coupling_solution/1";

/// 联合对象引用。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingModel {
    /// 联合模型 id，例如 `joint:small+big`。
    pub id: String,
    /// 小塔 spec。
    pub small: String,
    /// 大塔 spec。
    pub big: String,
    /// 测量骨架；必须显式写出（`zero_bridge` = 门控恒 0、bridge 恒等）。
    pub skeleton: String,
    /// 小塔 hidden 维数；用于把位移换算成逐元素 RMS。
    pub small_hidden: usize,
    /// 大塔 hidden 维数。
    pub big_hidden: usize,
}

/// 语料引用与测量规模。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingCorpus {
    /// 语料 id 或路径。
    pub id: String,
    /// `train` / `holdout`。
    pub split: String,
    /// 参与统计的位置数（全部 batch 之和）。
    pub positions: usize,
    /// 每条序列长度。
    pub seq_len: usize,
    /// batch 数。
    pub batches: usize,
}

/// 一个方向目标（objective）或诊断方向。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DirectionSpec {
    /// 稳定 id，例如 `target` / `response`。
    pub id: String,
    /// 人读说明。
    pub label: String,
    /// `objective`（参与求解）或 `diagnostic`（只报读数）。
    pub role: String,
}

/// 一个约束方向。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConstraintSpec {
    /// 稳定 id，例如 `path`。
    pub id: String,
    /// 人读说明。
    pub label: String,
    /// 约束方向；目前只支持 `nonnegative`（`E[pᵀWb] ≥ 0`）。
    pub sense: String,
}

/// 特征块定义；块是「同一个 W 作用的输入坐标集合」。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BlockSpec {
    /// 稳定 id，例如 `same`。
    pub id: String,
    /// 相对位置的滞后；`[0]` 表示只看同位置。
    pub lags: Vec<i32>,
    /// 人读说明。
    pub description: String,
}

/// 岭参数；用相对量，避免把尺度写死。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RidgeSpec {
    /// `λ = lambda_rel · tr(cov_bb)/dim_b`；必须为正。
    pub lambda_rel: f64,
}

/// 秩预算与秩规则。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RankSpec {
    /// 允许的算子秩（预算）。
    pub budget: usize,
    /// 定义 `required_rank` 的累计增益份额；必须落在 (0,1]。
    pub gain_rule: f64,
}

/// 置换零分布的规模。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NullSpec {
    /// 置换次数；必须 ≥ 1。
    pub permutations: usize,
    /// 随机种子；落盘以便复算。
    pub seed: u64,
}

/// 主目标的逐格点统计量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ObjectiveStats {
    /// 方向 id，必须出现在 [`CouplingProblem::objectives`] 里。
    pub id: String,
    /// `cov_bd = E[a cᵀ]`，`dim_b × dim_g`。
    pub cov_bd: Vec<Vec<f64>>,
    /// `E‖d‖²`。
    pub d_norm2: f64,
    /// 降维基保留的 `d` 能量份额。
    pub d_energy_frac: f64,
    /// 测量侧用同一泛函算出的未置换增益；求解侧会重算并核对。
    pub gain_measured: f64,
    /// 置换零分布下的增益样本。
    pub null_gain: Vec<f64>,
}

/// 约束方向的逐格点统计量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConstraintStats {
    /// 约束 id，必须出现在 [`CouplingProblem::constraints`] 里。
    pub id: String,
    /// `cov_bp = E[a c_pᵀ]`，`dim_b × dim_g`。
    pub cov_bp: Vec<Vec<f64>>,
    /// `E‖p‖²`。
    pub p_norm2: f64,
    /// 降维基保留的 `p` 能量份额。
    pub p_energy_frac: f64,
    /// 置换零分布下的路径裕量样本。
    pub null_margin: Vec<f64>,
}

/// 一个特征块在一个格点上的统计量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SiteBlock {
    /// 特征块 id。
    pub block: String,
    /// `b` 侧降维维数。
    pub dim_b: usize,
    /// `d/p` 侧降维维数。
    pub dim_g: usize,
    /// `b` 的逐元素 RMS。
    pub b_rms: f64,
    /// 该层 hidden 的逐元素 RMS。
    pub h_rms: f64,
    /// `b` 的降维能量份额。
    pub b_energy_frac: f64,
    /// `cov_bb = E[a aᵀ]`，`dim_b × dim_b`。
    pub cov_bb: Vec<Vec<f64>>,
    /// 目标方向统计量。
    pub objectives: Vec<ObjectiveStats>,
    /// 约束方向统计量。
    pub constraints: Vec<ConstraintStats>,
    /// 参与统计的位置数。
    pub positions: usize,
}

/// 一个求解格点 `(small_layer, big_tap)`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SiteProblem {
    /// 小塔注入层。
    pub small_layer: usize,
    /// 大塔读取 tap。
    pub big_tap: usize,
    /// 特征块统计量。
    pub blocks: Vec<SiteBlock>,
}

/// `atlas.coupling_problem/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingProblem {
    /// schema 标识。
    pub schema: String,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 联合对象。
    pub model: CouplingModel,
    /// 语料与规模。
    pub corpus: CouplingCorpus,
    /// 方向表。
    pub objectives: Vec<DirectionSpec>,
    /// 约束表。
    pub constraints: Vec<ConstraintSpec>,
    /// 特征块表。
    pub blocks: Vec<BlockSpec>,
    /// 岭参数。
    pub ridge: RidgeSpec,
    /// 秩预算与秩规则。
    pub rank: RankSpec,
    /// 置换零分布。
    pub null: NullSpec,
    /// 求解域。
    pub sites: Vec<SiteProblem>,
}

/// 逐格点判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SiteStatus {
    /// 增益超出置换零分布，且路径约束（若生效）后仍可辨识，秩预算内仍可辨识。
    Solved,
    /// 有增益，但只在违反路径约束时存在。
    PathConflict,
    /// 有增益，但秩预算内达不到零分布之外。
    RankLimited,
    /// 增益落在置换零分布内。
    NotIdentifiable,
}

/// 路径约束读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PathReport {
    /// 约束 id。
    pub constraint: String,
    /// 未约束算子的裕量 `E[pᵀW*b]`。
    pub margin: f64,
    /// 置换零分布的 5% 分位；裕量低于它才算显著冲突。
    pub null_margin_q05: f64,
    /// 约束是否显著生效（`margin < null_margin_q05` 且为负）。
    pub binding: bool,
    /// 路径方向是否在 b 可达子空间内；不可控时约束无法用线性桥满足。
    pub controllable: bool,
    /// 约束后的裕量（投影后为 0；不可控时保持原值）。
    pub margin_after: f64,
    /// 约束后的绝对增益。
    pub gain_after: f64,
    /// 约束后的捕获率。
    pub capture_after: f64,
    /// 约束后算子的相对位移。
    pub displacement_ratio_after: f64,
    /// 满足约束损失的绝对增益。
    pub cost_of_feasibility: f64,
}

/// 一个格点的解。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SiteSolution {
    /// 小塔注入层。
    pub small_layer: usize,
    /// 大塔读取 tap。
    pub big_tap: usize,
    /// 特征块。
    pub block: String,
    /// 未约束绝对增益（nat/token）。
    pub gain: f64,
    /// 捕获率 `gain / d_norm2`。
    pub capture: f64,
    /// 置换零分布的均值。
    pub null_gain_mean: f64,
    /// 置换零分布的 5% 分位。
    pub null_gain_q95: f64,
    /// 置换零分布的标准差。
    pub null_gain_sd: f64,
    /// `(gain − mean) / sd`。
    pub null_z: f64,
    /// 零分布 5% 分位折算的捕获率。
    pub capture_null_q95: f64,
    /// 白化算子的前若干奇异值。
    pub spectrum: Vec<f64>,
    /// 对应奇异值的增益份额。
    pub spectrum_gain_share: Vec<f64>,
    /// 秩预算内的捕获率。
    pub capture_at_budget: f64,
    /// 达到 `gain_rule` 所需的最小秩；增益为 0 时为 0。
    pub required_rank: usize,
    /// `sqrt(E‖W*b‖²/dim_s) / h_rms`。
    pub displacement_ratio: f64,
    /// `‖W*‖_F`。
    pub map_fro: f64,
    /// 约束读数；没有约束时为 null。
    pub path: Option<PathReport>,
    /// 其他目标方向的捕获率。
    pub objective_capture: BTreeMap<String, f64>,
    /// 有效绝对增益（约束生效时取约束后）。
    pub effective_gain: f64,
    /// 有效增益在秩预算内的份额（绝对量）。
    pub effective_gain_at_budget: f64,
    /// 判定。
    pub status: SiteStatus,
}

/// 格点键。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct SiteKey {
    /// 小塔注入层。
    pub small_layer: usize,
    /// 大塔读取 tap。
    pub big_tap: usize,
    /// 特征块。
    pub block: String,
}

/// 逐层剖面的一行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LayerProfile {
    /// 小塔层。
    pub small_layer: usize,
    /// 该层所有 tap/块里的最大有效绝对增益。
    pub best_gain: f64,
    /// 对应的 tap。
    pub best_big_tap: usize,
    /// 对应的捕获率。
    pub best_capture: f64,
}

/// 逐 tap 剖面的一行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TapProfile {
    /// 大塔 tap。
    pub big_tap: usize,
    /// 该 tap 所有层/块里的最大有效绝对增益。
    pub best_gain: f64,
    /// 对应的层。
    pub best_small_layer: usize,
    /// 对应的捕获率。
    pub best_capture: f64,
}

/// 区域剖面：求解域上的极值位置，不是候选表。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RegionProfile {
    /// 最优层。
    pub best_small_layer: Option<usize>,
    /// 最优 tap。
    pub best_big_tap: Option<usize>,
    /// 逐层最大增益。
    pub layers: Vec<LayerProfile>,
    /// 逐 tap 最大增益。
    pub taps: Vec<TapProfile>,
}

/// 证书类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CertificateKind {
    /// 至少一个格点可解。
    Feasible,
    /// 所有有增益的格点都只在违反路径约束时成立。
    PathConflictAll,
    /// 所有有增益的格点都受秩预算限制。
    RankLimitedAll,
    /// 所有格点的增益都落在置换零分布内。
    NotIdentifiable,
    /// 没有格点。
    NoSites,
}

/// 可行性证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Certificate {
    /// 证书类型。
    pub kind: CertificateKind,
    /// 人话结论。
    pub statement: String,
    /// 可复核的最大增益格点。
    pub witness: Option<SiteKey>,
    /// 格点总数。
    pub n_sites: usize,
    /// 增益超出零分布的格点数。
    pub n_identifiable: usize,
    /// 判定为可解的格点数。
    pub n_solved: usize,
}

/// 求解假设快照。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingAssumptions {
    /// 主目标 id。
    pub objective: String,
    /// 参与求解的目标数。
    pub n_objectives: usize,
    /// `λ = lambda_rel · tr(cov_bb)/dim_b` 的系数。
    pub lambda_rel: f64,
    /// 秩预算。
    pub rank_budget: usize,
    /// 秩规则份额。
    pub gain_rule: f64,
    /// 置换次数。
    pub null_permutations: usize,
    /// 置换种子。
    pub null_seed: u64,
    /// 契约口径。
    pub basis: String,
}

/// `atlas.coupling_solution/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingSolution {
    /// schema 标识。
    pub schema: String,
    /// run 标识（通常取输入目录名）。
    pub run: String,
    /// 联合模型 id。
    pub model: String,
    /// 语料 id。
    pub corpus: String,
    /// 测量骨架。
    pub skeleton: String,
    /// 假设快照。
    pub assumptions: CouplingAssumptions,
    /// 逐格点解，按有效增益降序。
    pub sites: Vec<SiteSolution>,
    /// 最优格点；没有可解格点时为 null。
    pub best: Option<SiteSolution>,
    /// 区域剖面。
    pub region: RegionProfile,
    /// 可行性证书。
    pub certificate: Certificate,
    /// 还缺什么测量。
    pub missing_measurements: Vec<String>,
    /// 证据回执。
    pub evidence: Vec<String>,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}

fn matrix_shape(rows: &[Vec<f64>]) -> Option<(usize, usize)> {
    let cols = rows.first()?.len();
    if rows.iter().any(|row| row.len() != cols) {
        return None;
    }
    Some((rows.len(), cols))
}

fn finite(rows: &[Vec<f64>]) -> bool {
    rows.iter().all(|row| row.iter().all(|v| v.is_finite()))
}

impl SiteBlock {
    /// 校验维度、有限性与 id 覆盖。
    fn validate(
        &self,
        objectives: &[String],
        constraints: &[String],
        blocks: &[String],
        null_permutations: usize,
    ) -> Result<(), String> {
        if !blocks.iter().any(|id| id == &self.block) {
            return Err(format!("block {:?} 不在 blocks 表里", self.block));
        }
        if self.dim_b == 0 || self.dim_g == 0 {
            return Err(format!("block {:?} 的维度不能为 0", self.block));
        }
        match matrix_shape(&self.cov_bb) {
            Some((r, c)) if r == self.dim_b && c == self.dim_b => {}
            other => {
                return Err(format!(
                    "block {:?} 的 cov_bb 形状 {:?} 与 dim_b={} 不一致",
                    self.block, other, self.dim_b
                ))
            }
        }
        if !finite(&self.cov_bb) {
            return Err(format!("block {:?} 的 cov_bb 含非有限值", self.block));
        }
        for item in &self.objectives {
            if !objectives.iter().any(|id| id == &item.id) {
                return Err(format!("目标 {:?} 不在 objectives 表里", item.id));
            }
            match matrix_shape(&item.cov_bd) {
                Some((r, c)) if r == self.dim_b && c == self.dim_g => {}
                other => {
                    return Err(format!(
                        "目标 {:?} 的 cov_bd 形状 {:?} 应为 [{},{}]",
                        item.id, other, self.dim_b, self.dim_g
                    ))
                }
            }
            if !finite(&item.cov_bd) || !item.d_norm2.is_finite() || item.d_norm2 < 0.0 {
                return Err(format!("目标 {:?} 的统计量非法", item.id));
            }
            if !(0.0..=1.0 + 1e-9).contains(&item.d_energy_frac) {
                return Err(format!(
                    "目标 {:?} 的 d_energy_frac={} 不在 [0,1]",
                    item.id, item.d_energy_frac
                ));
            }
            if item.null_gain.is_empty() || !item.null_gain.iter().all(|v| v.is_finite()) {
                return Err(format!("目标 {:?} 的 null_gain 为空或含非有限值", item.id));
            }
            if item.null_gain.len() != null_permutations {
                return Err(format!(
                    "目标 {:?} 的 null_gain 长度 {} 与 null.permutations={} 不一致",
                    item.id,
                    item.null_gain.len(),
                    null_permutations
                ));
            }
        }
        for item in &self.constraints {
            if !constraints.iter().any(|id| id == &item.id) {
                return Err(format!("约束 {:?} 不在 constraints 表里", item.id));
            }
            match matrix_shape(&item.cov_bp) {
                Some((r, c)) if r == self.dim_b && c == self.dim_g => {}
                other => {
                    return Err(format!(
                        "约束 {:?} 的 cov_bp 形状 {:?} 应为 [{},{}]",
                        item.id, other, self.dim_b, self.dim_g
                    ))
                }
            }
            if !finite(&item.cov_bp) || !item.p_norm2.is_finite() || item.p_norm2 < 0.0 {
                return Err(format!("约束 {:?} 的统计量非法", item.id));
            }
            if item.null_margin.is_empty() || !item.null_margin.iter().all(|v| v.is_finite()) {
                return Err(format!(
                    "约束 {:?} 的 null_margin 为空或含非有限值",
                    item.id
                ));
            }
            if item.null_margin.len() != null_permutations {
                return Err(format!(
                    "约束 {:?} 的 null_margin 长度 {} 与 null.permutations={} 不一致",
                    item.id,
                    item.null_margin.len(),
                    null_permutations
                ));
            }
        }
        Ok(())
    }
}

impl CouplingProblem {
    /// 校验契约；不读模型、不做求解。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_COUPLING_PROBLEM {
            return Err(format!(
                "schema 应为 {SCHEMA_COUPLING_PROBLEM}，实际 {}",
                self.schema
            ));
        }
        if self.model.id.trim().is_empty()
            || self.model.small.trim().is_empty()
            || self.model.big.trim().is_empty()
        {
            return Err("model 的 id/small/big 不能为空".to_string());
        }
        if self.model.skeleton.trim().is_empty() {
            return Err("model.skeleton 必须显式声明测量骨架".to_string());
        }
        if self.model.small_hidden == 0 || self.model.big_hidden == 0 {
            return Err("model 的 hidden 维数必须为正".to_string());
        }
        if self.corpus.id.trim().is_empty() {
            return Err("corpus.id 不能为空".to_string());
        }
        if !matches!(self.corpus.split.as_str(), "train" | "holdout") {
            return Err(format!(
                "corpus.split 只能是 train / holdout，实际 {:?}",
                self.corpus.split
            ));
        }
        if self.objectives.is_empty() {
            return Err("objectives 不能为空".to_string());
        }
        let mut seen = std::collections::BTreeSet::new();
        for item in &self.objectives {
            if !seen.insert(item.id.as_str()) {
                return Err(format!("objectives 有重复 id {:?}", item.id));
            }
            if !matches!(item.role.as_str(), "objective" | "diagnostic") {
                return Err(format!(
                    "方向 {:?} 的 role 只能是 objective / diagnostic，实际 {:?}",
                    item.id, item.role
                ));
            }
        }
        if !self.objectives.iter().any(|item| item.role == "objective") {
            return Err("objectives 里至少要有一个人 role=objective".to_string());
        }
        for item in &self.constraints {
            if item.sense != "nonnegative" {
                return Err(format!(
                    "约束 {:?} 的 sense 目前只支持 nonnegative，实际 {:?}",
                    item.id, item.sense
                ));
            }
        }
        if self.blocks.is_empty() {
            return Err("blocks 不能为空".to_string());
        }
        let mut block_ids = std::collections::BTreeSet::new();
        for item in &self.blocks {
            if !block_ids.insert(item.id.as_str()) {
                return Err(format!("blocks 有重复 id {:?}", item.id));
            }
        }
        if !(self.ridge.lambda_rel.is_finite() && self.ridge.lambda_rel > 0.0) {
            return Err(format!(
                "ridge.lambda_rel 必须为有限正数，实际 {}",
                self.ridge.lambda_rel
            ));
        }
        if self.rank.budget == 0 {
            return Err("rank.budget 必须 ≥ 1".to_string());
        }
        if !(self.rank.gain_rule.is_finite()
            && self.rank.gain_rule > 0.0
            && self.rank.gain_rule <= 1.0)
        {
            return Err(format!(
                "rank.gain_rule 必须在 (0,1]，实际 {}",
                self.rank.gain_rule
            ));
        }
        if self.null.permutations == 0 {
            return Err("null.permutations 必须 ≥ 1".to_string());
        }
        if self.sites.is_empty() {
            return Err("sites 为空：没有求解域".to_string());
        }
        let objective_ids: Vec<String> = self.objectives.iter().map(|i| i.id.clone()).collect();
        let constraint_ids: Vec<String> = self.constraints.iter().map(|i| i.id.clone()).collect();
        let block_ids: Vec<String> = self.blocks.iter().map(|i| i.id.clone()).collect();
        let mut keys = std::collections::BTreeSet::new();
        for site in &self.sites {
            if !keys.insert((site.small_layer, site.big_tap)) {
                return Err(format!("格点 ({},{}) 重复", site.small_layer, site.big_tap));
            }
            if site.blocks.is_empty() {
                return Err(format!(
                    "格点 ({},{}) 没有特征块",
                    site.small_layer, site.big_tap
                ));
            }
            let mut seen_blocks = std::collections::BTreeSet::new();
            for block in &site.blocks {
                if !seen_blocks.insert(block.block.as_str()) {
                    return Err(format!(
                        "格点 ({},{}) 的 block {:?} 重复",
                        site.small_layer, site.big_tap, block.block
                    ));
                }
                block.validate(
                    &objective_ids,
                    &constraint_ids,
                    &block_ids,
                    self.null.permutations,
                )?;
                let primary = block.objectives.iter().find(|item| {
                    self.objectives
                        .iter()
                        .any(|spec| spec.id == item.id && spec.role == "objective")
                });
                if primary.is_none() {
                    return Err(format!(
                        "格点 ({},{}) 的 block {:?} 缺主目标统计量",
                        site.small_layer, site.big_tap, block.block
                    ));
                }
                if block.positions == 0 {
                    return Err(format!(
                        "格点 ({},{}) 的 block {:?} positions=0",
                        site.small_layer, site.big_tap, block.block
                    ));
                }
            }
        }
        Ok(())
    }

    /// 主目标 id：`objectives` 里第一个 `role=objective` 的项。
    pub fn primary_objective(&self) -> &str {
        self.objectives
            .iter()
            .find(|item| item.role == "objective")
            .map(|item| item.id.as_str())
            .unwrap_or("")
    }
}

// ---------------------------------------------------------------------------
// atlas.coupling_maps/1：把逐格点的白化解还原成可执行算子
// ---------------------------------------------------------------------------

/// 算子导出契约的 schema 标识。
pub const SCHEMA_COUPLING_MAPS: &str = "atlas.coupling_maps/1";

/// 一个格点的可执行算子。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SiteMap {
    /// 小塔注入层。
    pub small_layer: usize,
    /// 大塔读取 tap。
    pub big_tap: usize,
    /// 特征块。
    pub block: String,
    /// 输入维数（降维基坐标）。
    pub dim_b: usize,
    /// 输出维数（降维基坐标）。
    pub dim_g: usize,
    /// 该格点的判定。
    pub status: SiteStatus,
    /// 路径约束是否显著生效（生效时算子是投影后的 `W_c`）。
    pub path_binding: bool,
    /// 行主序 `dim_b × dim_g`：`d_proj = b_proj @ W`。
    ///
    /// 坐标系是测量侧的降维基：`b_proj = (b - mu_b) @ Phi^T`，
    /// `d = d_proj @ Psi`。没有 `Phi/Psi/mu_b` 就无法把这个算子还原到权重空间，
    /// 因此导出必须与基一起落盘（测量侧 `--save-bases`）。
    pub operator: Vec<f64>,
}

/// `atlas.coupling_maps/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CouplingMaps {
    /// schema 标识。
    pub schema: String,
    /// run 标识。
    pub run: String,
    /// 联合模型 id。
    pub model: String,
    /// 主目标 id。
    pub objective: String,
    /// 算子坐标系说明。
    pub basis: String,
    /// 逐格点算子（与解的 `sites` 一一对应，顺序相同）。
    pub maps: Vec<SiteMap>,
    /// 证据回执。
    pub evidence: Vec<String>,
    /// 创建时间。
    pub created_at: String,
}
