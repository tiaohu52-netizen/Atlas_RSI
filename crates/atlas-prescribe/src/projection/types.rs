//! `atlas.projection_problem/1` 与 `atlas.projection_solution/1` 的契约。
//!
//! 输入是 §16.5 的投影问题：基座、语料、目标、能力需求、候选算子与预算。
//! 输出是带类型的求解结果：逐算子覆盖、预算约束下的集合覆盖、Pareto 前沿、
//! 实测组合的 `ΔΔ`、缺口诊断与缺失测量。**只做结构层判定**：没有
//! `reach_func / reach_supp / matched null` 时不得自称训练可达。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::fitness::FitnessMeasurement;
use crate::profile::CorpusProfile;
use crate::verdict::{FieldArtifact, OperatorKind, OperatorRegistry, OperatorRegistryFile};

/// 输入契约的 schema 标识。
pub const SCHEMA_PROJECTION_PROBLEM: &str = "atlas.projection_problem/1";

/// 输出契约的 schema 标识。
pub const SCHEMA_PROJECTION_SOLUTION: &str = "atlas.projection_solution/1";

/// 一次投影求解请求的 schema 标识。
pub const SCHEMA_PROJECTION_SOLVE_REQUEST: &str = "atlas.projection_solve_request/1";

/// 集合覆盖按全部非空子集精确枚举；候选超过这个数就不求解。
pub const MAX_CANDIDATE_OPERATORS: usize = 16;

/// 求解阈值；可被调用方覆盖。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SolveThresholds {
    /// 路径冲突 cos 下限；低于它不能推荐。
    pub path_conflict_floor: f64,
    /// 支撑可达下限。
    pub support_floor: f64,
}

impl SolveThresholds {
    /// 路径阈值在 [-1,0]，支撑阈值在 [0,1]。
    pub fn validate(&self) -> Result<(), String> {
        if !(-1.0..=0.0).contains(&self.path_conflict_floor) {
            return Err(format!(
                "path_conflict_floor 必须在 [-1,0]，实际 {}",
                self.path_conflict_floor
            ));
        }
        if !(0.0..=1.0).contains(&self.support_floor) {
            return Err(format!(
                "support_floor 必须在 [0,1]，实际 {}",
                self.support_floor
            ));
        }
        Ok(())
    }
}

/// 基座引用；求解时必须与投影场的模型 id 一致。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BaseRef {
    /// 模型 spec，例如 `hf:/models/qwen2.5-0.5b`。
    pub id: String,
    /// 权重哈希；未测时为 null。
    #[serde(default)]
    pub weight_hash: Option<String>,
}

/// 语料引用；求解时必须与投影场的语料 id 一致。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DataRef {
    /// 语料 id 或路径。
    pub id: String,
    /// 语料指纹；未测时为 null。
    #[serde(default)]
    pub fingerprint: Option<String>,
    /// `train` / `holdout`；投影场默认是训练段。
    pub split: String,
}

/// 目标泛函；不同度量不可直接比较。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Objective {
    /// `sft` / `rl` / `dpo` / `distill`。
    pub kind: String,
    /// `fisher` / `kl` / `preference` 等度量口径。
    pub metric: String,
}

/// 证据等级；与 §9 的三级证据链一致。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum EvidenceLevel {
    /// 只有架构声明，没有投影场。
    PriorOnly,
    /// 50–200 条探针得到的局部场。
    LocalProbe,
    /// 完整语料的投影场。
    Corpus,
}

/// 能力需求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Requirement {
    /// 语义能力向量；人读，求解不猜它的含义。
    pub capability_vector: Vec<String>,
    /// 能力向量在投影场上的可测绑定：代数角色名。
    ///
    /// 必须显式给出；求解器不会把自然语言能力名猜成角色。
    pub target_roles: Vec<String>,
    /// 期望改变的分辨率档位。
    pub target_rungs: Vec<String>,
    /// 不许退化的档位；当前只能报「未测」。
    #[serde(default)]
    pub must_not_degrade: Vec<String>,
}

/// 一个候选算子及其预算；算子 id 必须在编译期注册表里。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct OperatorRequest {
    /// 稳定算子 id，例如 `lora.attn_mlp`。
    pub id: String,
    /// 算子自己的预算参数，例如 `rank` / `entries` / `dim`。
    #[serde(default)]
    pub budget: BTreeMap<String, f64>,
    /// 归一化成本；必须与其他算子同一单位，由调用方显式给出。
    pub cost: f64,
}

/// 全局覆盖约束。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoverageConstraint {
    /// 总成本上限；缺省表示不限制。
    #[serde(default)]
    pub max_cost: Option<f64>,
    /// 最多选几个算子；缺省表示不限制。
    #[serde(default)]
    pub max_operators: Option<usize>,
}

/// `atlas.projection_problem/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionProblem {
    /// schema 标识，必须等于 [`SCHEMA_PROJECTION_PROBLEM`]。
    pub schema: String,
    /// 基座引用。
    pub base: BaseRef,
    /// 语料引用。
    pub data: DataRef,
    /// 目标泛函。
    pub objective: Objective,
    /// 能力需求。
    pub requirement: Requirement,
    /// 候选算子。
    pub operators: Vec<OperatorRequest>,
    /// 分辨率滤链；必须覆盖 `target_rungs`。
    pub resolution: Vec<String>,
    /// 证据等级。
    pub evidence_level: EvidenceLevel,
    /// 全局预算约束。
    #[serde(default)]
    pub constraint: CoverageConstraint,
}

/// `atlas.projection_solve_request/1`：一次投影求解的完整输入。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionSolveRequest {
    /// 投影问题。
    pub problem: ProjectionProblem,
    /// 投影场。
    pub field: FieldArtifact,
    /// 语料画像；未提供时不由 Atlas 补。
    pub profile: Option<CorpusProfile>,
    /// 已测适配度；未提供时不由 Atlas 补。
    pub measurement: Option<FitnessMeasurement>,
    /// 外部算子注册表。
    pub registry: OperatorRegistryFile,
    /// run 标识。
    pub run: String,
    /// 创建时间。
    pub created_at: String,
    /// 证据回执。
    pub evidence: Vec<String>,
    /// 求解阈值。
    pub thresholds: SolveThresholds,
}

impl ProjectionProblem {
    /// 校验契约；不读模型、不看投影场。
    pub fn validate(&self, registry: &OperatorRegistry) -> Result<(), String> {
        if self.schema != SCHEMA_PROJECTION_PROBLEM {
            return Err(format!(
                "schema 应为 {SCHEMA_PROJECTION_PROBLEM}，实际 {}",
                self.schema
            ));
        }
        if self.base.id.trim().is_empty() {
            return Err("base.id 不能为空".to_string());
        }
        if self.data.id.trim().is_empty() {
            return Err("data.id 不能为空".to_string());
        }
        if !matches!(self.data.split.as_str(), "train" | "holdout") {
            return Err(format!(
                "data.split 只能是 train / holdout，实际 {:?}",
                self.data.split
            ));
        }
        if self.objective.kind.trim().is_empty() || self.objective.metric.trim().is_empty() {
            return Err("objective.kind / objective.metric 不能为空".to_string());
        }
        if self.requirement.capability_vector.is_empty() {
            return Err("requirement.capability_vector 不能为空".to_string());
        }
        if self.requirement.target_roles.is_empty() {
            return Err("requirement.target_roles 不能为空：能力向量必须绑定可测角色".to_string());
        }
        if self.requirement.target_rungs.is_empty() {
            return Err("requirement.target_rungs 不能为空".to_string());
        }
        if self.resolution.is_empty() {
            return Err("resolution 不能为空".to_string());
        }
        if self.operators.is_empty() {
            return Err("operators 不能为空：没有候选算子就没有集合覆盖".to_string());
        }
        if self.operators.len() > MAX_CANDIDATE_OPERATORS {
            return Err(format!(
                "operators 最多 {MAX_CANDIDATE_OPERATORS} 个：集合覆盖按全部非空子集精确枚举"
            ));
        }
        let mut seen_roles = std::collections::BTreeSet::new();
        for role in &self.requirement.target_roles {
            if !seen_roles.insert(role.as_str()) {
                return Err(format!("target_roles 有重复项 {role:?}"));
            }
            match crate::verdict::field_role(role) {
                bucket if bucket != "head" && bucket != "norm" => {}
                bucket => {
                    return Err(format!(
                        "target_role {role:?} 映射到不可训练桶 {bucket}：投影场分母不含 head/norm"
                    ))
                }
            }
        }
        if self.evidence_level == EvidenceLevel::PriorOnly {
            return Err(
                "evidence_level=prior_only 没有投影场；先跑 local_probe 再求解".to_string(),
            );
        }
        let mut seen_rungs = std::collections::BTreeSet::new();
        for rung in &self.requirement.target_rungs {
            if !seen_rungs.insert(rung.as_str()) {
                return Err(format!("target_rungs 有重复项 {rung:?}"));
            }
            if !self.resolution.iter().any(|item| item == rung) {
                return Err(format!("target_rung {rung:?} 不在 resolution 滤链里"));
            }
        }
        for rung in &self.requirement.must_not_degrade {
            if !self.resolution.iter().any(|item| item == rung) {
                return Err(format!("must_not_degrade {rung:?} 不在 resolution 滤链里"));
            }
        }
        if !is_subsequence(&self.requirement.target_rungs, &self.resolution) {
            return Err("target_rungs 必须按 resolution 的顺序排列".to_string());
        }
        if !is_subsequence(&self.requirement.must_not_degrade, &self.resolution) {
            return Err("must_not_degrade 必须按 resolution 的顺序排列".to_string());
        }
        let mut seen_ops = std::collections::BTreeSet::new();
        for request in &self.operators {
            if !seen_ops.insert(request.id.as_str()) {
                return Err(format!("operators 有重复算子 {:?}", request.id));
            }
            if registry.get(&request.id).is_none() {
                return Err(format!(
                    "算子 {:?} 未注册；可用：{}",
                    request.id,
                    registry.ids().join(", ")
                ));
            }
            if !request.cost.is_finite() || request.cost < 0.0 {
                return Err(format!(
                    "算子 {:?} 的 cost 必须是非负有限数，实际 {}",
                    request.id, request.cost
                ));
            }
            for (name, value) in &request.budget {
                if !value.is_finite() || *value < 0.0 {
                    return Err(format!(
                        "算子 {:?} 的预算 {name} 必须是非负有限数，实际 {value}",
                        request.id
                    ));
                }
                if name == "rank" && (*value < 1.0 || value.fract() != 0.0) {
                    return Err(format!(
                        "算子 {:?} 的 rank 必须是正整数，实际 {value}",
                        request.id
                    ));
                }
            }
        }
        if let Some(max_cost) = self.constraint.max_cost {
            if !max_cost.is_finite() || max_cost < 0.0 {
                return Err(format!(
                    "constraint.max_cost 必须是非负有限数，实际 {max_cost}"
                ));
            }
        }
        if self.constraint.max_operators == Some(0) {
            return Err("constraint.max_operators 必须为正整数".to_string());
        }
        Ok(())
    }
}

/// 列表是否是滤链的有序子序列；空列表视为成立。
fn is_subsequence(items: &[String], chain: &[String]) -> bool {
    let mut cursor = 0usize;
    for item in items {
        match chain[cursor..].iter().position(|entry| entry == item) {
            Some(offset) => cursor += offset + 1,
            None => return false,
        }
    }
    true
}

/// 求解状态；肯定性状态也只在结构层成立。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum CoverStatus {
    /// 目标角色能量在候选集合覆盖内；多算子时还要求实测 `ΔΔ`。
    StructurallyCovered,
    /// 候选集合只能覆盖部分目标能量。
    InsufficientCoverage,
    /// 没有任何注册算子能碰到目标角色。
    StructurallyExcluded,
    /// 选中算子与 A/B 路径冲突，不能推荐。
    PathConflict,
    /// 结构覆盖够，但组合缺实测 `ΔΔ`。
    NeedsInteractionMeasurement,
    /// 多个覆盖/成本组合互不支配，需要用户裁定。
    Pareto,
}

/// 覆盖口径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoverMeasure {
    /// 固定为 `structural_only`；函数/支撑层未测。
    pub basis: String,
    /// 固定为 `target_role_energy`。
    pub denominator: String,
    /// 全部非 head/norm 目标能量。
    pub field_energy: f64,
    /// 需求目标角色的能量。
    pub target_energy: f64,
    /// 目标能量占全场能量的比例。
    pub target_share: f64,
    /// 可测的代数角色。
    pub target_roles: Vec<String>,
    /// 投影场已测的档位。
    pub measured_rungs: Vec<String>,
}

/// 逐候选算子的结构读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CandidateCoverage {
    /// 算子 id。
    pub operator: String,
    /// 算子类型。
    pub kind: OperatorKind,
    /// 算子预算参数。
    pub budget: BTreeMap<String, f64>,
    /// 归一化成本。
    pub cost: f64,
    /// 目标角色能量覆盖；支撑算子没有这个口径，写 null。
    pub coverage: Option<f64>,
    /// 覆盖到的目标代数角色。
    pub covered_roles: Vec<String>,
    /// 未覆盖的目标角色 → 占目标能量比例。
    pub uncovered_roles: BTreeMap<String, f64>,
    /// 秩-r 容量读数；未测为 null。
    pub capacity: Option<f64>,
    /// 同秩随机容量均值；未测为 null。
    pub capacity_null: Option<f64>,
    /// 响应与路径的能量加权 cos；未测为 null。
    pub path_conflict: Option<f64>,
    /// 支撑可达率；只对支撑算子测量。
    pub support_reach: Option<f64>,
    /// 是否能进入结构集合覆盖。
    pub selectable: bool,
    /// 该算子自身缺的测量。
    pub missing_measurements: Vec<String>,
}

/// 一个可行算子集合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoverOption {
    /// 算子 id，按字典序。
    pub operators: Vec<String>,
    /// 目标角色能量覆盖率。
    pub coverage: f64,
    /// 覆盖到的目标角色。
    pub covered_roles: Vec<String>,
    /// 未覆盖目标角色 → 占目标能量比例。
    pub uncovered_roles: BTreeMap<String, f64>,
    /// 总成本。
    pub cost: f64,
    /// 是否覆盖全部目标角色能量。
    pub fully_covered: bool,
}

/// 选中集合。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CoverSelection {
    /// 算子 id，按字典序。
    pub operators: Vec<String>,
    /// 目标角色能量覆盖率。
    pub coverage: f64,
    /// 覆盖到的目标角色。
    pub covered_roles: Vec<String>,
    /// 未覆盖目标角色 → 占目标能量比例。
    pub uncovered_roles: BTreeMap<String, f64>,
    /// 总成本。
    pub cost: f64,
    /// 是否覆盖全部目标角色能量。
    pub fully_covered: bool,
    /// 选中组合的实测交互；单算子或未测为 null。
    pub interaction: Option<MeasuredInteraction>,
}

/// 实测组合交互；原始 `delta_ce` 的符号约定由测量保留，不做翻转。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasuredInteraction {
    /// 证据来源，例如 `atlas.fitness_test/1:<model>:lora_embed`。
    pub source: String,
    /// 组合算子 id。
    pub components: Vec<String>,
    /// 各组成算子的整体 `delta_ce`；键是算子 id。
    pub component_delta_ce: BTreeMap<String, f64>,
    /// 组合臂的整体 `delta_ce`。
    pub combined_delta_ce: f64,
    /// `ΔΔ = combined − Σ components`；负值表示低于可加预期。
    pub delta_delta: f64,
}

/// 诊断类型。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DiagnosticKind {
    /// 有注册算子能覆盖该角色，但没被选中。
    UncoveredRole,
    /// 没有任何注册算子能覆盖该角色。
    UnreachableRole,
    /// 选中算子与路径冲突。
    PathConflict,
    /// 组合低于可加预期。
    SubadditiveCombination,
    /// 多算子组合缺实测 `ΔΔ`。
    MissingInteraction,
    /// 目标档位未测。
    UnmeasuredRung,
    /// 不许退化的档位未测。
    GuardUnmeasured,
    /// 支撑算子覆盖率不足。
    SupportUnreachable,
    /// 预算约束排除了可覆盖的算子。
    BudgetExcluded,
    /// 选中算子的容量未测。
    CapacityUnmeasured,
}

/// 一条诊断。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Diagnostic {
    /// 诊断类型。
    pub kind: DiagnosticKind,
    /// 诊断对象：角色、算子或组合。
    pub subject: String,
    /// 关联数值；没有就写 null。
    pub value: Option<f64>,
    /// 人话说明。
    pub message: String,
}

/// 求解假设。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionAssumptions {
    /// 目标度量。
    pub metric: String,
    /// 目标泛函类型。
    pub objective_kind: String,
    /// 覆盖口径。
    pub coverage_basis: String,
    /// 已测档位。
    pub measured_rungs: Vec<String>,
    /// 路径冲突下限。
    pub path_conflict_floor: f64,
    /// 支撑可达下限。
    pub support_floor: f64,
    /// 全局预算约束。
    pub constraint: CoverageConstraint,
}

/// `atlas.projection_solution/1`。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ProjectionSolution {
    /// schema 标识，固定为 [`SCHEMA_PROJECTION_SOLUTION`]。
    pub schema: String,
    /// run 标识。
    pub run: String,
    /// 基座 id。
    pub base: String,
    /// 基座权重哈希；问题未给时为 null。
    pub base_weight_hash: Option<String>,
    /// 语料 id。
    pub data: String,
    /// 语料指纹；问题未给时为 null。
    pub data_fingerprint: Option<String>,
    /// 目标泛函。
    pub objective: Objective,
    /// 能力需求。
    pub requirement: Requirement,
    /// 证据等级。
    pub evidence_level: EvidenceLevel,
    /// 覆盖口径与分母。
    pub measure: CoverMeasure,
    /// 逐候选读数。
    pub candidates: Vec<CandidateCoverage>,
    /// 选中集合。
    pub selection: CoverSelection,
    /// Pareto 前沿；只有一个非支配点时为空。
    pub pareto: Vec<CoverOption>,
    /// 测量文件里的全部组合交互。
    pub interactions: Vec<MeasuredInteraction>,
    /// 诊断。
    pub diagnostics: Vec<Diagnostic>,
    /// 还缺什么测量。
    pub missing_measurements: Vec<String>,
    /// 用了哪些证据。
    pub evidence: Vec<String>,
    /// 判定假设。
    pub assumptions: ProjectionAssumptions,
    /// 判定状态。
    pub status: CoverStatus,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}
