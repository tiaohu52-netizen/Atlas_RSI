//! `atlas.verdict/1` 的类型、状态机与阈值。
//!
//! 只放契约；判定逻辑在 `judge.rs`。schema 与 CLI 都从这里取类型。

use std::fmt;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::operator::OperatorKind;

/// verdict 产物的 schema 标识。
pub const SCHEMA_VERDICT: &str = "atlas.verdict/1";

/// 判定状态；与 §16.3 一一对应。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerdictStatus {
    /// 目标能量在算子覆盖内，容量/预算足够，且 null 已排除。
    Covered,
    /// 算子结构上到不了任务区域。
    StructurallyExcluded,
    /// 目标 token 在预算内拿不到质量。
    SupportUnreachable,
    /// 覆盖够，但 rank/norm 容量不足。
    CapacityLimited,
    /// 效应或容量落在 null band 内。
    NotIdentifiable,
    /// 证据不足，无法判定。
    NeedsProbe,
    /// 多目标冲突，无单一支配。
    Pareto,
}

/// 判定置信度；低置信只给范围，不给推荐。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum VerdictConfidence {
    /// 证据不足。
    Low,
    /// 单 run 的定量读数。
    Medium,
    /// 结构掩码直接排除。
    High,
}

/// 四层可达；缺测为 null，不用 0 冒充。
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize, JsonSchema)]
pub struct ReachLayers {
    /// 算子能改哪些参数（能量占比）。
    #[serde(rename = "struct")]
    pub struct_: Option<f64>,
    /// 能改变哪些输出分布。
    pub func: Option<f64>,
    /// 能让哪些 `(x, y)` 获得非零质量。
    pub supp: Option<f64>,
    /// 预算内能达到的上述集合。
    pub budget: Option<f64>,
}

/// 覆盖读数的数值槽：已测为 `Some(v)`，未测为 `None`（缺测不是 0）。
///
/// 用 newtype 承载 `Option<f64>` 而不是裸 `Option<f64>`：CLI 侧要按数值宽度打印
/// 这个槽（`coverage={:.4}`），`Option<f64>` 没有 `Display`；裸 `f64` 又表达不了
/// 「未测」。JSON 形状与 `Option<f64>` 一致（数值或缺省），不是新契约。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct CoverageValue(Option<f64>);

impl CoverageValue {
    /// 已测的数值。
    pub fn measured(value: f64) -> Self {
        CoverageValue(Some(value))
    }

    /// 未测（缺测不是 0）。
    pub fn unmeasured() -> Self {
        CoverageValue(None)
    }

    /// 取已测数值；未测为 `None`。
    pub fn get(self) -> Option<f64> {
        self.0
    }

    /// 是否未测（serde `skip_serializing_if` 用）。
    pub fn is_unmeasured(&self) -> bool {
        self.0.is_none()
    }
}

impl Default for CoverageValue {
    fn default() -> Self {
        CoverageValue(None)
    }
}

impl fmt::Display for CoverageValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Some(value) => match f.precision() {
                Some(digits) => write!(f, "{value:.*}", digits),
                None => write!(f, "{value}"),
            },
            None => f.write_str("未测"),
        }
    }
}

/// coverage 与其口径。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Coverage {
    /// 数值；口径不全时只是结构层下界。**未测时缺省**（不是 0.0）。
    #[serde(default, skip_serializing_if = "CoverageValue::is_unmeasured")]
    #[schemars(with = "Option<f64>")]
    pub value: CoverageValue,
    /// `structural_only` / `support_only` / `full`。
    pub basis: String,
    /// 覆盖到的代数角色。
    pub covered_roles: Vec<String>,
    /// 未覆盖的场角色 → 能量占比。
    pub gaps: std::collections::BTreeMap<String, f64>,
}

/// 秩-r 容量读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CapacityEstimate {
    /// 口径名。
    pub metric: String,
    /// 实测秩。
    pub r: usize,
    /// 能量加权的 rank-r capture。
    pub value: f64,
    /// 同秩随机子空间的加权均值。
    pub null_mean: f64,
}

/// 算子 × 模块覆盖行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ModuleCoverage {
    /// 模块全名。
    pub module: String,
    /// 角色短名。
    pub role: String,
    /// 该模块目标能量占分母的比例。
    pub energy_share: f64,
    /// 算子结构掩码是否覆盖。
    pub covered: bool,
}

/// 可辨识性。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Identifiability {
    /// null band；缺测为 null。
    pub band: Option<[f64; 2]>,
    /// `measured` / `not_measured`。
    pub status: String,
}

/// 判定时使用的假设与阈值；必须随 verdict 一起落盘。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Assumptions {
    /// 度量口径；不同度量的场不可直接比较。
    pub metric: String,
    /// 已测的分辨率档位。
    pub rungs: Vec<String>,
    /// 容量口径的秩。
    pub rank: Option<usize>,
    /// 结构覆盖下限。
    pub struct_floor: f64,
    /// 单个未覆盖角色的占比上限。
    pub role_floor: f64,
    /// 容量下限。
    pub capacity_floor: f64,
    /// 容量与随机 null 的最小间隔。
    pub capacity_null_gap: f64,
    /// 路径冲突（cos）下限；低于它就是损失与轨迹冲突。
    pub path_conflict_floor: f64,
    /// 支撑可达下限。
    pub support_floor: f64,
}

/// 判定阈值；默认值写进 `Assumptions`，可被 CLI 覆盖。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Thresholds {
    /// 结构覆盖下限；低于它直接结构排除。
    pub struct_floor: f64,
    /// 单个未覆盖角色占比上限；达到它也算结构排除。
    pub role_floor: f64,
    /// 容量下限。
    pub capacity_floor: f64,
    /// 容量与随机 null 的最小间隔。
    pub capacity_null_gap: f64,
    /// 路径冲突 cos 下限。
    pub path_conflict_floor: f64,
    /// 支撑可达下限。
    pub support_floor: f64,
}

impl Thresholds {
    /// 全部阈值必须在 [0,1]，路径冲突阈值在 [-1,1] 且不得为正。
    pub fn validate(&self) -> Result<(), String> {
        for (name, value) in [
            ("struct_floor", self.struct_floor),
            ("role_floor", self.role_floor),
            ("capacity_floor", self.capacity_floor),
            ("capacity_null_gap", self.capacity_null_gap),
            ("support_floor", self.support_floor),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} 必须在 [0,1]，实际 {value}"));
            }
        }
        if !(-1.0..=0.0).contains(&self.path_conflict_floor) {
            return Err(format!(
                "path_conflict_floor 必须在 [-1,0]，实际 {}",
                self.path_conflict_floor
            ));
        }
        Ok(())
    }
}

/// 单个 run × 算子的判定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Verdict {
    /// schema 标识。
    pub schema: String,
    /// run 标识（通常取场目录名）。
    pub run: String,
    /// 算子 id。
    pub operator: String,
    /// 算子类型。
    pub kind: OperatorKind,
    /// 四层可达。
    pub reach: ReachLayers,
    /// 覆盖读数与口径。
    pub coverage: Coverage,
    /// 算子 × 模块覆盖矩阵（支撑算子为空）。
    pub module_coverage: Vec<ModuleCoverage>,
    /// 容量读数。
    pub capacity: Option<CapacityEstimate>,
    /// 低秩截断 tax；投影场未测时为 null。
    pub tax: Option<f64>,
    /// 响应与 A/B 路径的能量加权 cos。
    pub path_conflict: Option<f64>,
    /// 可辨识性。
    pub identifiability: Identifiability,
    /// 判定。
    pub verdict: VerdictStatus,
    /// 置信度。
    pub confidence: VerdictConfidence,
    /// 用了哪些读数。
    pub evidence: Vec<String>,
    /// 还缺什么测量。
    pub missing_measurements: Vec<String>,
    /// 假设与阈值。
    pub assumptions: Assumptions,
    /// 人话理由。
    pub why: Vec<String>,
    /// 创建时间（ISO 8601）。
    pub created_at: String,
}
