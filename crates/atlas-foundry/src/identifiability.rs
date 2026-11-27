//! `atlas.identifiability/1`：一阶可识别性证书。
//!
//! 设测量映射 `M` 可微且在规范群 `G` 的光滑作用下满足 `M(g·θ) = M(θ)`。
//! 沿轨道求导可知其切空间包含于 `ker J`，因此 `dim ker J ≥ dim(G·θ)`。
//! 在给定点，若 `gauge_dim` 确为轨道维数，下式等价于一阶零方向恰好都是规范方向。
//! 直接采用群的维数还需要核实该点的稳定子维数为零。
//!
//! ```text
//! measured_rank + gauge_dim = ambient_dim
//! ```
//!
//! 在上述条件下，差额 `ambient_dim − measured_rank − gauge_dim` 是额外的一阶零方向数。
//! 证书只登记三个整数，规则重算等式；维度必须由结构形状与测量不变量直接算出，
//! 不能手填（手填会漂移成装饰）。
//!
//! 口径边界：
//! - 这是**一阶**结论：`J` 在一点取秩；全局多解（如符号翻转、有限置换）不在本证书内；
//! - 离散规范群（头置换、符号）维数为 0，只影响离散轨道，不影响等式；
//! - 未声明结构 ⇒ 没有证书 ⇒ 不得声称该量可识别。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// schema id。
pub const SCHEMA_IDENTIFIABILITY: &str = "atlas.identifiability/1";

/// 测量秩恰好覆盖全部规范不变方向：纤维在局部就是规范轨道。
pub const STATUS_IDENTIFIABLE: &str = "identifiable";
/// 测量秩低于规范不变维数：存在规范轨道之外的零方向，参数不可局部识别。
pub const STATUS_GAUGE_ONLY: &str = "gauge_only";

/// 状态白名单。
pub const STATUSES: [&str; 2] = [STATUS_IDENTIFIABLE, STATUS_GAUGE_ONLY];

/// 一个参数块的可识别性证书。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StructureCertificate {
    /// 结构 id（与种植结构 / 张量位置同名）。
    pub structure: String,
    /// 结构类型（`matrix` / `symmetric_matrix` / `head_block` / `vector`）。
    pub kind: String,
    /// 测量不变量名（`spectrum` / `frobenius_norm` / `head_output_multiset`）。
    pub invariant: String,
    /// 规范群名（`orthogonal` / `permutation` / `rmsnorm_scale` / `none`）。
    pub symmetry: String,
    /// 参数空间维数 `N`。
    pub ambient_dim: u64,
    /// 规范群维数 `dim G`（离散群记 0）。
    pub gauge_dim: u64,
    /// 测量算子雅可比在参数块上的秩 `r`。
    pub measured_rank: u64,
    /// 由三者重算的状态（[`STATUSES`] 之一）。
    pub status: String,
    /// 秩的来源：`numerical_svd`（从数值谱算）或 `shape_hypothesis`（按形状假设）。
    #[serde(default)]
    pub rank_source: Option<String>,
    /// 数值秩阈值；`rank_source=numerical_svd` 时必须 > 0。
    #[serde(default)]
    pub rank_tolerance: Option<f64>,
}

impl StructureCertificate {
    /// 规范不变方向维数 `N − dim G`。
    pub fn invariant_dim(&self) -> u64 {
        self.ambient_dim.saturating_sub(self.gauge_dim)
    }

    /// 由三元组重算状态：秩覆盖全部不变方向 ⇒ `identifiable`；否则 `gauge_only`。
    /// 秩 + 规范维数超过参数维数属于声明自相矛盾，由规则报违例，这里按 `gauge_only` 处理。
    pub fn recomputed_status(&self) -> &'static str {
        if self.measured_rank == self.invariant_dim() {
            STATUS_IDENTIFIABLE
        } else {
            STATUS_GAUGE_ONLY
        }
    }

    /// 测不到的额外维数 `N − r − dim G`；声明超界时为 0，超界本身由规则报告。
    pub fn unidentified_dim(&self) -> u64 {
        self.ambient_dim
            .saturating_sub(self.gauge_dim)
            .saturating_sub(self.measured_rank)
    }
}

/// `atlas.identifiability/1` 根对象。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Identifiability {
    /// 格式版本。
    pub schema: String,
    /// 对应规格 id。
    pub spec_id: String,
    /// 规格文件摘要（sha256）。
    pub spec_digest: String,
    /// 逐结构证书。
    pub structures: Vec<StructureCertificate>,
}

/// 证书违例（规则 `foundry.identifiability_sound` 的判定核）。
pub fn identifiability_violations(cert: &Identifiability) -> Vec<String> {
    let mut violations = Vec::new();
    if cert.schema != SCHEMA_IDENTIFIABILITY {
        violations.push(format!(
            "schema 必须是 `{SCHEMA_IDENTIFIABILITY}`，得到 `{}`",
            cert.schema
        ));
    }
    if cert.spec_id.trim().is_empty() || cert.spec_digest.trim().is_empty() {
        violations.push("spec_id / spec_digest 不能为空（证书必须锁定规格）".into());
    }
    if cert.structures.is_empty() {
        violations.push("证书没有任何结构（空证书不能证明可识别性）".into());
    }
    let mut seen = BTreeSet::new();
    for structure in &cert.structures {
        let path = format!("structures[{}]", structure.structure);
        if structure.structure.trim().is_empty() {
            violations.push("结构 id 不能为空".into());
        } else if !seen.insert(structure.structure.as_str()) {
            violations.push(format!("结构 `{}` 重复", structure.structure));
        }
        if structure.kind.trim().is_empty()
            || structure.invariant.trim().is_empty()
            || structure.symmetry.trim().is_empty()
        {
            violations.push(format!("{path}: kind / invariant / symmetry 不能为空"));
        }
        if structure.ambient_dim == 0 {
            violations.push(format!("{path}: ambient_dim 必须 > 0"));
        }
        if structure.gauge_dim > structure.ambient_dim {
            violations.push(format!(
                "{path}: gauge_dim（{}）不得超过 ambient_dim（{}）",
                structure.gauge_dim, structure.ambient_dim
            ));
        }
        if structure.measured_rank > structure.ambient_dim {
            violations.push(format!(
                "{path}: measured_rank（{}）不得超过 ambient_dim（{}）",
                structure.measured_rank, structure.ambient_dim
            ));
        }
        // 秩 + 规范维数超过参数维数 ⇒ 声明的规范方向与测量方向不独立，
        // 等式配平也就不再是「测不到」的证据。
        if structure.measured_rank + structure.gauge_dim > structure.ambient_dim {
            violations.push(format!(
                "{path}: measured_rank + gauge_dim = {} 超过 ambient_dim（{}）：规范方向与测量方向不独立",
                structure.measured_rank + structure.gauge_dim,
                structure.ambient_dim
            ));
        }
        if !STATUSES.contains(&structure.status.as_str()) {
            violations.push(format!(
                "{path}: 状态 `{}` 不在白名单 {:?}",
                structure.status, STATUSES
            ));
            continue;
        }
        // 秩必须说清来源：从数值谱算出的秩要带阈值；按形状假设的秩不能声称
        // 是测量结果。空来源按旧证书处理，但新证书必须写。
        if let Some(source) = structure.rank_source.as_deref() {
            match source {
                "numerical_svd" => match structure.rank_tolerance {
                    Some(tolerance) if tolerance.is_finite() && tolerance > 0.0 => {}
                    _ => violations.push(format!(
                        "{path}: rank_source=numerical_svd 时 rank_tolerance 必须是有限正数"
                    )),
                },
                "shape_hypothesis" => {
                    if structure.status == STATUS_IDENTIFIABLE {
                        violations.push(format!(
                            "{path}: 按形状假设的秩不能证明可识别（status 必须降级）"
                        ));
                    }
                }
                other => violations.push(format!(
                    "{path}: rank_source `{other}` 不在 numerical_svd / shape_hypothesis 内"
                )),
            }
        }
        let recomputed = structure.recomputed_status();
        if structure.status != recomputed {
            violations.push(format!(
                "{path}: 声明状态 `{}` 与三元组重算 `{recomputed}` 不一致（ambient={} gauge={} rank={}）",
                structure.status, structure.ambient_dim, structure.gauge_dim, structure.measured_rank
            ));
        }
    }
    violations
}

#[cfg(test)]
mod tests;
