//! `atlas.variance_set/1` / `atlas.variance_decomposition/1`
//!
//! base+A 的理想分解假设：共同部分由数据决定，A 特异部分由实现决定；
//! 跨 A 的分布是零假设带，且不应线性相加。可检验假设：
//!
//!   Var_A(D_traj) > Var_A(D_model)
//!
//! 本组件只做**描述性方差分解**：把多个 A（臂）的多 seed 审计读数按
//! between-arm / within-arm 拆开，并报告比值与缺失。没有足够臂数或分母
//! 退化时写 `null`，不补 0、不冒充支持。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::audit::{AuditArtifact, SCHEMA_AUDIT};

/// 输入清单的 schema 标识。
pub const SCHEMA_VARIANCE_SET: &str = "atlas.variance_set/1";
/// 输出分解的 schema 标识。
pub const SCHEMA_VARIANCE: &str = "atlas.variance_decomposition/1";

/// 方差分解输入：同一模型/语料/档位上的多个 A 与多 seed 审计。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VarianceSet {
    /// schema 标识。
    pub schema: String,
    /// 模型标识；必须与每份审计的 `bindings.model_id` 一致。
    pub model: String,
    /// 语料标识；必须与每份审计的 `bindings.corpus_id` 一致。
    pub corpus: String,
    /// 档位 id，例如 `R0`。
    pub rung: String,
    /// 指定 step；缺省表示每份审计的最终 step。
    #[serde(default)]
    pub step: Option<u64>,
    /// 至少两个 A。
    pub arms: Vec<VarianceArm>,
}

/// 一个 A（臂）的多 seed 审计。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VarianceArm {
    /// 臂名。
    pub arm: String,
    /// 该臂的 seed 运行；至少一个。
    pub runs: Vec<VarianceRun>,
}

/// 一个 seed 运行。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VarianceRun {
    /// 随机种子；同一臂内不得重复。
    pub seed: u64,
    /// `atlas.audit/1` 文件路径（相对路径按清单所在目录解析）。
    pub audit: String,
}

impl VarianceSet {
    /// 契约级校验：schema、身份、臂数、seed 唯一性。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_VARIANCE_SET {
            return Err(format!(
                "schema 应为 {SCHEMA_VARIANCE_SET}，实际 {}",
                self.schema
            ));
        }
        for (name, value) in [
            ("model", &self.model),
            ("corpus", &self.corpus),
            ("rung", &self.rung),
        ] {
            if value.trim().is_empty() {
                return Err(format!("{name} 不能为空"));
            }
        }
        if self.arms.len() < 2 {
            return Err("至少需要两个 A 才能做跨 A 方差分解".to_string());
        }
        let mut names = std::collections::BTreeSet::new();
        for arm in &self.arms {
            if arm.arm.trim().is_empty() {
                return Err("臂名不能为空".to_string());
            }
            if !names.insert(arm.arm.as_str()) {
                return Err(format!("臂名 {} 重复", arm.arm));
            }
            if arm.runs.is_empty() {
                return Err(format!("臂 {} 没有 seed 运行", arm.arm));
            }
            let mut seeds = std::collections::BTreeSet::new();
            for run in &arm.runs {
                if run.audit.trim().is_empty() {
                    return Err(format!("臂 {} seed {} 缺 audit 路径", arm.arm, run.seed));
                }
                if !seeds.insert(run.seed) {
                    return Err(format!("臂 {} 的 seed {} 重复", arm.arm, run.seed));
                }
            }
        }
        Ok(())
    }
}

/// 单个臂的读数摘要。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ArmStat {
    /// 臂名。
    pub arm: String,
    /// 参与统计的 run 数。
    pub n: usize,
    /// 臂内均值；全缺失时为 null。
    pub mean: Option<f64>,
}

/// 一个测度的方差分解。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MeasureVariance {
    /// `model_deviance` / `traj_distance`。
    pub unit: String,
    /// 全部 run 的均值；无有效值时 null。
    pub mean: Option<f64>,
    /// 臂均值之间的样本方差；有效臂 < 2 时 null。
    pub between_arm_var: Option<f64>,
    /// 臂内 seed 的合并方差；没有重复 seed 时 null。
    pub within_arm_var: Option<f64>,
    /// 有效臂数。
    pub n_arms: usize,
    /// 有效 run 数。
    pub n_runs: usize,
    /// 缺失 run 数。
    pub n_missing: usize,
    /// 逐臂摘要。
    pub per_arm: Vec<ArmStat>,
}

/// 方差分解产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct VarianceDecomposition {
    /// schema 标识。
    pub schema: String,
    /// 创建时间。
    pub created_at: String,
    /// 模型标识。
    pub model: String,
    /// 语料标识。
    pub corpus: String,
    /// 档位 id。
    pub rung: String,
    /// 实际使用的 step；每份审计可能落在不同 step，统一取各自最终 step。
    pub step: Option<u64>,
    /// 参与的臂。
    pub arms: Vec<String>,
    /// `D_model = L − L*` 的分解。
    pub d_model: MeasureVariance,
    /// `D_traj,r` 的分解。
    pub d_traj: MeasureVariance,
    /// `between_var(D_traj) / between_var(D_model)`；分母无效时 null。
    pub variance_ratio: Option<f64>,
    /// 被检验的假设。
    pub hypothesis: String,
    /// 比值 > 1 时为 true；比值缺失时 null。
    pub supported: Option<bool>,
    /// 缺失项。
    pub missing: Vec<String>,
    /// 口径说明。
    pub note: String,
}

/// 跨 A 方差分解。
///
/// `audits` 以 `VarianceRun.audit` 原始字符串为键；调用方负责读入。
pub fn decompose(
    set: &VarianceSet,
    audits: &BTreeMap<String, AuditArtifact>,
    created_at: &str,
) -> Result<VarianceDecomposition, String> {
    set.validate()?;
    let mut d_model = Vec::new();
    let mut d_traj = Vec::new();
    let mut missing = Vec::new();
    let mut steps = Vec::new();

    for arm in &set.arms {
        for run in &arm.runs {
            let audit = audits
                .get(&run.audit)
                .ok_or_else(|| format!("臂 {} seed {} 缺审计 {}", arm.arm, run.seed, run.audit))?;
            if audit.schema != SCHEMA_AUDIT {
                return Err(format!(
                    "{} 的 schema 是 {:?}，不是 {SCHEMA_AUDIT}",
                    run.audit, audit.schema
                ));
            }
            if audit.bindings.model_id != set.model {
                return Err(format!(
                    "{} 的模型 {} 与清单 {} 不同",
                    run.audit, audit.bindings.model_id, set.model
                ));
            }
            if audit.bindings.corpus_id != set.corpus {
                return Err(format!(
                    "{} 的语料 {} 与清单 {} 不同",
                    run.audit, audit.bindings.corpus_id, set.corpus
                ));
            }
            let step = match set.step {
                Some(step) => audit
                    .step(step)
                    .ok_or_else(|| format!("{} 没有 step {step}", run.audit))?,
                None => audit
                    .steps
                    .iter()
                    .max_by_key(|entry| entry.step)
                    .ok_or_else(|| format!("{} 没有 step", run.audit))?,
            };
            steps.push(step.step);

            let model_value = audit.normalizer.l_star_nll.map(|l_star| step.nll - l_star);
            if model_value.is_none() {
                missing.push(format!("run:{}:{}:d_model(缺 L*)", arm.arm, run.seed));
            }
            let traj_value = step
                .rungs
                .iter()
                .find(|entry| entry.rung == set.rung)
                .and_then(|entry| entry.distance);
            if traj_value.is_none() {
                missing.push(format!(
                    "run:{}:{}:d_traj(档位 {})",
                    arm.arm, run.seed, set.rung
                ));
            }
            d_model.push((arm.arm.clone(), model_value));
            d_traj.push((arm.arm.clone(), traj_value));
        }
    }

    let arms: Vec<String> = set.arms.iter().map(|arm| arm.arm.clone()).collect();
    let model_stats = measure_stats("model_deviance", &arms, &d_model, &mut missing);
    let traj_stats = measure_stats("traj_distance", &arms, &d_traj, &mut missing);
    let variance_ratio = match (traj_stats.between_arm_var, model_stats.between_arm_var) {
        (Some(traj), Some(model)) if model > 0.0 && traj.is_finite() && model.is_finite() => {
            Some(traj / model)
        }
        _ => {
            missing.push("variance_ratio:between_arm_var 无效或为零".to_string());
            None
        }
    };
    let supported = variance_ratio.map(|ratio| ratio > 1.0);
    let step = if set.step.is_some() {
        set.step
    } else {
        let unique: std::collections::BTreeSet<u64> = steps.iter().copied().collect();
        if unique.len() > 1 {
            return Err(format!(
                "各审计的最终 step 不一致 {unique:?}，跨 step 不能比较；请在清单中显式给 step"
            ));
        }
        unique.into_iter().next()
    };

    Ok(VarianceDecomposition {
        schema: SCHEMA_VARIANCE.to_string(),
        created_at: created_at.to_string(),
        model: set.model.clone(),
        corpus: set.corpus.clone(),
        rung: set.rung.clone(),
        step,
        arms,
        d_model: model_stats,
        d_traj: traj_stats,
        variance_ratio,
        hypothesis: "Var_A(D_traj) > Var_A(D_model)".to_string(),
        supported,
        missing,
        note: "between_arm_var 用臂均值的样本方差；within_arm_var 用各臂 seed 方差的自由度加权合并；缺失不补 0。".to_string(),
    })
}

fn measure_stats(
    unit: &str,
    arms: &[String],
    values: &[(String, Option<f64>)],
    missing: &mut Vec<String>,
) -> MeasureVariance {
    let mut per_arm = Vec::new();
    let mut arm_means = Vec::new();
    let mut pooled_num = 0.0;
    let mut pooled_dof = 0usize;
    let mut all = Vec::new();
    let mut n_missing = 0usize;

    for arm in arms {
        let mut samples: Vec<f64> = values
            .iter()
            .filter(|(name, _)| name == arm)
            .filter_map(|(_, value)| *value)
            .collect();
        let n_missing_here = values
            .iter()
            .filter(|(name, value)| name == arm && value.is_none())
            .count();
        n_missing += n_missing_here;
        let mean = if samples.is_empty() {
            None
        } else {
            Some(samples.iter().sum::<f64>() / samples.len() as f64)
        };
        if let Some(mean) = mean {
            arm_means.push(mean);
            all.extend(samples.iter().copied());
            if samples.len() > 1 {
                let var = sample_var(&samples);
                pooled_num += var * (samples.len() - 1) as f64;
                pooled_dof += samples.len() - 1;
            }
        }
        samples.clear();
        per_arm.push(ArmStat {
            arm: arm.clone(),
            n: values
                .iter()
                .filter(|(name, value)| name == arm && value.is_some())
                .count(),
            mean,
        });
    }

    let between_arm_var = if arm_means.len() >= 2 {
        Some(sample_var(&arm_means))
    } else {
        missing.push(format!("{unit}:between_arm_var(有效臂<2)"));
        None
    };
    let within_arm_var = if pooled_dof > 0 {
        Some(pooled_num / pooled_dof as f64)
    } else {
        missing.push(format!("{unit}:within_arm_var(没有重复 seed)"));
        None
    };
    let mean = if all.is_empty() {
        None
    } else {
        Some(all.iter().sum::<f64>() / all.len() as f64)
    };

    MeasureVariance {
        unit: unit.to_string(),
        mean,
        between_arm_var,
        within_arm_var,
        n_arms: per_arm.iter().filter(|entry| entry.mean.is_some()).count(),
        n_runs: per_arm.iter().map(|entry| entry.n).sum(),
        n_missing,
        per_arm,
    }
}

fn sample_var(samples: &[f64]) -> f64 {
    if samples.len() < 2 {
        return 0.0;
    }
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    samples
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / (samples.len() - 1) as f64
}

#[cfg(test)]
mod tests;
