//! 解析模型侧测量 `atlas.fitness_test/1`，只取判定需要的字段。
//!
//! 测量文件曾由历史实验脚本 `operator_fitness_test.py` 产出（2026-11-05 已归档）；这里不训练、不读模型，
//! 只把 before/after/holdout 读数转成 Rust 值。未知字段一律忽略，避免测量侧
//! 增加实验元数据时把判定入口打挂。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::hidden::{ArmHidden, BaseGrad, BaseHidden};
use super::types::{NullBand, SparseSupport, SCHEMA_FITNESS_TEST};
use crate::verdict::registry::{OperatorRegistry, ResolvedArm};

/// 分片评测读数。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct SliceEval {
    /// hard CE。
    #[serde(default)]
    pub ce: f64,
    /// token 数。
    #[serde(default)]
    pub n: u64,
    /// top-1 命中率（硬准确率）；旧测量文件缺省为 null。
    #[serde(default)]
    pub hit: Option<f64>,
}

/// 投影场臂级读数。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct FieldMetrics {
    /// 结构覆盖。
    #[serde(default)]
    pub coverage: Option<f64>,
    /// 秩-r 容量。
    #[serde(default)]
    pub capacity: Option<f64>,
    /// H 空间常量向量容量；`capacity` 不适用时使用。
    #[serde(default)]
    pub capacity_h: Option<f64>,
    /// 容量口径；`hidden_constant_vector` 表示 H 空间常量向量。
    #[serde(default)]
    pub capacity_basis: Option<String>,
    /// 目标-响应 cosine。
    #[serde(default)]
    pub align_cos: Option<f64>,
    /// 路径为负的能量占比。
    #[serde(default)]
    pub path_neg_share: Option<f64>,
}

/// 单个训练臂的测量。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
pub struct ArmMeasurement {
    /// 训练前（已挂算子、未训练）的分片读数；零初始化时等于 base。
    #[serde(default)]
    pub before: BTreeMap<String, SliceEval>,
    /// 场读数。
    #[serde(default)]
    pub field: FieldMetrics,
    /// 训练后分片读数。
    #[serde(default)]
    pub after: BTreeMap<String, SliceEval>,
    /// 分片 CE 改善量；正数表示下降。
    #[serde(default)]
    pub delta_ce: BTreeMap<String, f64>,
    /// 分片 top-1 命中率改善量（after − before）；缺**测时为空表，不补 0。
    #[serde(default)]
    pub delta_hit: BTreeMap<String, f64>,
    /// 分片归一化进度。
    #[serde(default)]
    pub rho: BTreeMap<String, f64>,
    /// 训练 loss 曲线。
    #[serde(default)]
    pub loss_curve: Vec<f64>,
    /// `H` 空间逐层漂移；测量侧未开 hidden 时缺省。
    #[serde(default)]
    pub h: Option<ArmHidden>,
    /// 稀疏三值编辑的实际支撑；`hidden_sparse_ternary` 容量口径必须携带。
    #[serde(default)]
    pub ternary: Option<SparseSupport>,
}

/// 测量脚本记录的预算；缺字段写 null。
#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema)]
#[serde(default)]
pub struct MeasurementArgs {
    /// 步数。
    pub steps: Option<u64>,
    /// 学习率。
    pub lr: Option<f64>,
    /// LoRA rank。
    pub rank: Option<usize>,
    /// LoRA alpha。
    pub alpha: Option<f64>,
    /// 随机种子。
    pub seed: Option<u64>,
    /// 训练章节数。
    pub train_chapters: Option<usize>,
    /// 留出章节数。
    pub holdout_chapters: Option<usize>,
    /// 可训练参数量；脚本当前不写。
    pub trainable_params: Option<u64>,
}

/// `atlas.fitness_test/1` 测量文件。
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct FitnessMeasurement {
    /// schema 标识。
    pub schema: String,
    /// 模型标识。
    pub model: String,
    /// 语料路径或标识。
    pub corpus: String,
    /// 训练预算。
    #[serde(default)]
    pub args: MeasurementArgs,
    /// 基线分片读数。
    #[serde(default)]
    pub base: BTreeMap<String, SliceEval>,
    /// 基线 `H` 读数；只有开 hidden 的测量才有。
    #[serde(default)]
    pub base_h: Option<BaseHidden>,
    /// 基线 CE 梯度读数；只有开 hidden 的测量才有。
    #[serde(default)]
    pub base_grad: Option<BaseGrad>,
    /// 逐臂测量。
    #[serde(default)]
    pub arms: BTreeMap<String, ArmMeasurement>,
    /// 匹配 null band；缺省为空。
    #[serde(default)]
    pub null: BTreeMap<String, NullBand>,
}

impl FitnessMeasurement {
    /// 基本完整性检查；不做统计判断。
    pub fn validate(&self) -> Result<(), String> {
        if self.schema != SCHEMA_FITNESS_TEST {
            return Err(format!(
                "measurement schema 必须是 {SCHEMA_FITNESS_TEST}，实际 {}",
                self.schema
            ));
        }
        if self.model.trim().is_empty() {
            return Err("measurement 缺 model".to_string());
        }
        if self.corpus.trim().is_empty() {
            return Err("measurement 缺 corpus".to_string());
        }
        let base = self
            .base
            .get("__overall__")
            .ok_or_else(|| "measurement 缺 base.__overall__".to_string())?;
        if base.n == 0 || !base.ce.is_finite() {
            return Err("base.__overall__ 的 n/ce 无效".to_string());
        }
        if self.arms.is_empty() {
            return Err("measurement 没有 arms".to_string());
        }
        check_hit("base.__overall__", base.hit, false)?;
        for (mode, arm) in &self.arms {
            check_field_capacity(mode, &arm.field)?;
            check_sparse_support(mode, &arm.field, arm.ternary.as_ref())?;
            for (key, value) in &arm.after {
                check_hit(&format!("arms.{mode}.after.{key}"), value.hit, false)?;
            }
            for (key, value) in &arm.delta_ce {
                let after = arm.after.get(key).map(|slice| slice.ce);
                let before = arm.before.get(key).map(|slice| slice.ce);
                if let (Some(after), Some(before)) = (after, before) {
                    if (before - after - value).abs() > 1e-9 {
                        return Err(format!("arms.{mode}.delta_ce.{key} 与 before−after 不一致"));
                    }
                }
            }
            for (key, value) in &arm.delta_hit {
                check_hit(&format!("arms.{mode}.delta_hit.{key}"), Some(*value), true)?;
                if !arm.delta_ce.contains_key(key) {
                    return Err(format!(
                        "arms.{mode}.delta_hit 含 delta_ce 没有的分片 {key:?}"
                    ));
                }
                let after = arm.after.get(key).and_then(|slice| slice.hit);
                let before = arm.before.get(key).and_then(|slice| slice.hit);
                if let (Some(after), Some(before)) = (after, before) {
                    if (after - before - value).abs() > 1e-9 {
                        return Err(format!(
                            "arms.{mode}.delta_hit.{key} 与 after−before 不一致"
                        ));
                    }
                }
            }
        }
        Ok(())
    }

    /// 取基线整体读数。
    pub fn base_overall(&self) -> Result<&SliceEval, String> {
        self.base
            .get("__overall__")
            .ok_or_else(|| "measurement 缺 base.__overall__".to_string())
    }

    /// 取指定臂的测量。
    pub fn arm(&self, mode: &str) -> Result<&ArmMeasurement, String> {
        self.arms.get(mode).ok_or_else(|| {
            format!(
                "measurement 没有臂 {mode}；可用：{}",
                self.arm_names().join(", ")
            )
        })
    }

    /// 已测臂名，按字典序。
    pub fn arm_names(&self) -> Vec<String> {
        self.arms.keys().cloned().collect()
    }
}

fn check_field_capacity(mode: &str, field: &FieldMetrics) -> Result<(), String> {
    for (label, value) in [
        ("capacity", field.capacity),
        ("capacity_h", field.capacity_h),
    ] {
        if let Some(value) = value {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(format!("arms.{mode}.field.{label}={value} 不在 [0,1] 内"));
            }
        }
    }
    match field.capacity_basis.as_deref() {
        None => {
            if field.capacity_h.is_some() {
                return Err(format!(
                    "arms.{mode}.field 有 capacity_h 但没有声明 capacity_basis"
                ));
            }
        }
        Some("hidden_constant_vector" | "hidden_sparse_ternary") => {
            if field.capacity.is_some() {
                return Err(format!(
                    "arms.{mode}.field 声明 {:?} 时不得同时写 weight capacity",
                    field.capacity_basis.as_deref().unwrap_or("")
                ));
            }
        }
        Some(other) => return Err(format!("arms.{mode}.field.capacity_basis={other:?} 未注册")),
    }
    Ok(())
}

fn check_sparse_support(
    mode: &str,
    field: &FieldMetrics,
    support: Option<&SparseSupport>,
) -> Result<(), String> {
    let sparse = field.capacity_basis.as_deref() == Some("hidden_sparse_ternary");
    match (sparse, support) {
        (true, None) => Err(format!(
            "arms.{mode}.field 声明 hidden_sparse_ternary 但没有 ternary 支撑读数"
        )),
        (false, Some(_)) => Err(format!(
            "arms.{mode} 有 ternary 支撑读数但 capacity_basis 不是 hidden_sparse_ternary"
        )),
        (false, None) => Ok(()),
        (true, Some(support)) => {
            if support.k == 0 || support.layers == 0 {
                return Err(format!("arms.{mode}.ternary 的 k/layers 必须为正"));
            }
            if !support.eps.is_finite() || support.eps <= 0.0 {
                return Err(format!("arms.{mode}.ternary 的 eps 必须是正有限数"));
            }
            if support.nonzero != support.positive + support.negative {
                return Err(format!(
                    "arms.{mode}.ternary 的 nonzero 必须等于 positive+negative"
                ));
            }
            if support.nonzero > support.n_coords
                || support.nonzero > support.layers as u64 * support.k as u64
            {
                return Err(format!(
                    "arms.{mode}.ternary 的非零数超过坐标数或每层预算 k×layers"
                ));
            }
            if support.n_coords == 0
                || !support.sparsity.is_finite()
                || (support.sparsity - (1.0 - support.nonzero as f64 / support.n_coords as f64))
                    .abs()
                    > 1e-6
            {
                return Err(format!(
                    "arms.{mode}.ternary 的 sparsity 与 nonzero/n_coords 不一致"
                ));
            }
            Ok(())
        }
    }
}

fn check_hit(label: &str, value: Option<f64>, delta: bool) -> Result<(), String> {
    let Some(number) = value else {
        return Ok(());
    };
    if !number.is_finite() {
        return Err(format!("{label} 的 hit 不是有限数"));
    }
    let (low, high) = if delta { (-1.0, 1.0) } else { (0.0, 1.0) };
    if !(low..=high).contains(&number) {
        return Err(format!("{label} 的 hit={number} 不在 [{low},{high}]"));
    }
    Ok(())
}

/// 把一个测量臂名解析成算子（id + 组成臂）。
///
/// 解析规则在 [`OperatorRegistry::resolve_arm`]：id、别名、`+` 组合、
/// 历史 `_` 组合都能解析；未知臂直接报错。这里不再维护任何臂名常量表，
/// 新算子只要注册了别名就能进入 fitness 判定。
pub fn resolve_arm(registry: &OperatorRegistry, mode: &str) -> Result<ResolvedArm, String> {
    registry
        .resolve_arm(mode)
        .map_err(|err| format!("fitness 臂 {mode:?}: {err}"))
}

/// 默认参与排序的臂：能在注册表里解析的臂，按字典序。
///
/// 控制臂（如 `lora_null`）若没有注册别名，自然不在集合里；不需要在代码中
/// 写死控制臂名单。
pub fn resolvable_arms<'a>(
    registry: &OperatorRegistry,
    measurement: &'a FitnessMeasurement,
) -> Vec<&'a str> {
    measurement
        .arms
        .keys()
        .map(String::as_str)
        .filter(|mode| registry.resolve_arm(mode).is_ok())
        .collect()
}

#[cfg(test)]
mod tests;
