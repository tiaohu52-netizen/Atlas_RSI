//! 相关性感知的方差合成核（T1-09 / K11）。
//!
//! 输入是若干条**分贡献**（每条是把某个上游量对一组来源的梯度），以及
//! 「来源 → 标准差」的全图索引。核按来源对逐对合成：
//!
//! `Var = Σ_i d_i² σ_i² + 2 Σ_{i<j} d_i d_j ρ(s_i, s_j) σ_i σ_j`
//!
//! 同源对（`s_i = s_j`）的 ρ 恒为 1，因此菱形 DAG 的两条路径只计一次交叉项
//! `2 d_1 d_2 σ²`，不会把同源误差当独立误差重复累加。
//!
//! **缺 ρ 不按 0 处理**：不同来源的对必须显式声明（或整体声明
//! [`CorrelationPolicy::Independent`]）；缺任何一对就返回
//! [`CorrelationError::MissingPair`]，调用方据此拒绝给方差，而不是静默假设独立。
//! 这正是共享 x 的两条分支再加一个 y、而 `cov(x, y)` 未声明时的行为。

use std::collections::BTreeMap;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// 一条声明的来源间相关系数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CorrelationEntry {
    /// 左来源名。
    pub left: String,
    /// 右来源名。
    pub right: String,
    /// 相关系数（必须在 `[-1, 1]`）。
    pub coefficient: f64,
}

/// 未声明成对相关性时采用的策略。
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CorrelationPolicy<'a> {
    /// 逐对查声明；缺对 ⇒ [`CorrelationError::MissingPair`]。
    Declared(&'a [CorrelationEntry]),
    /// 调用方**显式**声明所有不同来源彼此独立（ρ = 0）。
    Independent,
}

/// 合成失败：哪种来源/哪一对不满足前提。
#[derive(Debug, Clone, PartialEq)]
pub enum CorrelationError {
    /// 某个来源没有标准差。
    MissingSource(String),
    /// 某个来源的标准差不是非负有限值。
    SourceNotFinite(String),
    /// 不同来源之间缺相关系数声明。
    MissingPair(String, String),
    /// 声明的相关系数不是 `[-1, 1]` 内的有限值。
    CoefficientInvalid(String, String),
    /// 声明的相关结构给出负方差（不自洽）。
    NegativeVariance(f64),
    /// 方差不是有限值（相关结构或标准差溢出）。
    NonFiniteVariance(f64),
}

impl CorrelationError {
    /// 给调用方直接展示的原因串。
    pub fn reason(&self) -> String {
        match self {
            CorrelationError::MissingSource(source) => {
                format!("correlation_source_missing: 来源 `{source}` 没有标准差")
            }
            CorrelationError::SourceNotFinite(source) => format!(
                "correlation_source_not_finite: 来源 `{source}` 的标准差不是非负有限值"
            ),
            CorrelationError::MissingPair(left, right) => format!(
                "correlation_pair_missing: 来源 `{left}` 与 `{right}` 的相关性未声明；不按 0 处理"
            ),
            CorrelationError::CoefficientInvalid(left, right) => format!(
                "correlation_coefficient_invalid: 来源 `{left}` 与 `{right}` 的相关系数不在 [-1,1]"
            ),
            CorrelationError::NegativeVariance(variance) => {
                format!("negative_variance: 相关结构给出负方差 {variance}；不开根")
            }
            CorrelationError::NonFiniteVariance(variance) => {
                format!("non_finite_variance: 相关结构给出非有限方差 {variance}")
            }
        }
    }

    /// 缺对错误的两个来源名（供调用方登记 `undeclared_pairs`）。
    pub fn missing_pair(&self) -> Option<(&str, &str)> {
        match self {
            CorrelationError::MissingPair(left, right) => Some((left, right)),
            _ => None,
        }
    }
}

fn coefficient_for(
    entries: &[CorrelationEntry],
    left: &str,
    right: &str,
) -> Option<f64> {
    entries
        .iter()
        .find(|entry| {
            (entry.left == left && entry.right == right)
                || (entry.left == right && entry.right == left)
        })
        .map(|entry| entry.coefficient)
}

/// 合成方差。
///
/// `terms` 的每一条是一个分支对来源的梯度（来源名 → 偏导）；同一个来源在
/// 多条分支里出现时，交叉项由同源对（ρ=1）自然计入。`sds` 是来源标准差的全图
/// 索引：上游继承来的来源也必须在这里，缺了就是 [`CorrelationError::MissingSource`]。
pub fn combine_variance(
    terms: &[&BTreeMap<String, f64>],
    sds: &BTreeMap<String, f64>,
    policy: CorrelationPolicy<'_>,
) -> Result<f64, CorrelationError> {
    // 扁平化成带标准差的贡献项；同一条 term 内与跨 term 的对一视同仁。
    let mut contributions: Vec<(&str, f64, f64)> = Vec::new();
    for &term in terms {
        for (source, derivative) in term {
            if !derivative.is_finite() {
                return Err(CorrelationError::SourceNotFinite(source.clone()));
            }
            if *derivative == 0.0 {
                continue;
            }
            let Some(sd) = sds.get(source) else {
                return Err(CorrelationError::MissingSource(source.clone()));
            };
            if !sd.is_finite() || *sd < 0.0 {
                return Err(CorrelationError::SourceNotFinite(source.clone()));
            }
            contributions.push((source.as_str(), *derivative, *sd));
        }
    }

    let mut variance = 0.0;
    for (index, &(left_source, left_derivative, left_sd)) in contributions.iter().enumerate() {
        variance += left_derivative * left_derivative * left_sd * left_sd;
        for &(right_source, right_derivative, right_sd) in contributions.iter().skip(index + 1) {
            let rho = if left_source == right_source {
                1.0
            } else {
                match policy {
                    CorrelationPolicy::Independent => 0.0,
                    CorrelationPolicy::Declared(entries) => {
                        let Some(rho) = coefficient_for(entries, left_source, right_source) else {
                            return Err(CorrelationError::MissingPair(
                                left_source.to_string(),
                                right_source.to_string(),
                            ));
                        };
                        if !rho.is_finite() || !(-1.0..=1.0).contains(&rho) {
                            return Err(CorrelationError::CoefficientInvalid(
                                left_source.to_string(),
                                right_source.to_string(),
                            ));
                        }
                        rho
                    }
                }
            };
            variance +=
                2.0 * left_derivative * right_derivative * rho * left_sd * right_sd;
        }
    }

    if !variance.is_finite() {
        return Err(CorrelationError::NonFiniteVariance(variance));
    }
    if variance < 0.0 {
        return Err(CorrelationError::NegativeVariance(variance));
    }
    Ok(variance)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn term(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs
            .iter()
            .map(|(source, derivative)| (source.to_string(), *derivative))
            .collect()
    }

    fn sds(pairs: &[(&str, f64)]) -> BTreeMap<String, f64> {
        pairs
            .iter()
            .map(|(source, sd)| (source.to_string(), *sd))
            .collect()
    }

    /// 菱形：x→a 与 x→b 再相加；同源交叉项只计一次。
    /// Var = (2 + 3)² · 1² = 25，不是 2² + 3² = 13。
    #[test]
    fn diamond_shares_one_source_without_double_counting() {
        let left = term(&[("x", 2.0)]);
        let right = term(&[("x", 3.0)]);
        let variance = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0)]),
            CorrelationPolicy::Declared(&[]),
        )
        .unwrap();
        assert!((variance - 25.0).abs() < 1e-12, "{variance}");
    }

    /// 共享 x 的两分支再引入 y，而 cov(x,y) 未声明：不得静默按 0。
    #[test]
    fn shared_x_plus_y_without_covariance_is_rejected() {
        let left = term(&[("x", 1.0)]);
        let right = term(&[("x", 1.0), ("y", 1.0)]);
        let error = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0), ("y", 1.0)]),
            CorrelationPolicy::Declared(&[]),
        )
        .unwrap_err();
        assert_eq!(
            error,
            CorrelationError::MissingPair("x".to_string(), "y".to_string())
        );
        assert!(error.reason().contains("不按 0"));
    }

    /// 同一形状，显式声明 ρ(x,y)=0：Var = (1+1)² + 1² = 5。
    #[test]
    fn declared_zero_covariance_matches_the_hand_value() {
        let left = term(&[("x", 1.0)]);
        let right = term(&[("x", 1.0), ("y", 1.0)]);
        let entries = vec![CorrelationEntry {
            left: "x".into(),
            right: "y".into(),
            coefficient: 0.0,
        }];
        let variance = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0), ("y", 1.0)]),
            CorrelationPolicy::Declared(&entries),
        )
        .unwrap();
        assert!((variance - 5.0).abs() < 1e-12, "{variance}");
    }

    /// ρ(x,y)=0.5：Var = 4 + 1 + 2·(1+1)·1·0.5 = 7。
    #[test]
    fn declared_positive_covariance_adds_the_cross_term() {
        let left = term(&[("x", 1.0)]);
        let right = term(&[("x", 1.0), ("y", 1.0)]);
        let entries = vec![CorrelationEntry {
            left: "x".into(),
            right: "y".into(),
            coefficient: 0.5,
        }];
        let variance = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0), ("y", 1.0)]),
            CorrelationPolicy::Declared(&entries),
        )
        .unwrap();
        assert!((variance - 7.0).abs() < 1e-12, "{variance}");
    }

    /// 显式整体独立：同一形状给出 5，不需要逐对声明。
    #[test]
    fn explicit_independence_policy_is_honoured() {
        let left = term(&[("x", 1.0)]);
        let right = term(&[("x", 1.0), ("y", 1.0)]);
        let variance = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0), ("y", 1.0)]),
            CorrelationPolicy::Independent,
        )
        .unwrap();
        assert!((variance - 5.0).abs() < 1e-12, "{variance}");
    }

    #[test]
    fn unknown_source_and_bad_coefficient_are_named() {
        let left = term(&[("x", 1.0)]);
        let error = combine_variance(
            &[&left],
            &sds(&[]),
            CorrelationPolicy::Declared(&[]),
        )
        .unwrap_err();
        assert_eq!(error, CorrelationError::MissingSource("x".to_string()));

        let left = term(&[("x", 1.0)]);
        let right = term(&[("y", 1.0)]);
        let entries = vec![CorrelationEntry {
            left: "x".into(),
            right: "y".into(),
            coefficient: 2.0,
        }];
        let error = combine_variance(
            &[&left, &right],
            &sds(&[("x", 1.0), ("y", 1.0)]),
            CorrelationPolicy::Declared(&entries),
        )
        .unwrap_err();
        assert_eq!(
            error,
            CorrelationError::CoefficientInvalid("x".to_string(), "y".to_string())
        );
    }
}
