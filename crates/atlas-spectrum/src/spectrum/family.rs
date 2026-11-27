//! 闭式图族核对与 Fiedler 向量符号规约。

use super::graph::Weighted;
use super::power::norm;
use super::types::{FamilyDecl, SpectrumError};

/// 闭式图族核对与 λ₂。
pub(super) fn closed_form_family(
    weighted: &Weighted,
    family: &FamilyDecl,
    convention: &str,
) -> Result<(f64, Option<Vec<f64>>, String), SpectrumError> {
    let n = weighted.node_ids.len();
    if family.n != n {
        return Err(SpectrumError::undetermined(format!(
            "family_size_mismatch: 声明 family.n={} 但图有 {n} 个节点",
            family.n
        )));
    }
    if !family.weight.is_finite() || family.weight <= 0.0 {
        return Err(SpectrumError::undetermined(
            "family_weight_invalid: family.weight 必须是正有限数（零权图族退化）",
        ));
    }
    let w = family.weight;
    let tolerance = (w.abs() * 1e-12).max(1e-15);
    for i in 0..n {
        for j in (i + 1)..n {
            let present = weighted.w[i][j] > 0.0;
            let expected = match family.kind.as_str() {
                "path" | "cycle" | "complete" | "star" => {
                    // 由度序列与边数核对，这里先检查权重一致性。
                    !present || (weighted.w[i][j] - w).abs() <= tolerance
                }
                other => {
                    return Err(SpectrumError::undetermined(format!(
                        "family_unknown: 图族 `{other}` 未登记（path / cycle / complete / star）"
                    )))
                }
            };
            if !expected {
                return Err(SpectrumError::undetermined(format!(
                    "family_weight_mismatch: 边 ({}, {}) 的权重 {} 与声明的统一权重 {w} 不一致",
                    weighted.node_ids[i], weighted.node_ids[j], weighted.w[i][j]
                )));
            }
        }
    }
    let edge_count: usize = (0..n)
        .map(|i| {
            (0..n)
                .filter(|j| i < *j && weighted.w[i][*j] > 0.0)
                .count()
        })
        .sum();
    let degree_multiset: Vec<usize> = weighted
        .degrees
        .iter()
        .map(|d| (d / w).round() as usize)
        .collect();
    let mut sorted_degrees = degree_multiset.clone();
    sorted_degrees.sort_unstable();
    let expected = match family.kind.as_str() {
        "path" => {
            if n < 2 {
                return Err(SpectrumError::undetermined(
                    "path_too_small: path 至少需要 2 个节点",
                ));
            }
            let mut degrees = vec![2usize; n];
            degrees[0] = 1;
            degrees[n - 1] = 1;
            if n == 2 {
                degrees = vec![1, 1];
            }
            degrees.sort_unstable();
            if sorted_degrees != degrees || edge_count != n - 1 || weighted.components != 1 {
                return Err(SpectrumError::undetermined(
                    "family_mismatch: 度序列 / 边数 / 连通性与 path 不一致",
                ));
            }
            let lambda2 = match convention {
                "combinatorial" => 2.0 * w * (1.0 - (std::f64::consts::PI / n as f64).cos()),
                "normalized_sym" => 1.0 - (std::f64::consts::PI / (n - 1) as f64).cos(),
                other => {
                    return Err(SpectrumError::undetermined(format!(
                        "convention_unknown: 拉普拉斯约定 `{other}` 未登记"
                    )))
                }
            };
            let fiedler = match convention {
                "combinatorial" => Some(
                    (0..n)
                        .map(|i| {
                            (std::f64::consts::PI * (i as f64 + 0.5) / n as f64).cos()
                        })
                        .collect::<Vec<f64>>(),
                ),
                "normalized_sym" => Some(
                    (0..n)
                        .map(|i| (std::f64::consts::PI * i as f64 / (n - 1) as f64).cos())
                        .collect::<Vec<f64>>(),
                ),
                _ => None,
            };
            (lambda2, fiedler, "path".to_string())
        }
        "cycle" => {
            if n < 3 {
                return Err(SpectrumError::undetermined(
                    "cycle_too_small: cycle 至少需要 3 个节点",
                ));
            }
            if sorted_degrees != vec![2usize; n] || edge_count != n || weighted.components != 1 {
                return Err(SpectrumError::undetermined(
                    "family_mismatch: 度序列 / 边数 / 连通性与 cycle 不一致",
                ));
            }
            let lambda2 = match convention {
                "combinatorial" => 2.0 * w * (1.0 - (2.0 * std::f64::consts::PI / n as f64).cos()),
                "normalized_sym" => 1.0 - (2.0 * std::f64::consts::PI / n as f64).cos(),
                other => {
                    return Err(SpectrumError::undetermined(format!(
                        "convention_unknown: 拉普拉斯约定 `{other}` 未登记"
                    )))
                }
            };
            // λ₂ 重数为 2（cos 与 sin），Fiedler 向量不唯一。
            (lambda2, None, "cycle".to_string())
        }
        "complete" => {
            if n < 2 {
                return Err(SpectrumError::undetermined(
                    "complete_too_small: complete 至少需要 2 个节点",
                ));
            }
            if sorted_degrees != vec![n - 1; n]
                || edge_count != n * (n - 1) / 2
                || weighted.components != 1
            {
                return Err(SpectrumError::undetermined(
                    "family_mismatch: 度序列 / 边数 / 连通性与 complete 不一致",
                ));
            }
            let lambda2 = match convention {
                "combinatorial" => n as f64 * w,
                "normalized_sym" => n as f64 / (n - 1) as f64,
                other => {
                    return Err(SpectrumError::undetermined(format!(
                        "convention_unknown: 拉普拉斯约定 `{other}` 未登记"
                    )))
                }
            };
            // λ₂ 重数 n-1。
            (lambda2, None, "complete".to_string())
        }
        "star" => {
            if n < 2 {
                return Err(SpectrumError::undetermined(
                    "star_too_small: star 至少需要 2 个节点",
                ));
            }
            let mut degrees = vec![1usize; n];
            degrees[0] = n - 1;
            degrees.sort_unstable();
            if sorted_degrees != degrees || edge_count != n - 1 || weighted.components != 1 {
                return Err(SpectrumError::undetermined(
                    "family_mismatch: 度序列 / 边数 / 连通性与 star 不一致",
                ));
            }
            let lambda2 = match convention {
                "combinatorial" => w,
                "normalized_sym" => 1.0,
                other => {
                    return Err(SpectrumError::undetermined(format!(
                        "convention_unknown: 拉普拉斯约定 `{other}` 未登记"
                    )))
                }
            };
            // n >= 3 时 λ₂ 重数 n-2；n = 2 时 star 退化为 path，λ₂ 简单。
            let fiedler = if n == 2 && convention == "combinatorial" {
                Some(vec![1.0, -1.0])
            } else {
                None
            };
            (lambda2, fiedler, "star".to_string())
        }
        other => {
            return Err(SpectrumError::undetermined(format!(
                "family_unknown: 图族 `{other}` 未登记（path / cycle / complete / star）"
            )))
        }
    };
    Ok(expected)
}

pub(super) fn normalize_fiedler(vector: &[f64], degrees: &[f64]) -> (Vec<f64>, &'static str) {
    let mut x = vector.to_vec();
    let norm = norm(&x);
    if norm > 0.0 {
        for value in &mut x {
            *value /= norm;
        }
    }
    let weighted_sum: f64 = x.iter().zip(degrees).map(|(a, d)| a * d).sum();
    if weighted_sum > 0.0 {
        (x, "volume_weighted_positive：符号由度加权定，与标签无关")
    } else if weighted_sum < 0.0 {
        for value in &mut x {
            *value = -*value;
        }
        (x, "volume_weighted_positive：符号由度加权定，与标签无关")
    } else {
        (x, "sign_ambiguous：度加权和为 0，符号规约失效（对称图常见）")
    }
}
