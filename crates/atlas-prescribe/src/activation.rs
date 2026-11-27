//! 通用激活矩阵比较域逻辑；输入由调用方提供，不采集或推断模型行为。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::coupling::linalg::singular_values;

/// 输入契约的 schema 标识。
pub const SCHEMA_ACTIVATION_COMPARISON_INPUT: &str = "atlas.activation_comparison_input/1";
/// 输出契约的 schema 标识。
pub const SCHEMA_ACTIVATION_COMPARISON: &str = "atlas.activation_comparison/1";

/// 显式声明两份矩阵逐行配对，并由样本 ID 验证行语义一致。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RowAlignment {
    /// 必须明确为 `same_sample_ids_same_order`。
    pub declaration: String,
    /// 左侧矩阵每一行对应的样本 ID。
    pub left_sample_ids: Vec<String>,
    /// 右侧矩阵每一行对应的样本 ID。
    pub right_sample_ids: Vec<String>,
}

/// 需要比较的两份激活矩阵及行对齐声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActivationComparisonInput {
    /// schema 标识。
    pub schema: String,
    /// 左侧矩阵，行是样本，列是特征。
    pub left: Vec<Vec<f64>>,
    /// 右侧矩阵，行是样本，列是特征。
    pub right: Vec<Vec<f64>>,
    /// 显式行对齐信息。
    pub row_alignment: RowAlignment,
    /// 输入来源声明；不得暗示未发生的模型采集。
    pub provenance: String,
}

/// 每个比较量的计算状态。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ComparisonStatus {
    /// 统计量成功计算。
    Computed,
    /// 输入结构或对齐声明无效。
    InvalidInput,
    /// 中心化后至少一侧无方差，统计量未定义。
    ZeroVariance,
    /// linalg helper 无法计算统计量。
    CalculationError,
}

/// 一个统计量及其独立状态。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct StatisticResult {
    /// 相似度；未定义或失败时为 `None`，绝不以 0 替代。
    pub similarity: Option<f64>,
    /// 原始统计量值（CKA 的 HSIC 分子、Procrustes 的核范数）。
    pub statistic: Option<f64>,
    /// 计算状态。
    pub status: ComparisonStatus,
    /// 状态说明；成功时为空。
    pub reason: Option<String>,
}

/// 线性 CKA 与正交 Procrustes 相似度的结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ActivationComparison {
    /// schema 标识。
    pub schema: String,
    /// 线性 CKA：`||XᵀY||²_F / (||XᵀX||_F ||YᵀY||_F)`，输入先按列中心化。
    pub linear_cka: StatisticResult,
    /// 最优正交映射的归一化核范数相似度，输入先按列中心化。
    pub procrustes: StatisticResult,
    /// 对输入来源的原样声明。
    pub provenance: String,
    /// 明确说明本结果只基于调用方输入，不代表模型行为已采集。
    pub provenance_declaration: String,
}

/// 计算线性 CKA 和正交 Procrustes 相似度。
///
/// 要求显式声明按相同样本 ID 同序逐行配对。返回结构化错误状态，不会伪造测量值。
pub fn compare_activations(input: &ActivationComparisonInput) -> ActivationComparison {
    let invalid = |reason: String| result(None, None, ComparisonStatus::InvalidInput, Some(reason));
    if input.schema != SCHEMA_ACTIVATION_COMPARISON_INPUT {
        let bad = invalid(format!("schema 应为 {SCHEMA_ACTIVATION_COMPARISON_INPUT}"));
        return output(input, bad.clone(), bad);
    }
    let alignment = &input.row_alignment;
    if alignment.declaration != "same_sample_ids_same_order" {
        let bad = invalid("必须声明 same_sample_ids_same_order 行对齐".into());
        return output(input, bad.clone(), bad);
    }
    if alignment.left_sample_ids.len() != alignment.right_sample_ids.len()
        || alignment.left_sample_ids != alignment.right_sample_ids
    {
        let bad = invalid("两侧样本 ID 必须逐行相同且顺序一致".into());
        return output(input, bad.clone(), bad);
    }
    let (rows, left_cols) = match matrix_shape(&input.left) {
        Ok(shape) => shape,
        Err(reason) => {
            let bad = invalid(format!("左矩阵：{reason}"));
            return output(input, bad.clone(), bad);
        }
    };
    let (right_rows, right_cols) = match matrix_shape(&input.right) {
        Ok(shape) => shape,
        Err(reason) => {
            let bad = invalid(format!("右矩阵：{reason}"));
            return output(input, bad.clone(), bad);
        }
    };
    if rows != right_rows || rows != alignment.left_sample_ids.len() {
        let bad = invalid("矩阵行数必须与彼此及样本 ID 数一致".into());
        return output(input, bad.clone(), bad);
    }
    if left_cols == 0 || right_cols == 0 {
        let bad = invalid("矩阵必须至少有一列".into());
        return output(input, bad.clone(), bad);
    }
    if input.left.iter().chain(&input.right).flatten().any(|v| !v.is_finite()) {
        let bad = invalid("矩阵含非有限值".into());
        return output(input, bad.clone(), bad);
    }

    let x = centered(&input.left, rows, left_cols);
    let y = centered(&input.right, rows, right_cols);
    let x_norm2 = frobenius_sq(&x);
    let y_norm2 = frobenius_sq(&y);
    if x_norm2 == 0.0 || y_norm2 == 0.0 {
        let zero = result(None, None, ComparisonStatus::ZeroVariance, Some("中心化后矩阵零方差".into()));
        return output(input, zero.clone(), zero);
    }

    let cross = cross_product(&x, &y, rows, left_cols, right_cols);
    let xx = cross_product(&x, &x, rows, left_cols, left_cols);
    let yy = cross_product(&y, &y, rows, right_cols, right_cols);
    let denom = (frobenius_sq(&xx) * frobenius_sq(&yy)).sqrt();
    let cka_stat = frobenius_sq(&cross);
    let cka = if denom == 0.0 || !denom.is_finite() || !cka_stat.is_finite() {
        result(None, None, ComparisonStatus::CalculationError, Some("CKA 数值溢出或归一化分母为零".into()))
    } else {
        result(Some((cka_stat / denom).clamp(0.0, 1.0)), Some(cka_stat), ComparisonStatus::Computed, None)
    };

    // Nuclear norm of XᵀY is the orthogonal Procrustes optimum.
    let procrustes = match singular_values(&cross, left_cols, right_cols) {
        Ok(values) => {
            let nuclear: f64 = values.iter().sum();
            let norm = (x_norm2 * y_norm2).sqrt();
            if !nuclear.is_finite() || !norm.is_finite() || norm == 0.0 {
                result(None, None, ComparisonStatus::CalculationError, Some("Procrustes 数值溢出或归一化分母为零".into()))
            } else {
                result(Some((nuclear / norm).clamp(0.0, 1.0)), Some(nuclear), ComparisonStatus::Computed, None)
            }
        }
        Err(reason) => result(None, None, ComparisonStatus::CalculationError, Some(reason)),
    };
    output(input, cka, procrustes)
}

fn output(input: &ActivationComparisonInput, linear_cka: StatisticResult, procrustes: StatisticResult) -> ActivationComparison {
    ActivationComparison {
        schema: SCHEMA_ACTIVATION_COMPARISON.to_string(),
        linear_cka,
        procrustes,
        provenance: input.provenance.clone(),
        provenance_declaration: "仅计算调用方提供的矩阵；本结果不声明真实模型行为已采集".into(),
    }
}

fn result(similarity: Option<f64>, statistic: Option<f64>, status: ComparisonStatus, reason: Option<String>) -> StatisticResult {
    StatisticResult { similarity, statistic, status, reason }
}

fn matrix_shape(matrix: &[Vec<f64>]) -> Result<(usize, usize), String> {
    let cols = matrix.first().map_or(0, Vec::len);
    if matrix.is_empty() { return Err("矩阵至少需要一行".into()); }
    if matrix.iter().any(|row| row.len() != cols) { return Err("矩阵各行列数必须一致".into()); }
    Ok((matrix.len(), cols))
}

fn centered(matrix: &[Vec<f64>], rows: usize, cols: usize) -> Vec<f64> {
    let means: Vec<f64> = (0..cols).map(|j| matrix.iter().map(|row| row[j]).sum::<f64>() / rows as f64).collect();
    matrix.iter().flat_map(|row| (0..cols).map(|j| row[j] - means[j])).collect()
}

fn cross_product(a: &[f64], b: &[f64], rows: usize, a_cols: usize, b_cols: usize) -> Vec<f64> {
    let mut out = vec![0.0; a_cols * b_cols];
    for i in 0..rows {
        for p in 0..a_cols {
            for q in 0..b_cols {
                out[p * b_cols + q] += a[i * a_cols + p] * b[i * b_cols + q];
            }
        }
    }
    out
}

fn frobenius_sq(matrix: &[f64]) -> f64 { matrix.iter().map(|v| v * v).sum() }

#[cfg(test)]
mod tests;
