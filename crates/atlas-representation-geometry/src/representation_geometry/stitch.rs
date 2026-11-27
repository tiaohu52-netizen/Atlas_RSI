//! 相对表征零样本缝合求值器。

use super::arith::{r2_score, relative_rep, ridge_fit_predict};
use super::eval::{needs_backend_status, provenance, reading};
use super::types::*;
use crate::SCHEMA_REPRESENTATION_GEOMETRY_REQUEST;

fn valid_row_alignment(alignment: &RowAlignment, left_rows: usize, right_rows: usize) -> bool {
    alignment.declaration == "same_sample_ids_same_order"
        && alignment.left_sample_ids == alignment.right_sample_ids
        && alignment.left_sample_ids.len() == left_rows
        && alignment.right_sample_ids.len() == right_rows
}

fn gather_rows(matrix: &[Vec<f64>], indices: &[usize]) -> Option<Vec<Vec<f64>>> {
    if indices.is_empty() {
        return None;
    }
    indices
        .iter()
        .map(|&index| matrix.get(index).cloned())
        .collect()
}

fn gather_values(values: &[f64], indices: &[usize]) -> Option<Vec<f64>> {
    if indices.is_empty() {
        return None;
    }
    indices
        .iter()
        .map(|&index| values.get(index).copied())
        .collect()
}

fn mean_abs_diff(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    Some(a.iter().zip(b.iter()).map(|(u, v)| (u - v).abs()).sum::<f64>() / a.len() as f64)
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    Some(
        a.iter()
            .zip(b.iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f64, f64::max),
    )
}

fn max_matrix_abs_diff(a: &[Vec<f64>], b: &[Vec<f64>]) -> Option<f64> {
    if a.len() != b.len() || a.is_empty() {
        return None;
    }
    let mut max = 0.0_f64;
    let mut found = false;
    for (left, right) in a.iter().zip(b.iter()) {
        if left.len() != right.len() {
            return None;
        }
        for (u, v) in left.iter().zip(right.iter()) {
            let diff = (u - v).abs();
            if diff > max {
                max = diff;
            }
            found = true;
        }
    }
    if found {
        Some(max)
    } else {
        None
    }
}


/// 相对表征零样本缝合求值器。
pub fn evaluate_stitch(request: &RepresentationGeometryRequest) -> Reading {
    let operation = GeometryOperation::Stitch;
    let quantity = "stitch";
    let unit = "dimensionless";
    let prov = provenance(
        request,
        "relative representation (Moschella 2023) + ridge readout + R2",
    );

    if request.schema != SCHEMA_REPRESENTATION_GEOMETRY_REQUEST {
        return reading(
            operation,
            quantity,
            None,
            GeometryReference::Missing,
            GeometryUncertainty::Undetermined,
            GeometryStatus::Missing,
            prov,
            unit,
        )
        .with_reason_option(format!("schema 应为 {SCHEMA_REPRESENTATION_GEOMETRY_REQUEST}"));
    }
    let left = match &request.activations_a {
        Some(matrix) => matrix,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                needs_backend_status(),
                prov,
                unit,
            )
        }
    };
    let right = match &request.activations_b {
        Some(matrix) => matrix,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                needs_backend_status(),
                prov,
                unit,
            )
        }
    };
    let anchors = match &request.anchor_idx {
        Some(indices) if !indices.is_empty() => indices,
        _ => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("缺少 anchor 索引".into())
        }
    };
    let target = match &request.target {
        Some(target) if !target.is_empty() => target,
        _ => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("缺少 readout 目标".into())
        }
    };
    let split = match &request.split {
        Some(split) => split,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("缺少 train/test 划分".into())
        }
    };
    let lambda = match request.ridge_lambda {
        Some(lambda) if lambda.is_finite() && lambda >= 0.0 => lambda,
        _ => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Undetermined,
                prov,
                unit,
            )
            .with_reason_option("ridge_lambda 必须为非负有限值".into())
        }
    };
    let alignment = match &request.row_alignment {
        Some(alignment) => alignment,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("缺少 row_alignment 声明".into())
        }
    };
    if !valid_row_alignment(alignment, left.len(), right.len()) {
        return reading(
            operation,
            quantity,
            None,
            GeometryReference::Missing,
            GeometryUncertainty::Undetermined,
            GeometryStatus::Missing,
            prov,
            unit,
        )
        .with_reason_option(
            "row_alignment 声明无效：必须为 same_sample_ids_same_order 且与两侧行数一致".into(),
        );
    }
    let left_rep = match relative_rep(left, anchors) {
        Some(rep) => rep,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Undetermined,
                prov,
                unit,
            )
            .with_reason_option("相对表征编码失败：矩阵退化或 anchor 越界".into())
        }
    };
    let right_rep = match relative_rep(right, anchors) {
        Some(rep) => rep,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Undetermined,
                prov,
                unit,
            )
            .with_reason_option("相对表征编码失败：矩阵退化或 anchor 越界".into())
        }
    };
    let left_train = match gather_rows(&left_rep, &split.train) {
        Some(rows) => rows,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("train 划分缺失或越界".into())
        }
    };
    let target_train = match gather_values(target, &split.train) {
        Some(values) => values,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("train 划分缺失或越界".into())
        }
    };
    let left_test = match gather_rows(&left_rep, &split.test) {
        Some(rows) => rows,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("test 划分缺失或越界".into())
        }
    };
    let right_test = match gather_rows(&right_rep, &split.test) {
        Some(rows) => rows,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("test 划分缺失或越界".into())
        }
    };
    let target_test = match gather_values(target, &split.test) {
        Some(values) => values,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Missing,
                prov,
                unit,
            )
            .with_reason_option("test 划分缺失或越界".into())
        }
    };
    let pred_within = match ridge_fit_predict(&left_train, &target_train, &left_test, lambda) {
        Some(pred) => pred,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Undetermined,
                prov,
                unit,
            )
            .with_reason_option("ridge readout 不可解：秩亏或输入不一致".into())
        }
    };
    let pred_stitch = match ridge_fit_predict(&left_train, &target_train, &right_test, lambda) {
        Some(pred) => pred,
        None => {
            return reading(
                operation,
                quantity,
                None,
                GeometryReference::Missing,
                GeometryUncertainty::Undetermined,
                GeometryStatus::Undetermined,
                prov,
                unit,
            )
            .with_reason_option("ridge readout 不可解：秩亏或输入不一致".into())
        }
    };
    let r2_within = r2_score(&target_test, &pred_within);
    let r2_stitch = r2_score(&target_test, &pred_stitch);
    let prediction_gap = mean_abs_diff(&pred_within, &pred_stitch);
    let max_prediction_gap = max_abs_diff(&pred_within, &pred_stitch);
    let relative_distortion = max_matrix_abs_diff(&left_test, &right_test);
    let status = if r2_stitch.is_some() {
        GeometryStatus::Ready
    } else {
        GeometryStatus::Undetermined
    };
    let reference = match r2_within {
        Some(value) => GeometryReference::ClosedForm(value),
        None => GeometryReference::Missing,
    };
    let detail = StitchReading {
        r2_within,
        r2_stitch,
        prediction_gap,
        max_prediction_gap,
        relative_distortion,
        isometry_required: true,
        n_anchors: anchors.len(),
        n_train: split.train.len(),
        n_test: split.test.len(),
        ridge_lambda: lambda,
        unit: unit.into(),
    };
    let reason = if r2_stitch.is_none() {
        Some("缝合 R² 未定义：测试目标零方差或 readout 不可解".into())
    } else if relative_distortion.map_or(false, |distortion| distortion > 1e-9) {
        Some("非等距变换：相对表征失真 > 0，缝合 R² 可能低于 within 甚至为负（如实报）".into())
    } else {
        None
    };
    let mut result = reading(
        operation,
        quantity,
        r2_stitch,
        reference,
        GeometryUncertainty::Undetermined,
        status,
        prov,
        unit,
    )
    .with_stitch(detail);
    result.reason = reason;
    result
}

impl Reading {
    pub(super) fn with_reason_option(mut self, reason: String) -> Self {
        self.reason = Some(reason);
        self
    }
}
