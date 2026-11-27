//! 执行面状态与内禀维数 / 种群收敛求值器。

use super::arith::{mean_pairwise_cka, pairwise_cka_values, sample_std, twonn_fit, twonn_mle, twonn_mu};
use super::types::*;
use crate::{SCHEMA_REPRESENTATION_GEOMETRY, SCHEMA_REPRESENTATION_GEOMETRY_REQUEST};

// ---------------------------------------------------------------------------
// 执行面状态
// ---------------------------------------------------------------------------

/// 诚实执行状态：注入矩阵仍可算几何估计量；无前向且无注入 ⇒ `NeedsBackend`。
pub fn activation_status(has_forward: bool, has_injected: bool) -> GeometryStatus {
    match (has_forward, has_injected) {
        (true, _) => GeometryStatus::Ready,
        (false, true) => GeometryStatus::Ready,
        (false, false) => GeometryStatus::NeedsBackend {
            missing: "L2 activation-measurement edge (model forward to generate activations)".into(),
            would_reach: "TwoNN ID / population convergence / relative-rep stitching on real activations".into(),
            already_computed: "contract + arithmetic primitives + synthetic-only closed-form controls (defined)".into(),
        },
    }
}

// ---------------------------------------------------------------------------
// 求值器
// ---------------------------------------------------------------------------

pub(super) fn needs_backend_status() -> GeometryStatus {
    activation_status(false, false)
}

pub(super) fn provenance(request: &RepresentationGeometryRequest, estimator: &str) -> String {
    format!(
        "synthetic-only; caller-supplied injected activations; no model forward was run; estimator={estimator}; source={}",
        request.provenance
    )
}

pub(super) fn reading(
    operation: GeometryOperation,
    quantity: &'static str,
    value: Option<f64>,
    reference: GeometryReference,
    uncertainty: GeometryUncertainty,
    status: GeometryStatus,
    provenance: String,
    unit: &'static str,
) -> Reading {
    Reading {
        schema: SCHEMA_REPRESENTATION_GEOMETRY.into(),
        operation,
        quantity: quantity.into(),
        value,
        reference,
        uncertainty,
        provenance,
        status,
        unit: unit.into(),
        reason: None,
        intrinsic_dimension: None,
        convergence: None,
        stitch: None,
    }
}

/// 内禀维数求值器。
pub fn evaluate_intrinsic_dimension(request: &RepresentationGeometryRequest) -> Reading {
    let operation = GeometryOperation::IntrinsicDimension;
    let quantity = "intrinsic_dimension";
    let unit = "dimensionless";
    let prov = provenance(request, "TwoNN (Facco 2017) + MLE cross-check");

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
    let matrix = match &request.activations {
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
    let discard = match request.discard {
        Some(discard) if discard.is_finite() && discard > 0.0 && discard < 1.0 => discard,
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
            .with_reason_option("discard 必须为 (0,1) 的有限值".into())
        }
    };
    let mu = match twonn_mu(matrix) {
        Some(mu) => mu,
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
            .with_reason_option("TwoNN 不可识别：样本不足、距离退化或输入含非有限值".into())
        }
    };
    let estimate = match twonn_fit(&mu, discard) {
        Some(estimate) => estimate,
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
            .with_reason_option("TwoNN 拟合失败：mu 点数不足或斜率未定义".into())
        }
    };
    let mle = twonn_mle(&mu);
    let detail = IntrinsicDimensionReading {
        estimate: Some(estimate),
        mle,
        n_input_points: matrix.len(),
        n_points: mu.len(),
        discard,
        unit: unit.into(),
    };
    reading(
        operation,
        quantity,
        Some(estimate),
        GeometryReference::Missing,
        GeometryUncertainty::Undetermined,
        GeometryStatus::Ready,
        prov,
        unit,
    )
    .with_intrinsic_dimension(detail)
}

/// 种群收敛求值器。
pub fn evaluate_convergence(request: &RepresentationGeometryRequest) -> Reading {
    let operation = GeometryOperation::Convergence;
    let quantity = "convergence";
    let unit = "dimensionless";
    let prov = provenance(
        request,
        "mean pairwise linear CKA (Kornblith 2019, reuse-as-edge) + baseline-relative gain (Huh 2024)",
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
    let population = match &request.population {
        Some(population) => population,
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
    if population.len() < 2 {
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
        .with_reason_option("种群至少需要 2 个模型矩阵".into());
    }
    let pairwise = pairwise_cka_values(population);
    let mean = mean_pairwise_cka(population);
    let baseline_mean = request
        .baseline_population
        .as_ref()
        .and_then(|population| mean_pairwise_cka(population));
    let convergence_gain = match (mean, baseline_mean) {
        (Some(mean), Some(baseline)) => Some(mean - baseline),
        _ => None,
    };
    let population_std = sample_std(&pairwise);
    let expected_pairs = population.len() * (population.len() - 1) / 2;
    let reference_kind = if baseline_mean.is_some() {
        "baseline"
    } else if request.null_band.is_some() {
        "null_band"
    } else {
        "missing"
    };
    let reference = if let Some(baseline) = baseline_mean {
        GeometryReference::Baseline(baseline)
    } else if let Some(null_band) = request.null_band {
        GeometryReference::NullBand(null_band)
    } else {
        GeometryReference::Missing
    };
    let uncertainty = match request.standard_error {
        Some(se) if se.is_finite() && se >= 0.0 => GeometryUncertainty::StandardError(se),
        _ => GeometryUncertainty::Undetermined,
    };
    let status = if mean.is_some() {
        GeometryStatus::Ready
    } else {
        GeometryStatus::Undetermined
    };
    let note = if baseline_mean.is_none() {
        Some("收敛增益须相对 s=0 独立基线；缺基线时不相对置换零带计算增益（JL confound）".into())
    } else {
        None
    };
    let detail = ConvergenceReading {
        mean_pairwise_cka: mean,
        pairwise_cka: pairwise.clone(),
        n_pairs: pairwise.len(),
        expected_pairs,
        population_std,
        baseline_mean_pairwise_cka: baseline_mean,
        convergence_gain,
        null_band: request.null_band,
        reference_kind: reference_kind.into(),
        n_models: population.len(),
        unit: unit.into(),
        note,
    };
    let reason = if mean.is_none() {
        Some("种群收敛不可识别：行数不一致、模型数不足或成对 CKA 未定义".into())
    } else if pairwise.len() < expected_pairs {
        Some("部分成对 CKA 未定义（行数不一致或零方差），均值只覆盖有效对".into())
    } else {
        None
    };
    let mut result = reading(
        operation,
        quantity,
        mean,
        reference,
        uncertainty,
        status,
        prov,
        unit,
    )
    .with_convergence(detail);
    result.reason = reason;
    result
}
