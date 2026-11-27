//! 三个 operation 的求值器与读数构造。

use super::arith::{apply_affine, convergence_layer, fit_affine, layer_metrics, logit_lens};
use super::types::*;

/// 读数 provenance 的前缀：默认 synthetic-only；调用方显式声明非合成时如实回显。
///
/// 本 crate 从不把 synthetic-only 升级为 `real_evidence`；前缀只反映调用方的声明。
fn synthetic_prefix(request: &LayerwisePredictionRequest) -> &'static str {
    match request.provenance.as_ref() {
        Some(p) if !p.synthetic_only => "declared-non-synthetic;",
        _ => "synthetic-only;",
    }
}

/// 回显声明的溯源（source / seed / synthetic_only）。
fn declared_provenance(request: &LayerwisePredictionRequest) -> String {
    match request.provenance.as_ref() {
        Some(p) => format!(
            "; source={}; seed={}; synthetic_only={}",
            p.source,
            p.seed.map(|s| s.to_string()).unwrap_or_else(|| "none".into()),
            p.synthetic_only
        ),
        None => String::new(),
    }
}

/// 构造读数骨架。
fn reading(
    quantity: &str,
    value: Option<Payload>,
    reference: Reference,
    uncertainty: Uncertainty,
    provenance: String,
    status: Status,
    unit: &str,
) -> Reading {
    Reading {
        schema: KIND.into(),
        quantity: quantity.into(),
        value,
        reference,
        uncertainty,
        provenance,
        status,
        unit: unit.into(),
        layers: None,
        affine: None,
        earliest_layer: None,
        no_layer_reason: None,
        reason: None,
    }
}

/// `layerwise_prediction.logit_lens`：声明 unembedding + 站点 ⇒ 逐层 KL / top1。
///
/// 无 final 参照 ⇒ `Reference::Missing`、`Status::Undetermined`（不补 0、不补最后一层）。
pub fn evaluate_logit_lens(
    request: &LayerwisePredictionRequest,
) -> Result<Reading, LayerwisePredictionError> {
    let unembedding = request.unembedding.as_ref().ok_or_else(|| {
        LayerwisePredictionError::needs_backend(
            "unembedding_missing: no declared unembedding matrix/bias; this crate does not infer one from a model name",
        )
    })?;
    let sites = request.sites.as_ref().ok_or_else(|| {
        LayerwisePredictionError::needs_backend(
            "hidden_states_missing: no declared hidden-state witness; this crate does not run a forward pass",
        )
    })?;
    if sites.is_empty() {
        return Err(LayerwisePredictionError::missing(
            "sites_empty: logit lens needs at least one declared site",
        ));
    }
    let final_logits = request.final_reference.as_ref().map(|f| f.logits.as_slice());
    let mut layers = Vec::with_capacity(sites.len());
    let mut kl_sum = 0.0;
    let mut compared = 0usize;
    for (index, site) in sites.iter().enumerate() {
        if site.hidden.is_empty() {
            return Err(LayerwisePredictionError::missing(format!(
                "site[{index}]_empty: hidden states are empty"
            )));
        }
        let mut lens_logits = Vec::with_capacity(site.hidden.len());
        for (row, hidden) in site.hidden.iter().enumerate() {
            let logits = logit_lens(hidden, &unembedding.matrix, &unembedding.bias).map_err(
                |error| {
                    LayerwisePredictionError::undetermined(format!("site[{index}] row {row}: {error}"))
                },
            )?;
            lens_logits.push(logits);
        }
        if let Some(final_rows) = final_logits {
            let metrics = layer_metrics(final_rows, &lens_logits, index).map_err(|error| {
                LayerwisePredictionError::undetermined(format!("site[{index}]: {error}"))
            })?;
            kl_sum += metrics.mean_kl;
            compared += 1;
            layers.push(metrics);
        }
    }
    let bootstrap_requested = request.bootstrap.is_some();
    let mut provenance = format!(
        "{} estimator=logit_lens; sites={}; unembedding={}; final_reference={}{}",
        synthetic_prefix(request),
        sites.len(),
        unembedding.matrix_ref,
        if final_logits.is_some() { "present" } else { "missing" },
        if bootstrap_requested {
            "; bootstrap_ci_requested_but_not_implemented"
        } else {
            ""
        },
    );
    provenance.push_str(&declared_provenance(request));
    if compared == 0 {
        return Ok(reading(
            "logit_lens",
            None,
            Reference::Missing,
            Uncertainty::Undetermined,
            provenance,
            Status::Undetermined,
            "nats",
        )
        .with_reason(
            "final_reference_missing: lens logits were decoded but no final distribution was declared, so KL/top1 and convergence are undetermined",
        ));
    }
    let mean_kl = kl_sum / compared as f64;
    let uncertainty = if bootstrap_requested {
        Uncertainty::Undetermined
    } else {
        Uncertainty::Exact
    };
    let mut result = reading(
        "logit_lens",
        Some(Payload::Scalar(mean_kl)),
        Reference::FinalDistribution,
        uncertainty,
        provenance,
        Status::Ready,
        "nats",
    );
    result.layers = Some(layers);
    if bootstrap_requested {
        result.reason = Some(
            "bootstrap_ci_not_implemented: the point estimate is exact but no CI bound is computed; precision is undetermined"
                .into(),
        );
    }
    Ok(result)
}

/// `layerwise_prediction.tuned_lens`：校准划分拟合仿射 lens，评估划分上算 held-out KL / top1。
///
/// 缺校准划分 ⇒ `NeedsBackend`；奇异 Gram / 非有限 ⇒ `Undetermined`。
pub fn evaluate_tuned_lens(
    request: &LayerwisePredictionRequest,
) -> Result<Reading, LayerwisePredictionError> {
    let calibration = request.calibration.as_ref().ok_or_else(|| {
        LayerwisePredictionError::needs_backend(
            "calibration_split_missing: tuned lens needs a declared calibration/evaluation split; this crate does not split on its own",
        )
    })?;
    if calibration.cal.hidden.is_empty() {
        return Err(LayerwisePredictionError::missing(
            "calibration_empty: calibration hidden states are empty",
        ));
    }
    if calibration.eval.hidden.is_empty() {
        return Err(LayerwisePredictionError::missing(
            "eval_empty: evaluation hidden states are empty",
        ));
    }
    if calibration.cal.hidden.len() != calibration.cal.logits.len() {
        return Err(LayerwisePredictionError::undetermined(format!(
            "calibration_row_mismatch: {} hidden rows vs {} logit rows",
            calibration.cal.hidden.len(),
            calibration.cal.logits.len()
        )));
    }
    if calibration.eval.hidden.len() != calibration.eval.logits.len() {
        return Err(LayerwisePredictionError::undetermined(format!(
            "eval_row_mismatch: {} hidden rows vs {} logit rows",
            calibration.eval.hidden.len(),
            calibration.eval.logits.len()
        )));
    }
    let lens = fit_affine(
        &calibration.cal.hidden,
        &calibration.cal.logits,
        calibration.ridge,
    )
    .map_err(|error| LayerwisePredictionError::undetermined(format!("calibration: {error}")))?;
    let mut eval_logits = Vec::with_capacity(calibration.eval.hidden.len());
    for (index, hidden) in calibration.eval.hidden.iter().enumerate() {
        let logits = apply_affine(&lens, hidden).map_err(|error| {
            LayerwisePredictionError::undetermined(format!("eval row {index}: {error}"))
        })?;
        eval_logits.push(logits);
    }
    let metrics = layer_metrics(&calibration.eval.logits, &eval_logits, 0).map_err(|error| {
        LayerwisePredictionError::undetermined(format!("eval: {error}"))
    })?;
    let bootstrap_requested = request.bootstrap.is_some();
    let uncertainty = if bootstrap_requested {
        Uncertainty::Undetermined
    } else {
        Uncertainty::Exact
    };
    let mut provenance = format!(
        "{} estimator=tuned_lens; ridge={}; split_rule={}; n_cal={}; n_eval={}; cal_ref={}; eval_ref={}{}",
        synthetic_prefix(request),
        calibration.ridge,
        calibration.split_rule,
        calibration.cal.hidden.len(),
        calibration.eval.hidden.len(),
        calibration.cal.rows_ref,
        calibration.eval.rows_ref,
        if bootstrap_requested {
            "; bootstrap_ci_requested_but_not_implemented"
        } else {
            ""
        },
    );
    provenance.push_str(&declared_provenance(request));
    let mut result = reading(
        "tuned_lens",
        Some(Payload::Scalar(metrics.mean_kl)),
        Reference::FinalDistribution,
        uncertainty,
        provenance,
        Status::Ready,
        "nats",
    );
    result.layers = Some(vec![metrics]);
    result.affine = Some(lens);
    if bootstrap_requested {
        result.reason = Some(
            "bootstrap_ci_not_implemented: the point estimate is exact but no CI bound is computed; precision is undetermined"
                .into(),
        );
    }
    Ok(result)
}

/// `layerwise_prediction.convergence`：逐层指标 + 声明阈值 ⇒ 首个收敛层或 `undetermined`。
pub fn evaluate_convergence(
    request: &LayerwisePredictionRequest,
) -> Result<Reading, LayerwisePredictionError> {
    let metrics = request.layer_metrics.as_ref().ok_or_else(|| {
        LayerwisePredictionError::needs_backend(
            "layer_metrics_missing: convergence needs per-layer metrics from logit_lens/tuned_lens; this crate does not compute them here",
        )
    })?;
    let thresholds = request.thresholds.as_ref().ok_or_else(|| {
        LayerwisePredictionError::missing(
            "thresholds_missing: tau_kl/tau_top1 are explicit inputs and are never chosen by the crate",
        )
    })?;
    let found = convergence_layer(metrics, thresholds.tau_kl, thresholds.tau_top1)
        .map_err(|error| LayerwisePredictionError::undetermined(format!("convergence: {error}")))?;
    let mut provenance = format!(
        "{} estimator=convergence_layer; n_layers={}; tau_kl={}; tau_top1={}",
        synthetic_prefix(request),
        metrics.len(),
        thresholds.tau_kl,
        thresholds.tau_top1,
    );
    provenance.push_str(&declared_provenance(request));
    match found {
        Some(layer) => {
            let mut result = reading(
                "convergence_layer",
                Some(Payload::Scalar(layer as f64)),
                Reference::FinalDistribution,
                Uncertainty::Exact,
                provenance,
                Status::Ready,
                "layer_index",
            );
            result.layers = Some(metrics.clone());
            result.earliest_layer = Some(layer);
            Ok(result)
        }
        None => {
            let mut result = reading(
                "convergence_layer",
                None,
                Reference::FinalDistribution,
                Uncertainty::Undetermined,
                provenance,
                Status::Undetermined,
                "layer_index",
            );
            result.layers = Some(metrics.clone());
            result.earliest_layer = None;
            result.no_layer_reason = Some(
                "no layer satisfies both declared thresholds; the crate does not default to 0 or the last layer"
                    .into(),
            );
            result.reason = Some(
                "no_layer_satisfies_thresholds: convergence_layer returned None for the declared tau_kl/tau_top1"
                    .into(),
            );
            Ok(result)
        }
    }
}

impl Reading {
    /// 附加原因（非 ready 或精度缺失时的说明）。
    pub fn with_reason(mut self, reason: impl Into<String>) -> Self {
        self.reason = Some(reason.into());
        self
    }
}

