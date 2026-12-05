use std::collections::{BTreeMap, BTreeSet};

use atlas_weights::{analyze_spectrum, SpectralRequest};

use crate::rsi::env::RsiError;
use crate::rsi::storage::{
    run_storage, StorageRequest, StorageTensor, SCHEMA_STORAGE_REQUEST,
};

use super::contract::{
    EmergenceFamily, EmergenceRequest, ScaleObservation, SCHEMA_EMERGENCE_REQUEST,
    TARGETS,
};
use super::matrix::synthetic_matrix;
use super::spectrum::mp_ks_deviation;

pub(super) fn validate(request: &EmergenceRequest) -> Result<(), RsiError> {
    if request.schema != SCHEMA_EMERGENCE_REQUEST
        || request.families.is_empty()
        || request.calibration_widths.is_empty()
        || request.dev_widths.is_empty()
        || request.sealed_widths.is_empty()
        || request.aspect_ratio == 0
        || request.replicates == 0
        || request.targets.is_empty()
        || !(request.min_sealed_gain.is_finite() && request.min_sealed_gain >= 0.0)
        || !(request.spectral_relative_tolerance.is_finite()
            && request.spectral_relative_tolerance > 0.0)
        || !(request.spectral_entropy_floor.is_finite() && request.spectral_entropy_floor > 0.0)
        || request.spectral_top_k == 0
    {
        return Err(RsiError::Invalid("emergence 请求缺少必要声明或参数无效".into()));
    }
    let mut widths = BTreeSet::new();
    for &width in request
        .calibration_widths
        .iter()
        .chain(&request.dev_widths)
        .chain(&request.sealed_widths)
    {
        if width < 2 || width > 64 || !widths.insert(width) {
            return Err(RsiError::Invalid(format!(
                "宽度 {width} 越界或跨 calibration/dev/sealed 泄漏；要求 2..=64 且互不相交"
            )));
        }
        if width.saturating_mul(request.aspect_ratio) > 1024 {
            return Err(RsiError::Invalid("矩阵长边超过精确谱后端边界 1024".into()));
        }
    }
    for target in &request.targets {
        if !TARGETS.contains(&target.as_str()) {
            return Err(RsiError::Invalid(format!(
                "未知尺度指标 `{target}`；已注册为 {}",
                TARGETS.join(" / ")
            )));
        }
    }
    // 二阶扫描声明：比必须为正且互不重复；每轮自己的宽度也要满足
    // 2..=64 且互不相交、长边不超精确谱后端边界（复用同一套边界纪律）。
    let mut seen_ratios = BTreeSet::new();
    for scan in &request.aspect_scans {
        if scan.aspect_ratio == 0 || !seen_ratios.insert(scan.aspect_ratio) {
            return Err(RsiError::Invalid(format!(
                "二阶扫描的长宽比 `{}` 为零或重复；扫描比必须互不相同",
                scan.aspect_ratio
            )));
        }
        let mut scan_widths = BTreeSet::new();
        for &width in scan
            .calibration_widths
            .iter()
            .chain(&scan.dev_widths)
            .chain(&scan.sealed_widths)
        {
            if width < 2 || width > 64 || !scan_widths.insert(width) {
                return Err(RsiError::Invalid(format!(
                    "扫描 {} 的宽度 {width} 越界或跨段泄漏；要求 2..=64 且互不相交",
                    scan.aspect_ratio
                )));
            }
            if width.saturating_mul(scan.aspect_ratio) > 1024 {
                return Err(RsiError::Invalid(format!(
                    "扫描 {} 的矩阵长边超过精确谱后端边界 1024",
                    scan.aspect_ratio
                )));
            }
        }
    }
    Ok(())
}

pub(super) fn observe(
    request: &EmergenceRequest,
    family: &EmergenceFamily,
    split: &str,
    width: usize,
    replicate: usize,
    spectral_evaluations: &mut u64,
    compression_probes: &mut u64,
) -> Result<ScaleObservation, RsiError> {
    let rows = width;
    let cols = width * request.aspect_ratio;
    let split_salt = match split {
        "calibration" => 0x11u64,
        "dev" => 0x29u64,
        "sealed" => 0x43u64,
        _ => 0x71u64,
    };
    let seed = request
        .seed
        .wrapping_add(split_salt << 32)
        .wrapping_add(width as u64 * 0x9e37)
        .wrapping_add(replicate as u64 * 0x1_0001);
    let values = synthetic_matrix(family, rows, cols, seed)?;
    let n = values.len() as f64;
    let second = values.iter().map(|value| value * value).sum::<f64>() / n;
    let fourth = values.iter().map(|value| value.powi(4)).sum::<f64>() / n;
    let needs_spectrum = request.targets.iter().any(|target| {
        matches!(
            target.as_str(),
            "spectral_participation_ratio"
                | "spectral_stable_rank"
                | "spectral_entropy"
                | "spectral_effective_rank"
                | "mp_ks_deviation"
        )
    });
    let spectrum = if needs_spectrum {
        *spectral_evaluations += 1;
        Some(
            analyze_spectrum(&SpectralRequest {
                matrix: values.clone(),
                rows,
                cols,
                relative_tolerance: request.spectral_relative_tolerance,
                entropy_floor: request.spectral_entropy_floor,
                top_k: request.spectral_top_k,
            })
            .map_err(|error| {
                RsiError::Invalid(format!("{}x{} 谱计算失败：{error:?}", rows, cols))
            })?,
        )
    } else {
        None
    };
    let quantization = if request.targets.iter().any(|target| target == "quantization_relative_mse") {
        *compression_probes += 1;
        let storage = run_storage(&StorageRequest {
            schema: SCHEMA_STORAGE_REQUEST.into(),
            tensors: vec![StorageTensor {
                id: format!("{}-{split}-{width}-{replicate}", family.name),
                family: family.name.clone(),
                split: split.into(),
                rows,
                cols,
                values: values.clone(),
            }],
            plans: vec![request.probe_plan.clone()],
        })?;
        storage.tensors[0].measurements[0]
            .relative_frobenius_error
            .map(|value| value * value)
    } else {
        None
    };
    let mut metrics = BTreeMap::new();
    for target in &request.targets {
        let value = match target.as_str() {
            "parameter_kurtosis" => (second > 0.0).then_some(fourth / (second * second)),
            "spectral_participation_ratio" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "participation_ratio")
                    .and_then(|metric| metric.value)
            }),
            "spectral_stable_rank" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "stable_rank")
                    .and_then(|metric| metric.value)
            }),
            "spectral_entropy" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "matrix_entropy")
                    .and_then(|metric| metric.value)
            }),
            "spectral_effective_rank" => spectrum.as_ref().and_then(|report| {
                report
                    .metrics
                    .iter()
                    .find(|metric| metric.name == "effective_rank")
                    .and_then(|metric| metric.value)
            }),
            "mp_ks_deviation" => spectrum
                .as_ref()
                .and_then(|report| mp_ks_deviation(&report.singular_values, rows, cols)),
            "quantization_relative_mse" => quantization,
            _ => None,
        };
        metrics.insert(target.clone(), value);
    }
    Ok(ScaleObservation {
        family: family.name.clone(),
        split: split.into(),
        width,
        rows,
        cols,
        parameters: values.len(),
        replicate,
        metrics,
    })
}
