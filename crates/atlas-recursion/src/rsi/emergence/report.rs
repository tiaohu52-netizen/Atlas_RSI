use std::collections::BTreeMap;

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;

use super::contract::{
    AspectScanConclusion, EmergenceReport, EmergenceRequest, ExponentMetaLaw,
    SCHEMA_EMERGENCE_REPORT,
};
use super::fitting::{conclude, linear_fit};
use super::observation::{observe, validate};

/// 生成真实规模观测并完成分离式公式发现。
pub fn run_emergence(request: &EmergenceRequest) -> Result<EmergenceReport, RsiError> {
    validate(request)?;
    let mut observations = Vec::new();
    let mut spectral_evaluations = 0;
    let mut compression_probes = 0;
    for family in &request.families {
        for (split, widths) in [
            ("calibration", &request.calibration_widths),
            ("dev", &request.dev_widths),
            ("sealed", &request.sealed_widths),
        ] {
            for &width in widths {
                for replicate in 0..request.replicates {
                    observations.push(observe(
                        request,
                        family,
                        split,
                        width,
                        replicate,
                        &mut spectral_evaluations,
                        &mut compression_probes,
                    )?);
                }
            }
        }
    }
    let mut conclusions = Vec::new();
    for family in &request.families {
        for target in &request.targets {
            conclusions.push(conclude(request, &observations, &family.name, target));
        }
    }
    // —— 二阶扫描：每条声明独立成轮（内嵌完整子报告），提取幂律指数（R10）——
    let mut aspect_scans = Vec::new();
    for scan in &request.aspect_scans {
        let mut scan_request = request.clone();
        scan_request.aspect_ratio = scan.aspect_ratio;
        scan_request.calibration_widths = scan.calibration_widths.clone();
        scan_request.dev_widths = scan.dev_widths.clone();
        scan_request.sealed_widths = scan.sealed_widths.clone();
        scan_request.seed ^= scan.seed_offset;
        // 子报告不递归扫描：嵌套请求的 aspect_scans 恒为空。
        scan_request.aspect_scans = Vec::new();
        let scan_report = run_emergence(&scan_request)?;
        let mut power_law_exponents = BTreeMap::new();
        for conclusion in &scan_report.conclusions {
            let alpha = if conclusion.selected_id == "power_law" {
                conclusion
                    .candidates
                    .iter()
                    .find(|candidate| candidate.id == "power_law")
                    .and_then(|candidate| candidate.coefficients.get("alpha").copied())
            } else {
                None
            };
            power_law_exponents.insert(
                format!("{}/{}", conclusion.family, conclusion.target),
                alpha,
            );
        }
        aspect_scans.push(AspectScanConclusion {
            aspect_ratio: scan.aspect_ratio,
            report: scan_report,
            power_law_exponents,
        });
    }
    let exponent_meta_laws = fit_exponent_meta_laws(&aspect_scans);
    let mut report = EmergenceReport {
        schema: SCHEMA_EMERGENCE_REPORT.into(),
        request: request.clone(),
        observations,
        conclusions,
        spectral_evaluations,
        compression_probes,
        aspect_scans,
        exponent_meta_laws,
        emergence_digest: String::new(),
    };
    report.emergence_digest = sha256_text(&canonical(&report));
    Ok(report)
}

/// 二阶律拟合：每个族 × 指标，把各扫描的幂律指数对 ln(r) 做线性拟合，
/// 同时给留一交叉验证 RMSE。少于 3 个可提取指数的指标不拟合——
/// 缺事实不硬算，也不给常数模型冒充的斜率。
fn fit_exponent_meta_laws(scans: &[AspectScanConclusion]) -> Vec<ExponentMetaLaw> {
    let mut by_metric: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for scan in scans {
        for (key, alpha) in &scan.power_law_exponents {
            if let Some(alpha) = alpha {
                by_metric
                    .entry(key.clone())
                    .or_default()
                    .push((scan.aspect_ratio, *alpha));
            }
        }
    }
    let mut laws = Vec::new();
    for (key, mut points) in by_metric {
        if points.len() < 3 {
            continue;
        }
        points.sort_by_key(|(ratio, _)| *ratio);
        let ln_points: Vec<(f64, f64)> = points
            .iter()
            .map(|(ratio, alpha)| ((*ratio as f64).ln(), *alpha))
            .collect();
        let Some((intercept, slope)) = linear_fit(&ln_points) else {
            continue;
        };
        let squared: f64 = ln_points
            .iter()
            .map(|(x, y)| {
                let predicted = slope * x + intercept;
                (predicted - y) * (predicted - y)
            })
            .sum();
        let fit_rmse = (squared / ln_points.len() as f64).sqrt();
        // 留一交叉验证：每次留出一个比，用其余点拟合后预测被留点。
        // 任何一折拟合不出（退化输入）都不补默认值，整条律不产出。
        let n = ln_points.len();
        let mut loo_squared = Vec::new();
        let mut loo_complete = true;
        for leave in 0..n {
            let rest: Vec<(f64, f64)> = ln_points
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != leave)
                .map(|(_, point)| *point)
                .collect();
            match linear_fit(&rest) {
                Some((b, m)) => {
                    let (x, y) = ln_points[leave];
                    let predicted = m * x + b;
                    loo_squared.push((predicted - y) * (predicted - y));
                }
                None => {
                    loo_complete = false;
                    break;
                }
            }
        }
        if !loo_complete {
            continue;
        }
        let loo_rmse =
            (loo_squared.iter().sum::<f64>() / loo_squared.len() as f64).sqrt();
        let (family, target) = key.split_once('/').unwrap_or((key.as_str(), ""));
        laws.push(ExponentMetaLaw {
            family: family.to_string(),
            target: target.to_string(),
            slope,
            intercept,
            fit_rmse,
            loo_rmse,
            points,
        });
    }
    laws
}

/// 从请求复算矩阵、谱、压缩误差与公式选择。
pub fn emergence_violations(report: &EmergenceReport) -> Vec<String> {
    match run_emergence(&report.request) {
        Ok(recomputed) if canonical(&recomputed) == canonical(report) => Vec::new(),
        Ok(_) => vec!["emergence 报告与真实规模复算不一致".into()],
        Err(error) => vec![format!("emergence 复算失败：{}", error.reason())],
    }
}
