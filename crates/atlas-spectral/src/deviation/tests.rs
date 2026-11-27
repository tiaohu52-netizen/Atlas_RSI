use super::*;
use crate::reference::evaluate_reference;
use crate::ReferenceRequest;

fn reference() -> SpectralReference {
    evaluate_reference(&ReferenceRequest {
        gamma: Some(0.5),
        sigma2: Some(1.0),
        population_spectrum: None,
        moment_decl: None,
        normalization: None,
        n: Some(256),
        p: Some(128),
    })
    .unwrap()
}

#[test]
fn ks_missing_observation() {
    assert!(matches!(
        ks_distance(&[], 0.5, 1.0),
        Err(SpectralError::Missing(_))
    ));
}

#[test]
fn contract_missing_and_undetermined() {
    let reference = reference();
    assert!(matches!(
        evaluate_deviation(&DeviationRequest {
            reference: None,
            observation: None,
            statistic: None,
            null_calibration: None,
            alpha: None,
        }),
        Err(SpectralError::Missing(_))
    ));
    assert!(matches!(
        evaluate_deviation(&DeviationRequest {
            reference: Some(reference.clone()),
            observation: None,
            statistic: None,
            null_calibration: None,
            alpha: None,
        }),
        Err(SpectralError::Missing(_))
    ));
    assert!(matches!(
        evaluate_deviation(&DeviationRequest {
            reference: Some(reference),
            observation: Some(vec![0.1, 0.5, 1.0, 2.0]),
            statistic: None,
            null_calibration: None,
            alpha: None,
        }),
        Err(SpectralError::Undetermined(_))
    ));
}

#[test]
fn contract_ready() {
    let deviation = evaluate_deviation(&DeviationRequest {
        reference: Some(reference()),
        observation: Some(vec![0.1, 0.5, 1.0, 2.0]),
        statistic: Some(Statistic::Ks),
        null_calibration: Some(Calibration {
            null_ks: vec![0.05, 0.06, 0.07, 0.08, 0.09],
            null_m2: vec![],
            spike: vec![],
        }),
        alpha: Some(0.05),
    })
    .unwrap();
    assert_eq!(deviation.calibration_n, 5);
    assert!(deviation.statistic_value >= 0.0);
    assert!(deviation.p_value > 0.0 && deviation.p_value <= 1.0);
    assert_eq!(deviation.verdict == "deviates" || deviation.verdict == "consistent", true);
}

#[test]
fn alpha_must_be_declared() {
    let error = evaluate_deviation(&DeviationRequest {
        reference: Some(reference()),
        observation: Some(vec![0.1, 0.5, 1.0, 2.0]),
        statistic: Some(Statistic::Ks),
        null_calibration: Some(Calibration {
            null_ks: vec![0.05, 0.06, 0.07],
            null_m2: vec![],
            spike: vec![],
        }),
        alpha: None,
    })
    .unwrap_err();
    assert!(matches!(error, SpectralError::Undetermined(_)));
    assert!(error.reason().contains("alpha_absent"), "{}", error.reason());
}

#[test]
fn unsorted_observation_is_not_judged() {
    let error = evaluate_deviation(&DeviationRequest {
        reference: Some(reference()),
        observation: Some(vec![0.1, 2.0, 0.5, 1.0]),
        statistic: Some(Statistic::Ks),
        null_calibration: Some(Calibration {
            null_ks: vec![0.05, 0.06, 0.07],
            null_m2: vec![],
            spike: vec![],
        }),
        alpha: Some(0.05),
    })
    .unwrap_err();
    assert!(matches!(error, SpectralError::Undetermined(_)));
    assert!(error.reason().contains("observation_unsorted"), "{}", error.reason());
}

#[test]
fn descending_observation_is_explicitly_reversed() {
    let deviation = evaluate_deviation(&DeviationRequest {
        reference: Some(reference()),
        observation: Some(vec![2.0, 1.0, 0.5, 0.1]),
        statistic: Some(Statistic::Ks),
        null_calibration: Some(Calibration {
            null_ks: vec![0.05, 0.06, 0.07, 0.08, 0.09],
            null_m2: vec![],
            spike: vec![],
        }),
        alpha: Some(0.05),
    })
    .unwrap();
    assert!(deviation.statistic_value >= 0.0);
}

#[test]
fn spike_requires_its_own_null_calibration() {
    let error = evaluate_deviation(&DeviationRequest {
        reference: Some(reference()),
        observation: Some(vec![0.1, 0.5, 1.0, 2.0]),
        statistic: Some(Statistic::Spike),
        null_calibration: Some(Calibration {
            null_ks: vec![],
            null_m2: vec![0.2, 0.3, 0.4],
            spike: vec![],
        }),
        alpha: Some(0.05),
    })
    .unwrap_err();
    assert!(matches!(error, SpectralError::Undetermined(_)));
    assert!(error.reason().contains("null_calibration_absent"), "{}", error.reason());
}

fn reference_at(gamma: f64, sigma2: f64) -> SpectralReference {
    evaluate_reference(&ReferenceRequest {
        gamma: Some(gamma),
        sigma2: Some(sigma2),
        population_spectrum: None,
        moment_decl: None,
        normalization: None,
        n: None,
        p: None,
    })
    .unwrap()
}

/// 种植谱：第 i 个特征值取参照 CDF 的 i/p 分位点（γ>1 时原子以下落在 0）。
/// 这正是「空模型」的构造样本——真值由参照本身给出，不来自任何模型输出。
/// CDF 求积贵，按 (gamma, sigma2) 建一次分位表，之后按表内线性插值取分位。
struct Quantiles {
    xs: Vec<f64>,
    fs: Vec<f64>,
    atom: f64,
}

impl Quantiles {
    fn new(gamma: f64, sigma2: f64) -> Self {
        let (a, b, atom) = crate::reference::mp_support(gamma, sigma2).unwrap();
        let n = 2048usize;
        let xs: Vec<f64> = (0..=n)
            .map(|i| a + (b - a) * i as f64 / n as f64)
            .collect();
        let fs: Vec<f64> = xs
            .iter()
            .map(|&x| crate::reference::mp_cdf(x, gamma, sigma2))
            .collect();
        Quantiles { xs, fs, atom }
    }

    fn spectrum(&self, p: usize) -> Vec<f64> {
        (1..=p)
            .map(|i| {
                let target = i as f64 / p as f64;
                if target <= self.atom {
                    return 0.0;
                }
                let last = self.xs.len() - 1;
                let idx = self.fs.partition_point(|&f| f < target).min(last);
                if idx == 0 {
                    return self.xs[0];
                }
                let (f0, f1) = (self.fs[idx - 1], self.fs[idx]);
                let (x0, x1) = (self.xs[idx - 1], self.xs[idx]);
                if f1 > f0 {
                    x0 + (x1 - x0) * (target - f0) / (f1 - f0)
                } else {
                    x1
                }
            })
            .collect()
    }
}

#[test]
fn planted_null_spectrum_has_ks_within_ecdf_resolution() {
    // 完全由参照分位点种植的谱在 KS 下必须只剩经验 CDF 的格距（≤ 1/p）。
    for gamma in [0.25, 0.5, 1.0, 2.0] {
        let p = 64usize;
        let sigma2 = 1.0;
        let eigs = Quantiles::new(gamma, sigma2).spectrum(p);
        let observed = ks_distance(&eigs, gamma, sigma2).unwrap();
        assert!(
            observed <= 1.5 / p as f64,
            "γ={gamma}: 种植空模型谱的 KS={observed}，应 ≤ {:.4}",
            1.5 / p as f64
        );
    }
}

#[test]
fn ks_distance_is_permutation_invariant() {
    let eigs = Quantiles::new(0.5, 1.0).spectrum(32);
    let mut rotated = eigs.clone();
    rotated.rotate_left(11);
    let forward = ks_distance(&eigs, 0.5, 1.0).unwrap();
    let reversed = ks_distance(&eigs.iter().rev().copied().collect::<Vec<_>>(), 0.5, 1.0).unwrap();
    let rotated = ks_distance(&rotated, 0.5, 1.0).unwrap();
    assert!((forward - reversed).abs() < 1e-15);
    assert!((forward - rotated).abs() < 1e-15);
}

#[test]
fn planted_spike_deviation_is_detected_on_declared_calibration() {
    let gamma = 0.5;
    let sigma2 = 1.0;
    let p = 64usize;
    let (_, b, _) = crate::reference::mp_support(gamma, sigma2).unwrap();
    let table = Quantiles::new(gamma, sigma2);

    // 空模型标定样本：种植谱 + 确定性抖动（拟采样噪声），每例只读自己的统计量。
    let mut null_ks = Vec::new();
    for q in 40..64usize {
        let mut eigs = table.spectrum(q);
        for (i, x) in eigs.iter_mut().enumerate() {
            *x += (i as f64 * 0.7).sin() * (b - 1.0) * 0.4 / q as f64;
        }
        eigs.sort_by(f64::total_cmp);
        null_ks.push(ks_distance(&eigs, gamma, sigma2).unwrap());
    }
    let calibration = Calibration {
        null_ks: null_ks.clone(),
        null_m2: vec![],
        spike: vec![],
    };
    let deviation_of = |observation: Vec<f64>| {
        evaluate_deviation(&DeviationRequest {
            reference: Some(reference_at(gamma, sigma2)),
            observation: Some(observation),
            statistic: Some(Statistic::Ks),
            null_calibration: Some(calibration.clone()),
            alpha: Some(0.05),
        })
        .unwrap()
    };

    let consistent = deviation_of(table.spectrum(p));
    assert_eq!(consistent.verdict, "consistent", "{consistent:#?}");

    // 种植孤点：把最大 20% 特征值移出支撑上端。
    let mut spiked = table.spectrum(p);
    let start = p - p / 5;
    for k in start..p {
        spiked[k] = b + (k - start + 1) as f64 * (b - 1.0) / 10.0;
    }
    let deviated = deviation_of(spiked);
    assert_eq!(deviated.verdict, "deviates", "{deviated:#?}");
    assert!(deviated.p_value < 0.05, "p={}", deviated.p_value);
    assert!(
        deviated.statistic_value > 0.15,
        "种植孤点的 KS 应显著大于空模型格距，得到 {}",
        deviated.statistic_value
    );
}
