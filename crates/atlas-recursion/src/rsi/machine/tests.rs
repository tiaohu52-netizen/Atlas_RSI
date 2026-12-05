//! 集中式整机回归；不为每个压缩器另铺测试文件。

use crate::rsi::machine::{machine_violations, run_machine, MachineRequest};
use crate::rsi::storage::{
    run_storage, storage_violations, BaseCodec, CompressionPlan, ResidualCodec, StorageRequest,
    StorageTensor, SCHEMA_STORAGE_REQUEST,
};

fn affine(id: &str, residual: ResidualCodec) -> CompressionPlan {
    CompressionPlan {
        id: id.into(),
        base: BaseCodec::GroupAffine {
            bits: 2,
            group_size: 4,
        },
        residual,
    }
}

#[test]
fn compound_codecs_emit_real_bytes_and_reconstruct() {
    let base = affine("affine2", ResidualCodec::None);
    let sparse = affine(
        "affine2_sparse",
        ResidualCodec::SparseBf16 {
            group_size: 4,
            per_group: 1,
        },
    );
    let ternary = CompressionPlan {
        id: "codebook_ternary".into(),
        base: BaseCodec::Codebook {
            clusters: 4,
            iterations: 3,
        },
        residual: ResidualCodec::GroupTernary { group_size: 4 },
    };
    let bf16 = CompressionPlan {
        id: "bf16".into(),
        base: BaseCodec::Bf16,
        residual: ResidualCodec::None,
    };
    let report = run_storage(&StorageRequest {
        schema: SCHEMA_STORAGE_REQUEST.into(),
        tensors: vec![StorageTensor {
            id: "known".into(),
            family: "known".into(),
            split: "dev".into(),
            rows: 2,
            cols: 4,
            values: vec![-1.0, -0.5, 0.0, 0.5, 1.0, 0.25, -0.25, 0.75],
        }],
        plans: vec![bf16, base, sparse, ternary],
    })
    .expect("真实复合编码");
    assert!(storage_violations(&report).is_empty());
    let measurements = &report.tensors[0].measurements;
    assert_eq!(measurements[0].exact_elements, 8);
    for measurement in measurements {
        assert_eq!(measurement.ledger.total(), measurement.total_bytes);
        assert!(measurement.payload_sha256.starts_with("sha256:"));
        assert!(measurement.rmse.is_finite());
    }
    assert!(measurements[2].squared_error <= measurements[1].squared_error);
    assert!(measurements[2].ledger.indices > 0);
    assert!(measurements[2].ledger.residual_values > 0);
    assert!(measurements[3].ledger.centroids > 0);
    assert!(measurements[3].ledger.scales > 0);
}

#[test]
fn machine_closes_storage_scaling_and_coevolution_ledgers() {
    let report = run_machine(&MachineRequest::standard(0xA71A5)).expect("整机运行");
    assert!(machine_violations(&report).is_empty());
    assert!(!report.storage_selections.is_empty());
    assert!(report.accepted_storage_families > 0);
    assert!(
        report.accepted_scaling_formulas > 0,
        "没有 sealed 泛化公式：{:?}",
        report
            .emergence
            .conclusions
            .iter()
            .map(|item| (&item.family, &item.target, &item.status, item.sealed_gain))
            .collect::<Vec<_>>()
    );
    assert!(report.cost.storage_encodings > 0);
    assert!(report.cost.spectral_evaluations > 0);
    assert!(report.cost.formula_fits > 0);
    assert!(report.coevolution.coevolution_digest.starts_with("sha256:"));
    assert_eq!(report.action_boundary.contains("不改写"), true);
}

/// 二阶扫描回归（R10）：多长宽比各自独立成轮、内嵌子报告可复算、
/// 幂律指数可提取，且 ≥3 个可提取指数时二阶律（alpha 对 ln r）拟合与
/// 留一交叉验证都有限。不预设指数方向——那是实验读数，不是测试断言。
#[test]
fn aspect_scans_replay_and_yield_exponent_meta_laws() {
    use crate::rsi::emergence::{
        emergence_violations, run_emergence, AspectScan, EmergenceFamily, EmergenceRequest,
        SCHEMA_EMERGENCE_REQUEST,
    };

    fn scan(ratio: usize, offset: u64) -> AspectScan {
        AspectScan {
            aspect_ratio: ratio,
            calibration_widths: vec![4, 6, 8],
            dev_widths: vec![10, 12],
            sealed_widths: vec![16, 24],
            seed_offset: offset,
        }
    }

    let request = EmergenceRequest {
        schema: SCHEMA_EMERGENCE_REQUEST.into(),
        seed: 0xC0FFEE,
        families: vec![EmergenceFamily {
            name: "iid".into(),
            kind: "iid_gaussian".into(),
            planted_rank: 0,
            noise_scale: 0.0,
            density: 0.0,
        }],
        calibration_widths: vec![4, 6, 8],
        dev_widths: vec![10, 12],
        sealed_widths: vec![16, 24],
        aspect_ratio: 4,
        replicates: 1,
        targets: vec!["spectral_participation_ratio".into()],
        probe_plan: affine("probe_bf16", ResidualCodec::None),
        min_sealed_gain: 0.05,
        spectral_relative_tolerance: 1e-10,
        spectral_entropy_floor: 1e-12,
        spectral_top_k: 4,
        aspect_scans: vec![scan(1, 0xA1), scan(2, 0xB2), scan(4, 0xC3), scan(8, 0xD4)],
        bootstrap_ci: false,
    };

    let report = run_emergence(&request).expect("扫描请求必须能运行");
    assert!(emergence_violations(&report).is_empty(), "主报告必须可复算");
    assert_eq!(report.aspect_scans.len(), 4);
    let ratios: Vec<usize> = report
        .aspect_scans
        .iter()
        .map(|scan| scan.aspect_ratio)
        .collect();
    assert_eq!(ratios, vec![1, 2, 4, 8]);

    for scan in &report.aspect_scans {
        // 子报告独立复算成立（内嵌完整三段隔离实验）。
        assert!(
            emergence_violations(&scan.report).is_empty(),
            "扫描 {} 的子报告必须可复算",
            scan.aspect_ratio
        );
        // 子请求不递归：嵌套扫描面恒为空。
        assert!(scan.report.request.aspect_scans.is_empty());
    }

    // 至少部分扫描给出可提取指数（None 是合法读数，不是缺失字段）。
    let extracted: Vec<Option<f64>> = report
        .aspect_scans
        .iter()
        .map(|scan| {
            scan.power_law_exponents
                .get("iid/spectral_participation_ratio")
                .copied()
                .expect("参与比指标必须出现在指数表里")
        })
        .collect();
    assert!(
        extracted.iter().any(|alpha| alpha.is_some()),
        "至少一个扫描应在 dev 选出 power_law 并给出指数"
    );

    // 二阶律：可提取指数 ≥3 时必须给出拟合，且拟合与留一 RMSE 都有限。
    let laws: Vec<_> = report
        .exponent_meta_laws
        .iter()
        .filter(|law| law.target == "spectral_participation_ratio")
        .collect();
    if extracted.iter().filter(|alpha| alpha.is_some()).count() >= 3 {
        assert_eq!(laws.len(), 1, "恰好一条参与比的二阶律");
        let law = laws[0];
        assert!(law.fit_rmse.is_finite() && law.loo_rmse.is_finite());
        assert!(law.slope.is_finite() && law.intercept.is_finite());
    }
}

/// R13/R14 回归：新涌现目标 `spectral_effective_rank` 与 `mp_ks_deviation`。
/// 判别力：① 两目标都产出有限读数且报告可复算；② 有效秩不超过短边（数学上界）；
/// ③ MP-KS∈[0,1]；④ 同一 request 的 sealed 宽度集合上，低秩族的 MP-KS 读数大于 iid 族
/// （族间读数顺序，不是对所有族给同一个数）。断言钉住本 request 的读数，不预设具体数值。
#[test]
fn emergence_effective_rank_and_mp_ks_discriminate_structure() {
    use crate::rsi::emergence::{
        emergence_violations, run_emergence, EmergenceFamily, EmergenceRequest,
        SCHEMA_EMERGENCE_REQUEST,
    };

    let request = EmergenceRequest {
        schema: SCHEMA_EMERGENCE_REQUEST.into(),
        seed: 0x51A7E,
        families: vec![
            EmergenceFamily {
                name: "iid".into(),
                kind: "iid_gaussian".into(),
                planted_rank: 0,
                noise_scale: 0.0,
                density: 0.0,
            },
            EmergenceFamily {
                name: "rank2".into(),
                kind: "low_rank_plus_noise".into(),
                planted_rank: 2,
                noise_scale: 0.05,
                density: 0.0,
            },
        ],
        calibration_widths: vec![4, 6],
        dev_widths: vec![8, 10],
        sealed_widths: vec![16, 24],
        aspect_ratio: 4,
        replicates: 2,
        targets: vec![
            "spectral_effective_rank".into(),
            "mp_ks_deviation".into(),
        ],
        probe_plan: CompressionPlan {
            id: "bf16".into(),
            base: BaseCodec::Bf16,
            residual: ResidualCodec::None,
        },
        min_sealed_gain: 0.05,
        spectral_relative_tolerance: 1e-10,
        spectral_entropy_floor: 1e-12,
        spectral_top_k: 4,
        aspect_scans: Vec::new(),
        bootstrap_ci: false,
    };

    let report = run_emergence(&request).expect("新目标涌现请求必须能运行");
    assert!(emergence_violations(&report).is_empty(), "报告必须可复算");

    let mean_metric = |family: &str, split: &str, target: &str| -> f64 {
        let values: Vec<f64> = report
            .observations
            .iter()
            .filter(|o| o.family == family && o.split == split)
            .filter_map(|o| o.metrics.get(target).copied().flatten())
            .collect();
        assert!(!values.is_empty(), "{family}/{split}/{target} 必须有读数");
        values.iter().sum::<f64>() / values.len() as f64
    };

    for observation in &report.observations {
        let erank = observation.metrics["spectral_effective_rank"]
            .expect("有效秩必须存在");
        assert!(erank > 0.0 && erank <= observation.rows.min(observation.cols) as f64);
        let ks = observation.metrics["mp_ks_deviation"].expect("MP-KS 必须存在");
        assert!((0.0..=1.0).contains(&ks), "KS 必须在 [0,1]：{ks}");
    }

    // 族间读数顺序：同一 sealed 宽度集合上，低秩族的 MP-KS 读数大于 iid 族。
    let iid_ks = mean_metric("iid", "sealed", "mp_ks_deviation");
    let rank_ks = mean_metric("rank2", "sealed", "mp_ks_deviation");
    assert!(
        rank_ks > iid_ks,
        "同一 request 下低秩族 MP-KS({rank_ks}) 应大于 iid({iid_ks})（seed 0x51A7E，sealed 宽度 16/24，replicates=2）"
    );
    // 同一 request 的宽度读数顺序：iid 在 sealed 宽度集合的 MP-KS 小于 calibration 宽度集合。
    let iid_cal = mean_metric("iid", "calibration", "mp_ks_deviation");
    assert!(
        iid_ks < iid_cal,
        "iid sealed KS({iid_ks}) 应小于 calibration({iid_cal})（seed 0x51A7E，宽度 4/6 与 16/24，replicates=2）"
    );
}

/// R15–R18 回归：新矩阵族 toeplitz / product_ab / block_diagonal_moe 与稀疏族
/// 都能产出有限谱读数且报告可复算；MoE 专家数不整除两边时显式拒绝（不静默截断）。
#[test]
fn new_matrix_families_observe_and_moe_guard_rejects_nondivisible() {
    use crate::rsi::emergence::{
        emergence_violations, run_emergence, EmergenceFamily, EmergenceRequest,
        SCHEMA_EMERGENCE_REQUEST,
    };

    let family = |name: &str, kind: &str, rank: usize, density: f64| EmergenceFamily {
        name: name.into(),
        kind: kind.into(),
        planted_rank: rank,
        noise_scale: 0.0,
        density,
    };
    let base_request = |families: Vec<EmergenceFamily>| EmergenceRequest {
        schema: SCHEMA_EMERGENCE_REQUEST.into(),
        seed: 0xB10C5,
        families,
        calibration_widths: vec![4, 8],
        dev_widths: vec![12],
        sealed_widths: vec![16],
        aspect_ratio: 4,
        replicates: 1,
        targets: vec![
            "spectral_participation_ratio".into(),
            "spectral_effective_rank".into(),
            "mp_ks_deviation".into(),
        ],
        probe_plan: CompressionPlan {
            id: "bf16".into(),
            base: BaseCodec::Bf16,
            residual: ResidualCodec::None,
        },
        min_sealed_gain: 0.05,
        spectral_relative_tolerance: 1e-10,
        spectral_entropy_floor: 1e-12,
        spectral_top_k: 4,
        aspect_scans: Vec::new(),
        bootstrap_ci: false,
    };

    let request = base_request(vec![
        family("toeplitz", "toeplitz", 0, 0.0),
        family("product", "product_ab", 2, 0.0),
        family("moe", "block_diagonal_moe", 2, 0.0),
        family("sparse", "sparse_sign", 0, 0.1),
    ]);
    let report = run_emergence(&request).expect("新族涌现实验必须能运行");
    assert!(emergence_violations(&report).is_empty(), "新族报告必须可复算");
    for name in ["toeplitz", "product", "moe", "sparse"] {
        let obs: Vec<_> = report
            .observations
            .iter()
            .filter(|o| o.family == name)
            .collect();
        assert!(!obs.is_empty(), "{name} 必须有观测");
        for o in obs {
            for target in ["spectral_participation_ratio", "spectral_effective_rank", "mp_ks_deviation"] {
                let value = o.metrics[target].unwrap_or_else(|| panic!("{name}/{target} 缺读数"));
                assert!(value.is_finite(), "{name}/{target} 必须有限：{value}");
            }
        }
    }

    // 负向判别：专家数 3 不整除短边 4 → 显式 Invalid，而非静默产出错误谱。
    let bad = base_request(vec![family("moe_bad", "block_diagonal_moe", 3, 0.0)]);
    let error = run_emergence(&bad).expect_err("不整除的 MoE 必须被拒绝");
    assert!(
        error.reason().contains("整除"),
        "拒绝理由须指向整除约束：{}",
        error.reason()
    );
}

/// R22 回归：低秩 SVD 复合压缩。对角阵 diag(4,2,1,0.5) 的 BF16 因子精确可表，
/// 各秩重建的相对 Frobenius 误差应**精确等于 Eckart–Young 定理值**（独立数学真值）；
/// 残差级复合进一步降误差；分项账含低秩因子/奇异值且总和等于载荷字节。
#[test]
fn low_rank_svd_matches_eckart_young_and_compounds_with_residual() {
    // 4×4 对角阵，奇异值 4,2,1,0.5；总能量 21.25。
    let mut values = vec![0.0; 16];
    for (i, s) in [4.0, 2.0, 1.0, 0.5].iter().enumerate() {
        values[i * 4 + i] = *s;
    }
    let tensor = StorageTensor {
        id: "diag".into(),
        family: "diag".into(),
        split: "dev".into(),
        rows: 4,
        cols: 4,
        values,
    };
    let svd = |rank: usize, residual: ResidualCodec| CompressionPlan {
        id: format!("svd{rank}"),
        base: BaseCodec::LowRankSvd { rank },
        residual,
    };
    let report = run_storage(&StorageRequest {
        schema: SCHEMA_STORAGE_REQUEST.into(),
        tensors: vec![tensor],
        plans: vec![
            svd(1, ResidualCodec::None),
            svd(2, ResidualCodec::None),
            svd(3, ResidualCodec::None),
            svd(4, ResidualCodec::None),
            CompressionPlan {
                id: "svd1_sparse".into(),
                base: BaseCodec::LowRankSvd { rank: 1 },
                residual: ResidualCodec::SparseBf16 { group_size: 4, per_group: 2 },
            },
        ],
    })
    .expect("低秩 SVD 压缩");
    assert!(storage_violations(&report).is_empty());
    let m = &report.tensors[0].measurements;
    let total_energy = 21.25f64;
    // Eckart–Young：rank r 丢弃 σ_{r+1..} 的平方和。
    let ey = |discarded: f64| (discarded / total_energy).sqrt();
    let rel = |x: &crate::rsi::storage::CompressionMeasurement| {
        x.relative_frobenius_error.expect("非零能量")
    };
    assert!((rel(&m[0]) - ey(4.0 + 1.0 + 0.25)).abs() < 1e-6, "rank1={}", rel(&m[0]));
    assert!((rel(&m[1]) - ey(1.0 + 0.25)).abs() < 1e-6, "rank2={}", rel(&m[1]));
    assert!((rel(&m[2]) - ey(0.25)).abs() < 1e-6, "rank3={}", rel(&m[2]));
    assert!(rel(&m[3]) < 1e-6, "满秩应精确重建：{}", rel(&m[3]));
    // 残差复合降误差。
    assert!(rel(&m[4]) < rel(&m[0]), "稀疏残差须降低 rank1 误差");
    // 分项账：低秩因子与奇异值字节为正，总和等于载荷。
    for measurement in m {
        assert_eq!(measurement.ledger.total(), measurement.total_bytes);
        assert!(measurement.ledger.low_rank_factors > 0);
        assert!(measurement.ledger.low_rank_singular_values > 0);
        assert!(measurement.payload_sha256.starts_with("sha256:"));
    }
    // rank1 因子字节 = (4×1 + 4×1)×2 = 16；奇异值 = 1×2 = 2。
    assert_eq!(m[0].ledger.low_rank_factors, 16);
    assert_eq!(m[0].ledger.low_rank_singular_values, 2);
}

/// R25 回归：bootstrap CI 是 opt-in（默认 None 保字节兼容），启用后 95% CI 包住
/// 点估计、低界<高界，且强泛化公式的 CI 低界>0（增益可靠为正，非单点噪声）。
#[test]
fn bootstrap_ci_brackets_sealed_gain_and_is_opt_in() {
    use crate::rsi::emergence::{
        run_emergence, EmergenceFamily, EmergenceRequest, SCHEMA_EMERGENCE_REQUEST,
    };
    let request = |bootstrap: bool| EmergenceRequest {
        schema: SCHEMA_EMERGENCE_REQUEST.into(),
        seed: 0xC1B0,
        families: vec![EmergenceFamily {
            name: "iid".into(),
            kind: "iid_gaussian".into(),
            planted_rank: 0,
            noise_scale: 0.0,
            density: 0.0,
        }],
        calibration_widths: vec![4, 6],
        dev_widths: vec![8, 10],
        sealed_widths: vec![16, 24, 32],
        aspect_ratio: 4,
        replicates: 3,
        targets: vec!["spectral_effective_rank".into()],
        probe_plan: CompressionPlan {
            id: "bf16".into(),
            base: BaseCodec::Bf16,
            residual: ResidualCodec::None,
        },
        min_sealed_gain: 0.05,
        spectral_relative_tolerance: 1e-10,
        spectral_entropy_floor: 1e-12,
        spectral_top_k: 4,
        aspect_scans: Vec::new(),
        bootstrap_ci: bootstrap,
    };

    // 默认关闭：CI 字段全 None（字节兼容）。
    let off = run_emergence(&request(false)).expect("关闭 CI 仍能运行");
    let c_off = &off.conclusions[0];
    assert!(c_off.sealed_gain_ci_low.is_none() && c_off.bootstrap_resamples.is_none());

    // 启用：CI 包住点估计，强公式低界>0。
    let on = run_emergence(&request(true)).expect("启用 CI 仍能运行");
    let c = &on.conclusions[0];
    assert_eq!(c.status, "accepted_held_out_scaling");
    let gain = c.sealed_gain.expect("有点估计");
    let low = c.sealed_gain_ci_low.expect("启用后必须有 CI 低界");
    let high = c.sealed_gain_ci_high.expect("启用后必须有 CI 高界");
    assert_eq!(c.bootstrap_resamples, Some(200));
    assert!(low < high, "CI 须有宽度：[{low},{high}]");
    assert!(low <= gain && gain <= high, "CI 须包住点估计 {gain}：[{low},{high}]");
    assert!(low > 0.0, "强泛化公式 CI 低界应>0：{low}");
}
