use super::*;

#[test]
fn rope_wavelengths_and_ratio() {
    // θ=10000, d_r=64：λ_0 = 2π，比值 = 10000^{-2/64}
    let waves = wavelengths(10000.0, 64).unwrap();
    assert_eq!(waves.len(), 32);
    assert!((waves[0] - 2.0 * PI).abs() < 1e-12);
    let ratio = wavelength_ratio(10000.0, 64).unwrap();
    assert!((ratio - 10000.0f64.powf(-2.0 / 64.0)).abs() < 1e-15);
    // 波长递增
    for pair in waves.windows(2) {
        assert!(pair[0] < pair[1]);
    }
}

#[test]
fn rope_dim_odd_is_undetermined() {
    assert!(matches!(
        wavelengths(10000.0, 63),
        Err(AttentionError::Undetermined(_))
    ));
}

#[test]
fn exact_aliases_is_empty() {
    assert!(exact_aliases(10000.0, 64, 1000, 1e-12).unwrap().is_empty());
}

#[test]
fn saturation_and_entropy_bounds() {
    // n=100, δ=0.05 ⇒ R_sat = ln(99·0.95/0.05)
    let r = saturation_threshold(100, 0.05).unwrap();
    assert!((r - ((99.0 * 0.95 / 0.05f64).ln())).abs() < 1e-12);
    // 熵下界：R=0 ⇒ ln(n)
    let h = entropy_lower_bound(100, 0.0).unwrap();
    assert!((h - 100.0f64.ln()).abs() < 1e-12);
    // n=1 ⇒ 0
    assert_eq!(entropy_lower_bound(1, 5.0).unwrap(), 0.0);
}

#[test]
fn logit_variances() {
    assert!((logit_variance_scaled(2.0).unwrap() - 4.0).abs() < 1e-12);
    assert!((logit_variance_unscaled(2.0, 8).unwrap() - 32.0).abs() < 1e-12);
}

#[test]
fn linear_attention_bounds() {
    assert_eq!(rank_bound(64, 32).unwrap(), 32);
    assert!((duality_bound(64, 32).unwrap() - 45.254834).abs() < 1e-5);
}

#[test]
fn gqa_group_and_cache() {
    assert_eq!(group_size(32, 8).unwrap(), 4);
    assert!(matches!(
        group_size(30, 8),
        Err(AttentionError::Undetermined(_))
    ));
    // 2·8·128·2 = 4096
    assert_eq!(kv_cache_bytes(8, 128, 2).unwrap(), 4096);
}

#[test]
fn declaration_to_products() {
    let declaration = ArchDeclaration {
        schema: crate::SCHEMA_ARCH_DECLARATION.into(),
        rope_theta: Some(10000.0),
        rope_dim: Some(64),
        max_position_embeddings: Some(4096),
        num_attention_heads: Some(32),
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        hidden_size: Some(4096),
        num_hidden_layers: Some(32),
        bytes_per_element: Some(2),
        yarn: None,
        linear: Some(LinearParams {
            num_key_heads: 4,
            num_value_heads: 4,
            key_head_dim: 64,
            value_head_dim: 64,
        }),
        partial_rotary_factor: None,
        qk_rope_head_dim: None,
        saturation: Some(SaturationParams { n: 100, delta: 0.05 }),
        entropy: Some(EntropyParams { n: 100, range: 0.0 }),
        hybrid_rope: None,
        layer_types: None,
    };
    let spectrum = evaluate_rope_spectrum(&declaration).unwrap();
    assert_eq!(spectrum.status, "ready");
    let resolution = evaluate_position_resolution(&declaration).unwrap();
    assert!(resolution.exact_alias_set.is_empty());
    let saturation = evaluate_attention_saturation(&declaration).unwrap();
    assert!(saturation.r_sat.unwrap() > 0.0);
    let state = evaluate_linear_attention_state(&declaration).unwrap();
    assert_eq!(state.rank_bound, Some(64));
    let gqa = evaluate_gqa_quotient(&declaration).unwrap();
    assert_eq!(gqa.group_size, Some(4));
    assert_eq!(gqa.kv_cache_bytes, Some(4096));
    assert_eq!(gqa.compression_ratio, Some(4.0));
}

#[test]
fn missing_declaration_is_missing() {
    let declaration = ArchDeclaration {
        schema: crate::SCHEMA_ARCH_DECLARATION.into(),
        rope_theta: None,
        rope_dim: None,
        max_position_embeddings: None,
        num_attention_heads: None,
        num_key_value_heads: None,
        head_dim: None,
        hidden_size: None,
        num_hidden_layers: None,
        bytes_per_element: None,
        yarn: None,
        linear: None,
        partial_rotary_factor: None,
        qk_rope_head_dim: None,
        saturation: None,
        entropy: None,
        hybrid_rope: None,
        layer_types: None,
    };
    match evaluate_rope_spectrum(&declaration) {
        Err(AttentionError::Missing(reason)) => {
            assert!(reason.contains("rope_theta_absent"), "{reason}");
        }
        other => panic!("缺 rope_theta 必须产出 Missing，得到 {other:?}"),
    }
}

/// 完整声明（与 `declaration_to_products` 同一组显式事实）。
fn full_declaration() -> ArchDeclaration {
    ArchDeclaration {
        schema: crate::SCHEMA_ARCH_DECLARATION.into(),
        rope_theta: Some(10000.0),
        rope_dim: Some(64),
        max_position_embeddings: Some(4096),
        num_attention_heads: Some(32),
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        hidden_size: Some(4096),
        num_hidden_layers: Some(32),
        bytes_per_element: Some(2),
        yarn: None,
        linear: Some(LinearParams {
            num_key_heads: 4,
            num_value_heads: 4,
            key_head_dim: 64,
            value_head_dim: 64,
        }),
        partial_rotary_factor: None,
        qk_rope_head_dim: None,
        saturation: Some(SaturationParams { n: 100, delta: 0.05 }),
        entropy: Some(EntropyParams { n: 100, range: 0.0 }),
        hybrid_rope: None,
        layer_types: None,
    }
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = atlas_formula::library();
    let scalar = |name: &str, args: &[atlas_formula::Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            atlas_formula::Value::Scalar(v) => v,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    let declaration = full_declaration();

    // 饱和读数：r_sat / p_max / 熵下界都逐位来自求值器。
    let saturation = evaluate_attention_saturation(&declaration).unwrap();
    assert_eq!(saturation.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let bindings = &saturation.provenance["formula_bindings"];
    assert_eq!(bindings["r_sat"].as_str(), Some("arch_saturation_threshold"));
    assert_eq!(bindings["p_max_bound"].as_str(), Some("arch_p_max_bound"));
    assert_eq!(
        bindings["entropy_lower_bound"].as_str(),
        Some("arch_entropy_lower_bound")
    );
    let r_sat = scalar(
        "arch_saturation_threshold",
        &[atlas_formula::Value::Scalar(100.0), atlas_formula::Value::Scalar(0.05)],
    );
    assert_eq!(saturation.r_sat, Some(r_sat));
    assert_eq!(
        saturation.p_max_bound,
        Some(scalar(
            "arch_p_max_bound",
            &[atlas_formula::Value::Scalar(100.0), atlas_formula::Value::Scalar(r_sat)]
        ))
    );
    assert_eq!(
        saturation.entropy_lower_bound,
        Some(scalar(
            "arch_entropy_lower_bound",
            &[atlas_formula::Value::Scalar(100.0), atlas_formula::Value::Scalar(0.0)]
        ))
    );

    // 线性注意力状态：秩界 / 对偶界 / 状态维数。
    let state = evaluate_linear_attention_state(&declaration).unwrap();
    let bindings = &state.provenance["formula_bindings"];
    assert_eq!(
        bindings["rank_bound"].as_str(),
        Some("arch_linear_attention_rank_bound")
    );
    assert_eq!(
        bindings["state_dimension"].as_str(),
        Some("arch_linear_attention_state_dim")
    );
    assert_eq!(
        bindings["duality_bound_sqrt"].as_str(),
        Some("arch_linear_attention_duality_sqrt")
    );
    let dims = [
        atlas_formula::Value::Scalar(64.0),
        atlas_formula::Value::Scalar(64.0),
    ];
    assert_eq!(
        state.rank_bound,
        Some(scalar("arch_linear_attention_rank_bound", &dims) as u32)
    );
    assert_eq!(
        state.duality_bound_sqrt,
        Some(scalar("arch_linear_attention_duality_sqrt", &dims))
    );
    assert_eq!(
        state.state_dimension,
        Some(scalar(
            "arch_linear_attention_state_dim",
            &[
                atlas_formula::Value::Scalar(4.0),
                atlas_formula::Value::Scalar(64.0),
                atlas_formula::Value::Scalar(64.0),
            ]
        ) as u64)
    );

    // GQA：cache 字节与压缩比。
    let gqa = evaluate_gqa_quotient(&declaration).unwrap();
    let bindings = &gqa.provenance["formula_bindings"];
    assert_eq!(bindings["kv_cache_bytes"].as_str(), Some("arch_gqa_kv_cache_bytes"));
    assert_eq!(bindings["mha_cache_bytes"].as_str(), Some("arch_gqa_mha_cache_bytes"));
    assert_eq!(
        bindings["compression_ratio"].as_str(),
        Some("arch_gqa_compression_ratio")
    );
    let cache_args = [
        atlas_formula::Value::Scalar(8.0),
        atlas_formula::Value::Scalar(128.0),
        atlas_formula::Value::Scalar(2.0),
    ];
    assert_eq!(
        gqa.kv_cache_bytes,
        Some(scalar("arch_gqa_kv_cache_bytes", &cache_args) as u64)
    );
    let mha_args = [
        atlas_formula::Value::Scalar(32.0),
        atlas_formula::Value::Scalar(128.0),
        atlas_formula::Value::Scalar(2.0),
    ];
    assert_eq!(
        gqa.mha_cache_bytes,
        Some(scalar("arch_gqa_mha_cache_bytes", &mha_args) as u64)
    );
    assert_eq!(
        gqa.compression_ratio,
        Some(scalar(
            "arch_gqa_compression_ratio",
            &[atlas_formula::Value::Scalar(32.0), atlas_formula::Value::Scalar(8.0)]
        ))
    );

    // 位置分辨率：cycles 周期来自公式；混叠集是负结果，不绑定公式。
    let resolution = evaluate_position_resolution(&declaration).unwrap();
    assert_eq!(
        resolution.provenance["formula_bindings"]["cycles_period"].as_str(),
        Some("arch_cycles_period")
    );
    assert_eq!(
        resolution.cycles_period,
        Some(scalar("arch_cycles_period", &[atlas_formula::Value::Scalar(1.0)]))
    );
    assert!(resolution.exact_alias_set.is_empty());

    // 所有被绑定的公式都必须可解析。
    for name in [
        "arch_saturation_threshold",
        "arch_p_max_bound",
        "arch_entropy_lower_bound",
        "arch_linear_attention_rank_bound",
        "arch_linear_attention_duality_sqrt",
        "arch_linear_attention_state_dim",
        "arch_gqa_kv_cache_bytes",
        "arch_gqa_mha_cache_bytes",
        "arch_gqa_compression_ratio",
        "arch_cycles_period",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析：{name}");
    }
}

#[test]
fn closed_forms_match_independent_oracles() {
    // 饱和阈值 ln((n−1)(1−δ)/δ)：手算。
    for (n, delta) in [(2u32, 0.5f64), (100, 0.05), (1000, 0.01)] {
        let got = saturation_threshold(n, delta).unwrap();
        let oracle = ((n as f64 - 1.0) * (1.0 - delta) / delta).ln();
        assert!((got - oracle).abs() < 1e-12, "n={n}, δ={delta}: {got} vs {oracle}");
    }
    // 熵下界 ln(1+(n−1)e^{−R})：手算；n=1 端点由公式自身给出 0。
    for (n, range) in [(1u32, 5.0f64), (100, 0.0), (100, 3.0)] {
        let got = entropy_lower_bound(n, range).unwrap();
        let oracle = (1.0 + (n as f64 - 1.0) * (-range).exp()).ln();
        assert!((got - oracle).abs() < 1e-12, "n={n}, R={range}: {got} vs {oracle}");
    }
    // logit 方差 σ⁴ 与 d·σ⁴。
    for sigma2 in [0.0f64, 0.5, 2.0] {
        assert!((logit_variance_scaled(sigma2).unwrap() - sigma2 * sigma2).abs() < 1e-15);
        assert!(
            (logit_variance_unscaled(sigma2, 8).unwrap() - 8.0 * sigma2 * sigma2).abs() < 1e-15
        );
    }
    // 秩界 min、对偶界 sqrt(d_k·d_v)、cache 字节 2·n·d_h·b。
    for (d_feat, d_v) in [(64u32, 32u32), (16, 16), (1, 128)] {
        assert_eq!(rank_bound(d_feat, d_v).unwrap(), d_feat.min(d_v));
        let oracle = (d_feat as f64 * d_v as f64).sqrt();
        assert!((duality_bound(d_feat, d_v).unwrap() - oracle).abs() < 1e-12);
    }
    for (n_kv, head_dim, bytes) in [(8u32, 128u32, 2u32), (4, 64, 4), (1, 1, 1)] {
        let oracle = 2u64 * n_kv as u64 * head_dim as u64 * bytes as u64;
        assert_eq!(kv_cache_bytes(n_kv, head_dim, bytes).unwrap(), oracle);
    }
    // cycles 周期 2π·factor。
    for factor in [1.0f64, 2.0, 8.0] {
        let got = cycles_period(64, factor).unwrap();
        let oracle = 2.0 * std::f64::consts::PI * factor;
        assert!((got - oracle).abs() < 1e-15, "factor={factor}: {got} vs {oracle}");
    }
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    // n < 2 / δ 越界 ⇒ 饱和阈值不产出。
    assert!(matches!(
        saturation_threshold(1, 0.05),
        Err(AttentionError::Undetermined(_))
    ));
    for delta in [0.0f64, 1.0, -0.1] {
        assert!(matches!(
            saturation_threshold(100, delta),
            Err(AttentionError::Missing(_))
        ));
    }
    // n=0 / R<0 ⇒ 熵下界不产出。
    assert!(matches!(
        entropy_lower_bound(0, 1.0),
        Err(AttentionError::Missing(_))
    ));
    assert!(matches!(
        entropy_lower_bound(100, -1.0),
        Err(AttentionError::Missing(_))
    ));
    // σ² < 0 ⇒ missing，不补 0。
    assert!(matches!(
        logit_variance_scaled(-1.0),
        Err(AttentionError::Missing(_))
    ));
    assert!(matches!(
        logit_variance_unscaled(-1.0, 8),
        Err(AttentionError::Missing(_))
    ));
    // 维数为 0 / 字节数为 0 / d_r 为 0 ⇒ missing。
    assert!(matches!(
        duality_bound(0, 32),
        Err(AttentionError::Missing(_))
    ));
    assert!(matches!(
        kv_cache_bytes(8, 128, 0),
        Err(AttentionError::Missing(_))
    ));
    assert!(matches!(
        cycles_period(0, 1.0),
        Err(AttentionError::Missing(_))
    ));
    assert!(matches!(
        cycles_period(64, 0.0),
        Err(AttentionError::Undetermined(_))
    ));
    // 非有限输入：公式求值器拒绝 NaN/Inf，不冒充读数。
    assert!(matches!(
        logit_variance_scaled(f64::NAN),
        Err(AttentionError::Undetermined(_))
    ));
    assert!(matches!(
        cycles_period(64, f64::INFINITY),
        Err(AttentionError::Undetermined(_))
    ));
    // 分组不一致 ⇒ undetermined，但 cache 字节仍保留（已算出的部分不丢）。
    let mut declaration = full_declaration();
    declaration.num_attention_heads = Some(30);
    let gqa = evaluate_gqa_quotient(&declaration).unwrap();
    assert_eq!(gqa.status, "undetermined");
    assert!(gqa.reason.unwrap().contains("group_inconsistent"));
    assert!(gqa.group_size.is_none());
    assert!(gqa.compression_ratio.is_none());
    assert_eq!(gqa.kv_cache_bytes, Some(4096));
}

// ---- G1：混合 RoPE ----

fn spark_like_declaration() -> ArchDeclaration {
    ArchDeclaration {
        schema: crate::SCHEMA_ARCH_DECLARATION.into(),
        rope_theta: None,
        rope_dim: Some(128),
        max_position_embeddings: Some(8192),
        num_attention_heads: Some(32),
        num_key_value_heads: Some(8),
        head_dim: Some(128),
        hidden_size: Some(2560),
        num_hidden_layers: Some(36),
        bytes_per_element: Some(2),
        yarn: None,
        linear: None,
        partial_rotary_factor: None,
        qk_rope_head_dim: None,
        saturation: None,
        entropy: None,
        hybrid_rope: Some(vec![
            crate::RopeVariant {
                layer_type: "full_attention".into(),
                rope_theta: 5_000_000.0,
                rope_dim: None,
                partial_rotary_factor: Some(0.25),
                layer_count: Some(9),
            },
            crate::RopeVariant {
                layer_type: "sliding_attention".into(),
                rope_theta: 10_000.0,
                rope_dim: None,
                partial_rotary_factor: None,
                layer_count: Some(27),
            },
        ]),
        layer_types: Some(
            (0..27)
                .map(|_| "sliding_attention".to_string())
                .chain((0..9).map(|_| "full_attention".to_string()))
                .collect(),
        ),
    }
}

#[test]
fn hybrid_rope_spectrum_keeps_variants_separate() {
    let spectrum = evaluate_hybrid_rope_spectrum(&spark_like_declaration()).expect("ready");
    assert_eq!(spectrum.n_variants, 2);
    assert_eq!(spectrum.status, "ready");
    let sliding = spectrum
        .variants
        .iter()
        .find(|variant| variant.layer_type == "sliding_attention")
        .expect("sliding variant");
    let full = spectrum
        .variants
        .iter()
        .find(|variant| variant.layer_type == "full_attention")
        .expect("full variant");
    // sliding: θ=1e4, d=128 ⇒ 最长波长 = 2π
    assert!((sliding.wavelengths[0] - 2.0 * std::f64::consts::PI).abs() < 1e-9);
    // full: θ=5e6, partial=0.25 ⇒ 有效 d=32
    assert_eq!(full.effective_rope_dim, 32);
    assert_eq!(sliding.effective_rope_dim, 128);
    // 两种类型的波长范围不同（不压单值的证据）。
    assert!(spectrum.weighted_wavelength_range.is_some());
}

#[test]
fn hybrid_rope_rejects_duplicate_types() {
    let mut declaration = spark_like_declaration();
    declaration.hybrid_rope = Some(vec![
        declaration.hybrid_rope.as_ref().unwrap()[0].clone(),
        declaration.hybrid_rope.as_ref().unwrap()[0].clone(),
    ]);
    let violations = hybrid_rope_violations(&declaration);
    assert!(violations.iter().any(|v| v.contains("重复")));
}

#[test]
fn hybrid_rope_rejects_unknown_layer_type() {
    let mut declaration = spark_like_declaration();
    declaration.layer_types = Some(vec!["sliding_attention".into(), "mystery".into()]);
    let violations = hybrid_rope_violations(&declaration);
    assert!(violations.iter().any(|v| v.contains("不在 hybrid_rope")));
}

#[test]
fn effective_rope_dim_floors_to_even() {
    assert_eq!(effective_rope_dim(128, 0.25).unwrap(), 32);
    assert_eq!(effective_rope_dim(128, 1.0).unwrap(), 128);
    // 奇数 rope_dim 本身就是违例（频率配对未定义）——在入口拒绝，不静默取偶。
    assert!(effective_rope_dim(7, 1.0).is_err());
    assert!(effective_rope_dim(4, 0.1).is_err());
    assert!(effective_rope_dim(0, 1.0).is_err());
}

// ---- G2：注意力输出门控 ----

#[test]
fn output_gate_capacity_for_spark_like_arch() {
    let mut declaration = spark_like_declaration();
    declaration.hybrid_rope = None;
    let gate = evaluate_attention_output_gate(&declaration, true, "per_head_scalar").expect("ready");
    assert!(gate.gate_declared);
    assert_eq!(gate.gate_parameters, Some(32));
    assert_eq!(gate.effective_head_upper_bound, Some(32));
    assert!(gate.gate_parameter_share.unwrap() > 0.0);
}

#[test]
fn output_gate_undeclared_is_missing_not_zero() {
    let mut declaration = spark_like_declaration();
    declaration.hybrid_rope = None;
    let gate = evaluate_attention_output_gate(&declaration, false, "per_head_scalar").expect("ok");
    assert_eq!(gate.status, "missing");
    assert!(gate.gate_parameters.is_none(), "未声明不得补 0");
}

#[test]
fn output_gate_rejects_unknown_granularity() {
    let mut declaration = spark_like_declaration();
    declaration.hybrid_rope = None;
    assert!(evaluate_attention_output_gate(&declaration, true, "per_tensor").is_err());
}
