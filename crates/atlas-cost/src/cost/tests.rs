use super::*;
use atlas_formula::library;
use crate::SCHEMA_HARDWARE_PARAMS;

fn hardware() -> HardwareParams {
    HardwareParams {
        schema: SCHEMA_HARDWARE_PARAMS.into(),
        p_peak: 1.0e12,
        b_fast: 1.0e11,
        s_fast: 16 * 1024 * 1024,
        p_io: 4,
    }
}

fn formula_scalar(name: &str, args: &[atlas_formula::Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        atlas_formula::Value::Scalar(v) => v,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

fn full_request() -> CostRequest {
    CostRequest {
        op: OpSemantics::Matmul { m: 2, k: 3, n: 4 },
        dtype: "f32".into(),
        hardware: hardware(),
        graph: vec![],
        fusion_group: vec![],
        tensor_elements: BTreeMap::new(),
        checkpoint: Some(CheckpointParams {
            layers: 12.0,
            per_layer_bytes: 100.0,
            per_ckpt_bytes: 1.0,
            per_layer_flops: Some(100.0),
        }),
        io: Some(IoParams {
            n: 8,
            s: 16,
            block: Some(2),
        }),
    }
}

#[test]
fn dtype_bytes_table() {
    assert_eq!(dtype_bytes("f64").unwrap(), 8);
    assert_eq!(dtype_bytes("f32").unwrap(), 4);
    assert_eq!(dtype_bytes("f16").unwrap(), 2);
    assert!(matches!(
        dtype_bytes("int8"),
        Err(CostError::Missing(_))
    ));
}

#[test]
fn matmul_cost_closed_form() {
    let cost = op_cost(&OpSemantics::Matmul { m: 2, k: 3, n: 4 }, "f32").unwrap();
    assert_eq!(cost.flops, 2 * 2 * 3 * 4);
    assert_eq!(cost.bytes, (2 * 3 + 3 * 4 + 2 * 4) * 4);
}

#[test]
fn arithmetic_intensity_and_roofline() {
    let hw = hardware();
    // β = 1e12/1e11 = 10
    assert!((machine_balance(&hw).unwrap() - 10.0).abs() < 1e-9);
    // AI = 48/104 ≈ 0.4615 < 10 ⇒ memory bound
    let ai = arithmetic_intensity(48, 104).unwrap();
    assert!(matches!(
        roofline_class(ai, &hw).unwrap(),
        RooflineClass::MemoryBound
    ));
    assert!((attainable_flops(ai, &hw).unwrap() - ai * 1.0e11).abs() < 1e-3);
    assert!(matches!(
        arithmetic_intensity(10, 0),
        Err(CostError::Undetermined(_))
    ));
}

#[test]
fn io_bounds() {
    // n=8, S=16 ⇒ Q_min = 512/4 = 128
    assert!((hk_lower_bound(8, 16).unwrap() - 128.0).abs() < 1e-12);
    assert!(matches!(
        hk_lower_bound(8, 2),
        Err(CostError::Undetermined(_))
    ));
    // 分块 b=2：Q = 2·64 + 2·512/2 = 128 + 512 = 640
    assert_eq!(blocked_matmul_io(8, 2).unwrap(), 640);
    // 朴素：512 + 128 = 640
    assert_eq!(naive_matmul_io(8), 640);
}

#[test]
fn checkpoint_closed_form() {
    // k* = sqrt(a·L/c) = sqrt(100·12/1) = sqrt(1200)
    let k = checkpoint_k_star(12.0, 100.0, 1.0).unwrap();
    assert!((k - 1200.0f64.sqrt()).abs() < 1e-12);
    // M(k*) = a·L/k* + c·k* = 1200/k* + k*
    let m = checkpoint_memory(12.0, 100.0, 1.0, k).unwrap();
    assert!((m - (1200.0 / k + k)).abs() < 1e-9);
    assert!(matches!(
        checkpoint_memory(12.0, 100.0, 1.0, 0.0),
        Err(CostError::Missing(_))
    ));
}

#[test]
fn fusion_legal_and_illegal() {
    let mut request = CostRequest {
        op: OpSemantics::ElementwiseBinary { n_elem: 8 },
        dtype: "f32".into(),
        hardware: hardware(),
        graph: vec![FusionEdge {
            from: "a".into(),
            to: "b".into(),
        }],
        fusion_group: vec!["a".into(), "b".into()],
        tensor_elements: BTreeMap::from([("a".to_string(), 2u64), ("b".to_string(), 2u64)]),
        checkpoint: None,
        io: None,
    };
    let cert = evaluate_fusion_certificate(&request).unwrap();
    assert_eq!(cert.verdict, "legal");
    assert_eq!(cert.max_live_bytes, Some(16));

    // 缺张量元素数 ⇒ C2 不可判，不能按张量个数冒充字节。
    let unsized_request = CostRequest {
        tensor_elements: BTreeMap::new(),
        ..request.clone()
    };
    let cert = evaluate_fusion_certificate(&unsized_request).unwrap();
    assert_eq!(cert.verdict, "illegal");
    assert!(cert
        .failed_conditions
        .iter()
        .any(|c| c.starts_with("C2_tensor_size_unknown")));

    // 图有环 ⇒ illegal
    request.graph.push(FusionEdge {
        from: "b".into(),
        to: "a".into(),
    });
    let cert = evaluate_fusion_certificate(&request).unwrap();
    assert_eq!(cert.verdict, "illegal");
    assert!(cert
        .failed_conditions
        .iter()
        .any(|c| c.starts_with("C1b_cycle")));
}

#[test]
fn requests_ready() {
    let request = CostRequest {
        op: OpSemantics::Matmul { m: 2, k: 3, n: 4 },
        dtype: "f32".into(),
        hardware: hardware(),
        graph: vec![],
        fusion_group: vec![],
        tensor_elements: BTreeMap::new(),
        checkpoint: Some(CheckpointParams {
            layers: 12.0,
            per_layer_bytes: 100.0,
            per_ckpt_bytes: 1.0,
            per_layer_flops: None,
        }),
        io: Some(IoParams {
            n: 8,
            s: 16,
            block: Some(2),
        }),
    };
    let cost = evaluate_op_cost(&request).unwrap();
    assert_eq!(cost.status, "ready");
    let io = evaluate_io_bound(&request).unwrap();
    assert!((io.q_min.unwrap() - 128.0).abs() < 1e-12);
    let plan = evaluate_checkpoint_plan(&request).unwrap();
    assert!((plan.k_star.unwrap() - 1200.0f64.sqrt()).abs() < 1e-12);
}

#[test]
fn production_binds_formula_not_shadow_arithmetic() {
    let lib = library();
    for name in [
        "cost_machine_balance",
        "cost_arithmetic_intensity",
        "cost_attainable_flops",
        "io_hk_bound",
        "io_gap_ratio",
        "ckpt_k_star",
        "ckpt_memory",
        "ckpt_memory_recursive",
        "ckpt_recompute_flops",
    ] {
        assert!(lib.get(name).is_some(), "绑定的公式必须可解析: {name}");
    }
    let request = full_request();

    let cost = evaluate_op_cost(&request).unwrap();
    let bindings = &cost.provenance["formula_bindings"];
    assert_eq!(bindings["arithmetic_intensity"].as_str(), Some("cost_arithmetic_intensity"));
    assert_eq!(bindings["attainable_flops"].as_str(), Some("cost_attainable_flops"));
    assert_eq!(cost.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let formula_ai = formula_scalar(
        "cost_arithmetic_intensity",
        &[atlas_formula::Value::Scalar(48.0), atlas_formula::Value::Scalar(104.0)],
    );
    assert_eq!(cost.arithmetic_intensity, Some(formula_ai), "生产值必须来自公式求值器");

    let io = evaluate_io_bound(&request).unwrap();
    let bindings = &io.provenance["formula_bindings"];
    assert_eq!(bindings["q_min"].as_str(), Some("io_hk_bound"));
    assert_eq!(bindings["gap_ratio"].as_str(), Some("io_gap_ratio"));
    assert_eq!(io.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let formula_qmin = formula_scalar(
        "io_hk_bound",
        &[atlas_formula::Value::Scalar(8.0), atlas_formula::Value::Scalar(16.0)],
    );
    assert_eq!(io.q_min, Some(formula_qmin));
    let formula_gap = formula_scalar(
        "io_gap_ratio",
        &[atlas_formula::Value::Scalar(640.0), atlas_formula::Value::Scalar(128.0)],
    );
    assert_eq!(io.gap_ratio, Some(formula_gap));

    let plan = evaluate_checkpoint_plan(&request).unwrap();
    let bindings = &plan.provenance["formula_bindings"];
    assert_eq!(bindings["k_star"].as_str(), Some("ckpt_k_star"));
    assert_eq!(bindings["memory_at_k_star"].as_str(), Some("ckpt_memory"));
    assert_eq!(bindings["recompute_flops"].as_str(), Some("ckpt_recompute_flops"));
    assert_eq!(plan.provenance["evaluator"].as_str(), Some("atlas_formula"));
    let formula_k = formula_scalar(
        "ckpt_k_star",
        &[
            atlas_formula::Value::Scalar(12.0),
            atlas_formula::Value::Scalar(100.0),
            atlas_formula::Value::Scalar(1.0),
        ],
    );
    assert_eq!(plan.k_star, Some(formula_k));
    let formula_recompute = formula_scalar(
        "ckpt_recompute_flops",
        &[atlas_formula::Value::Scalar(12.0), atlas_formula::Value::Scalar(100.0)],
    );
    assert_eq!(plan.recompute_flops, Some(formula_recompute));
}

#[test]
fn cost_laws_match_independent_oracle_across_parameters() {
    // 手算闭式真值，不取自被测实现。
    let hw = hardware();
    // β = 1e12/1e11 = 10。
    assert!((machine_balance(&hw).unwrap() - 10.0).abs() < 1e-9);
    // AI = 48/104；可达 = min(1e12, AI·1e11) = AI·1e11。
    let ai = arithmetic_intensity(48, 104).unwrap();
    assert!((ai - 48.0 / 104.0).abs() < 1e-12);
    assert!((attainable_flops(ai, &hw).unwrap() - (48.0 / 104.0) * 1.0e11).abs() < 1e-3);
    // 算力受限侧：AI = 100 > β = 10 ⇒ 可达 = P_peak。
    assert_eq!(attainable_flops(100.0, &hw).unwrap(), 1.0e12);
    // Hong–Kung：n=8, S=16 ⇒ 512/4 = 128；n=4, S=4 ⇒ 64/2 = 32。
    assert!((hk_lower_bound(8, 16).unwrap() - 128.0).abs() < 1e-12);
    assert!((hk_lower_bound(4, 4).unwrap() - 32.0).abs() < 1e-12);
    // gap = 640/128 = 5。
    let io = evaluate_io_bound(&full_request()).unwrap();
    assert_eq!(io.gap_ratio, Some(5.0));
    // k* = sqrt(1200)；M(k*) = 1200/k* + k* = 2·sqrt(1200)。
    let k = checkpoint_k_star(12.0, 100.0, 1.0).unwrap();
    assert!((k - 1200.0f64.sqrt()).abs() < 1e-12);
    let m = checkpoint_memory(12.0, 100.0, 1.0, k).unwrap();
    assert!((m - 2.0 * 1200.0f64.sqrt()).abs() < 1e-9);
    // 递归内存：L=16, k=3 ⇒ 3·ln16/ln4 = 6。
    assert!((checkpoint_memory_recursive(16.0, 3.0).unwrap() - 6.0).abs() < 1e-12);
    // 重计算 FLOPs = 12 × 100 = 1200。
    let plan = evaluate_checkpoint_plan(&full_request()).unwrap();
    assert_eq!(plan.recompute_flops, Some(1200.0));
}

#[test]
fn out_of_domain_facts_are_undetermined_not_fabricated() {
    assert!(matches!(arithmetic_intensity(10, 0), Err(CostError::Undetermined(_))));
    assert!(matches!(hk_lower_bound(8, 2), Err(CostError::Undetermined(_))));
    assert!(matches!(checkpoint_memory(12.0, 100.0, 1.0, 0.0), Err(CostError::Missing(_))));
    assert!(matches!(checkpoint_k_star(0.0, 100.0, 1.0), Err(CostError::Missing(_))));
    assert!(matches!(checkpoint_memory_recursive(16.0, 0.0), Err(CostError::Missing(_))));
    let zero_bandwidth = HardwareParams { b_fast: 0.0, ..hardware() };
    assert!(matches!(machine_balance(&zero_bandwidth), Err(CostError::Undetermined(_))));
    // NaN/Inf 无法经 JSON 抵达；直接构造硬件参数验公式求值器的有限性守卫。
    let nan_peak = HardwareParams { p_peak: f64::NAN, ..hardware() };
    assert!(matches!(machine_balance(&nan_peak), Err(CostError::Undetermined(_))));
    // Q_min = 0（n=0）⇒ 上界/下界比无定义，不补 0。
    let mut request = full_request();
    request.io = Some(IoParams { n: 0, s: 16, block: None });
    match evaluate_io_bound(&request) {
        Err(CostError::Undetermined(reason)) => assert!(reason.contains("gap_ratio_undefined"), "{reason}"),
        other => panic!("Q_min=0 必须产出 Undetermined，得到 {other:?}"),
    }
    // 每层 FLOPs 非有限 / 负 ⇒ undetermined。
    let mut request = full_request();
    request.checkpoint.as_mut().unwrap().per_layer_flops = Some(-1.0);
    assert!(matches!(evaluate_checkpoint_plan(&request), Err(CostError::Undetermined(_))));
}
