//! atlas-explore 的 crate 内测试。

use std::collections::BTreeMap;

use serde_json::{json, Map, Value as JsonValue};

use atlas_core::{BundleKind, Caliber, DType, Digest, Scope, Unit};
use atlas_store::{Store, ValuePayload};

use crate::measure::base64_decode;

use super::*;

// -----------------------------------------------------------------------
// 测试夹具
// -----------------------------------------------------------------------

fn text(value: &str) -> FactorValue {
    FactorValue::Text(value.to_string())
}

fn sample_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none"), text("lora.s2000")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "base_bits".to_string(),
            values: vec![FactorValue::Int(8), FactorValue::Int(4)],
            role: FactorRole::Bits,
        },
    ])
    .expect("空间合法")
}

fn sample_caliber(rowset: &str, n: u64) -> Caliber {
    Caliber {
        estimator: "atlas_forward.run_row".to_string(),
        rowset: rowset.to_string(),
        n,
        aggregation: "mean_over_rows(mean_over_positions)".to_string(),
        scope: Scope::NotApplicable,
        extra: Map::new(),
    }
}

fn sample_readout(key: &str, rowset: &str, values: Vec<f64>) -> Readout {
    let shape = vec![values.len() as u64];
    Readout {
        key: key.to_string(),
        kind: BundleKind::Vector,
        unit: Unit::Count,
        shape,
        values,
        caliber: sample_caliber(rowset, 32),
        source: None,
    }
}

fn base_request() -> InterventionRequest {
    InterventionRequest::new("bonsai2:2000")
}

fn outcome(score: f64) -> ExperimentOutcome {
    ExperimentOutcome {
        score,
        arms: Vec::new(),
        snapshot_digests: Vec::new(),
        deltas: Vec::new(),
        gpu_sec: 1,
        rows: 4,
        created: "2026-10-21T13:00:00+0800".to_string(),
    }
}

// -----------------------------------------------------------------------
// 负例 1：口径不兼容被拒（EXPLORE §3 验收 1）
// -----------------------------------------------------------------------

#[test]
fn caliber_mismatch_rowset_is_refused() {
    let a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0, 2.0]);
    let b = sample_readout("inner.eff_rank", "FINAL3", vec![3.0, 4.0]);
    let error = delta(&a, &b).expect_err("行集不同必须拒绝");
    let message = error.to_string();
    assert!(
        message.contains("行集不同（pool_compliant vs FINAL3）"),
        "错误信息要指名行集：{message}"
    );
    assert!(
        message.contains("不可相减"),
        "错误信息要说清不可相减：{message}"
    );
    assert!(
        matches!(error, ExploreError::CaliberMismatch { .. }),
        "应是口径不兼容错误：{message}"
    );
}

#[test]
fn caliber_mismatch_estimator_is_refused() {
    let mut a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0]);
    let mut b = sample_readout("inner.eff_rank", "pool_compliant", vec![2.0]);
    a.caliber.estimator = "atlas_forward.run_row".to_string();
    b.caliber.estimator = "atlas_forward.run_batch".to_string();
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::CaliberMismatch { .. })
    ));
}

#[test]
fn caliber_mismatch_n_is_refused() {
    let a = sample_readout("inner.eff_rank", "pool_compliant", vec![1.0]);
    let mut b = sample_readout("inner.eff_rank", "pool_compliant", vec![2.0]);
    b.caliber.n = 64;
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::CaliberMismatch { .. })
    ));
}

// -----------------------------------------------------------------------
// 负例 2：未知原语报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn unknown_primitive_is_refused() {
    let error = PrimitiveKind::from_name("frobnicate").expect_err("未知原语必须报错");
    let message = error.to_string();
    assert!(message.contains("未知原语"), "错误信息要说明：{message}");
    assert!(
        message.contains("mount") && message.contains("quantize"),
        "错误信息要列出可用原语：{message}"
    );
    assert!(matches!(error, ExploreError::UnknownPrimitive { .. }));
}

// -----------------------------------------------------------------------
// 负例 3：消融不存在的头报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn ablate_missing_head_is_refused() {
    let catalog = TargetCatalog::new(
        vec!["L0".to_string(), "L1".to_string()],
        vec!["L0H0".to_string(), "L0H1".to_string()],
        vec!["mlp.0".to_string()],
    );
    let primitive = Primitive::ablate("heads.L0H9");
    let error = primitive
        .validate(&catalog)
        .expect_err("消融不存在的头必须报错");
    let message = error.to_string();
    assert!(
        message.contains("消融目标不存在"),
        "错误信息要说明：{message}"
    );
    assert!(
        message.contains("L0H0"),
        "错误信息要给出已知目标：{message}"
    );
    assert!(matches!(error, ExploreError::AblateTargetMissing { .. }));
}

#[test]
fn ablate_existing_head_is_accepted() {
    let catalog = TargetCatalog::new(
        vec!["L0".to_string()],
        vec!["L0H0".to_string(), "L0H1".to_string()],
        vec![],
    );
    Primitive::ablate("heads.L0H0")
        .validate(&catalog)
        .expect("存在的头应通过");
    Primitive::ablate("heads.L0H0_L0H1")
        .validate(&catalog)
        .expect("区间内的头都存在，应通过");
}

#[test]
fn ablate_range_with_missing_member_is_refused() {
    let catalog = TargetCatalog::new(vec!["L0".to_string()], vec!["L0H0".to_string()], vec![]);
    // L0H1 不存在 ⇒ 整个区间不合法（不能只消融「存在的那一半」）。
    assert!(matches!(
        Primitive::ablate("heads.L0H0_L0H1").validate(&catalog),
        Err(ExploreError::AblateTargetMissing { .. })
    ));
}

// -----------------------------------------------------------------------
// 负例 4：不支持的位宽报错（EXPLORE §3 验收 5）
// -----------------------------------------------------------------------

#[test]
fn unsupported_bits_is_refused() {
    let error = Primitive::quantize(5, None).expect_err("位宽 5 必须拒绝");
    let message = error.to_string();
    assert!(
        message.contains("不支持的位宽：5"),
        "错误信息要说明：{message}"
    );
    assert!(
        message.contains("8/6/4/3/2"),
        "错误信息要列出支持集：{message}"
    );
    assert!(matches!(error, ExploreError::UnsupportedBits { bits: 5 }));
    // 构造器会拦 ⇒ 直接构出来的也必须被 validate 拦下。
    let raw = Primitive::Quantize {
        bits: 5,
        scheme: None,
    };
    assert!(matches!(
        raw.validate(&TargetCatalog::default()),
        Err(ExploreError::UnsupportedBits { bits: 5 })
    ));
}

#[test]
fn supported_bits_are_accepted() {
    for bits in SUPPORTED_BITS {
        Primitive::quantize(bits, None).expect("支持集内的位宽应通过");
    }
}

// -----------------------------------------------------------------------
// 负例 5：超预算停止（EXPLORE §3 验收 3）
// -----------------------------------------------------------------------

#[test]
fn budget_stops_the_scheduler() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let first = scheduler
        .next_experiment()
        .expect("规划应成功")
        .expect("应有一个计划");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    let second = scheduler.next_experiment().expect("规划不应报错");
    assert!(second.is_none(), "超过预算后必须停");
    assert_eq!(
        scheduler.stop_reason(),
        Some(StopReason::BudgetExhausted),
        "停止原因应是预算用尽"
    );
    assert!(
        scheduler.stop_why().contains("已达预算"),
        "停止原因要写进记录：{}",
        scheduler.stop_why()
    );
    assert_eq!(scheduler.experiments().len(), 1);
    assert_eq!(first.id, "exp-0001");
}

#[test]
fn gpu_budget_stops_the_scheduler() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::with_gpu(100, 3),
        SchedulerConfig::default(),
        base_request(),
    );
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    scheduler.next_experiment().expect("规划应成功");
    scheduler.record(outcome(1.0)).expect("记录应成功");
    assert!(scheduler.next_experiment().expect("规划不应报错").is_none());
    assert_eq!(scheduler.stop_reason(), Some(StopReason::BudgetExhausted));
}

// -----------------------------------------------------------------------
// 负例 6：seed 决定性（EXPLORE §3 验收 2）
// -----------------------------------------------------------------------

/// 三因子的空间：局部搜索阶段会出现「两个因子方差并列」的平局。
fn tie_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "alpha".to_string(),
            values: vec![text("none"), text("a1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "beta".to_string(),
            values: vec![text("none"), text("b1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "gamma".to_string(),
            values: vec![text("none"), text("g1")],
            role: FactorRole::Adapter,
        },
    ])
    .expect("空间合法")
}

/// 两个因子的空间：局部搜索阶段不会有平局（alpha 的方差明显更大，
/// 而唯一还有未测邻居的因子是 beta）。
fn no_tie_space() -> HypothesisSpace {
    HypothesisSpace::new(vec![
        Factor {
            name: "alpha".to_string(),
            values: vec![text("none"), text("a1")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "beta".to_string(),
            values: vec![text("none"), text("b1")],
            role: FactorRole::Adapter,
        },
    ])
    .expect("空间合法")
}

/// 跑一遍，返回每一步的 (实验 id, 假设点键, 为什么)。
fn run_space(space: HypothesisSpace, seed: u64) -> Vec<(String, String, String)> {
    let mut scheduler = Scheduler::new(
        space,
        seed,
        Budget::new(64),
        SchedulerConfig::default(),
        base_request(),
    );
    let mut trace = Vec::new();
    loop {
        let next = match scheduler.next_experiment() {
            Ok(Some(next)) => next,
            Ok(None) => break,
            Err(error) => panic!("规划不应报错：{error}"),
        };
        let score = match next.point.get("alpha") {
            Some(value) if *value == text("a1") => 5.0,
            _ => 1.0,
        };
        trace.push((next.id.clone(), next.point.key(), next.why.clone()));
        scheduler.record(outcome(score)).expect("记录应成功");
    }
    trace
}

#[test]
fn same_seed_gives_same_sequence() {
    let first = run_space(tie_space(), 42);
    let second = run_space(tie_space(), 42);
    assert_eq!(first, second, "同 seed ⇒ 同实验序列（可回放）");
}

#[test]
fn different_seeds_agree_when_no_tie() {
    let first = run_space(no_tie_space(), 42);
    let second = run_space(no_tie_space(), 7);
    assert_eq!(
        first, second,
        "没有并列时 seed 不应影响序列（seed 只用来打破并列）"
    );
}

#[test]
fn tie_break_is_recorded_with_the_seed() {
    let trace = run_space(tie_space(), 42);
    let tie_why = trace
        .iter()
        .find(|(_, _, why)| why.contains("局部搜索"))
        .map(|(_, _, why)| why.clone())
        .expect("应有一次局部搜索");
    assert!(tie_why.contains("并列最大"), "并列必须写进 why：{tie_why}");
    assert!(
        tie_why.contains("seed 42"),
        "并列时必须记下用了哪个 seed：{tie_why}"
    );
}

#[test]
fn spread_phase_covers_every_factor_value() {
    let space = sample_space();
    let steps = space.one_factor_at_a_time();
    // adapter 有 2 个取值、base_bits 有 2 个取值，基线各取 1 个
    // ⇒ 铺开步数 = (2-1) + (2-1) = 2。
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0].factor, "adapter");
    assert_eq!(steps[1].factor, "base_bits");
    // 基线是每个因子的第一个取值。
    assert_eq!(steps[0].baseline_value, text("none"));
    assert_eq!(steps[1].baseline_value, FactorValue::Int(8));
}

// -----------------------------------------------------------------------
// 差分算子
// -----------------------------------------------------------------------

#[test]
fn delta_over_vector_matrix_and_tensor3() {
    let vector_a = sample_readout("k", "pool", vec![1.0, 2.0, 3.0]);
    let vector_b = sample_readout("k", "pool", vec![4.0, 6.0, 8.0]);
    let vector_delta = delta(&vector_a, &vector_b).expect("向量可相减");
    assert_eq!(vector_delta.values, vec![3.0, 4.0, 5.0]);
    assert_eq!(vector_delta.rank, Rank::Vector);

    let mut matrix_a = vector_a.clone();
    matrix_a.shape = vec![2, 2];
    matrix_a.values = vec![1.0, 2.0, 3.0, 4.0];
    let mut matrix_b = matrix_a.clone();
    matrix_b.values = vec![2.0, 4.0, 6.0, 8.0];
    let matrix_delta = delta(&matrix_a, &matrix_b).expect("矩阵可相减");
    assert_eq!(matrix_delta.values, vec![1.0, 2.0, 3.0, 4.0]);
    assert_eq!(matrix_delta.rank, Rank::Matrix);

    let mut tensor_a = matrix_a.clone();
    tensor_a.shape = vec![2, 2, 2];
    tensor_a.values = (0..8).map(|n| n as f64).collect();
    let mut tensor_b = tensor_a.clone();
    tensor_b.values = (0..8).map(|n| (n + 1) as f64).collect();
    let tensor_delta = delta(&tensor_a, &tensor_b).expect("3D 可相减");
    assert_eq!(tensor_delta.values, vec![1.0; 8]);
    assert_eq!(tensor_delta.rank, Rank::Tensor3);
}

#[test]
fn delta_refuses_shape_mismatch() {
    let a = sample_readout("k", "pool", vec![1.0, 2.0]);
    let b = sample_readout("k", "pool", vec![1.0, 2.0, 3.0]);
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::ShapeMismatch { .. })
    ));
}

#[test]
fn delta_refuses_key_mismatch() {
    let a = sample_readout("k1", "pool", vec![1.0]);
    let b = sample_readout("k2", "pool", vec![2.0]);
    assert!(matches!(
        delta(&a, &b),
        Err(ExploreError::KeyMismatch { .. })
    ));
}

#[test]
fn rank_beyond_three_is_refused() {
    let shape = vec![2, 2, 2, 2];
    assert!(matches!(
        Rank::of_shape(&shape),
        Err(ExploreError::UnsupportedRank { rank: 4 })
    ));
}

#[test]
fn delta_delta_is_the_interaction_term() {
    let a = sample_readout("k", "pool", vec![0.0]);
    let b = sample_readout("k", "pool", vec![2.0]);
    let c = sample_readout("k", "pool", vec![6.0]);
    let first = delta(&a, &b).expect("可相减");
    let second = delta(&b, &c).expect("可相减");
    let interaction = delta_delta(&first, &second).expect("可求二阶差");
    // (6-2) - (2-0) = 2
    assert_eq!(interaction.values, vec![2.0]);
}

#[test]
fn relative_change_marks_zero_base_as_none() {
    let base = sample_readout("k", "pool", vec![0.0, 4.0]);
    let other = sample_readout("k", "pool", vec![1.0, 6.0]);
    let change = relative_change(&base, &other).expect("可算相对变化");
    assert_eq!(change.values[0], None, "基数为 0 不得出现 Inf");
    assert_eq!(change.values[1], Some(0.5));
}

#[test]
fn sign_consistency_counts_agreement() {
    let a = sample_readout("k", "pool", vec![1.0]);
    let b = sample_readout("k", "pool", vec![3.0]);
    let c = sample_readout("k", "pool", vec![5.0]);
    let up = delta(&a, &b).expect("可相减");
    let up2 = delta(&b, &c).expect("可相减");
    let down = delta(&b, &a).expect("可相减");
    let same = sign_consistency(&[&up, &up2]).expect("可算一致性");
    assert_eq!(same.agreement_ratio(), 1.0, "同向应算一致");
    assert_eq!(same.n_unanimous, 1);
    let mixed = sign_consistency(&[&up, &down]).expect("可算一致性");
    assert_eq!(mixed.agreement_ratio(), 0.0, "反向不算一致");
    assert_eq!(mixed.n_positive, 1);
    assert_eq!(mixed.n_negative, 1);
}

// -----------------------------------------------------------------------
// 假设空间与原语
// -----------------------------------------------------------------------

#[test]
fn space_rejects_duplicate_factor_names() {
    let result = HypothesisSpace::new(vec![
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none")],
            role: FactorRole::Adapter,
        },
        Factor {
            name: "adapter".to_string(),
            values: vec![text("none")],
            role: FactorRole::Adapter,
        },
    ]);
    assert!(matches!(result, Err(ExploreError::InvalidSpace { .. })));
}

#[test]
fn full_cartesian_refuses_large_space() {
    let space = sample_space();
    assert_eq!(space.full_cartesian(16).expect("小空间应可展开").len(), 4);
    assert!(matches!(
        space.full_cartesian(2),
        Err(ExploreError::SpaceTooLarge { .. })
    ));
}

#[test]
fn factor_values_translate_to_primitives() {
    let space = sample_space();
    let scheduler = Scheduler::new(
        space.clone(),
        1,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let mut point = space.baseline();
    point.set("adapter", text("lora.s2000"));
    point.set("base_bits", FactorValue::Int(4));
    let primitives = scheduler
        .primitives_for(&point)
        .expect("取值应能翻译成原语");
    assert_eq!(primitives.len(), 2);
    assert!(primitives.contains(&Primitive::mount("lora.s2000")));
    assert!(primitives.contains(&Primitive::Quantize {
        bits: 4,
        scheme: None
    }));
}

#[test]
fn baseline_point_produces_only_the_quantize_primitive() {
    let space = sample_space();
    let scheduler = Scheduler::new(
        space.clone(),
        1,
        Budget::new(1),
        SchedulerConfig::default(),
        base_request(),
    );
    let primitives = scheduler
        .primitives_for(&space.baseline())
        .expect("基线应能翻译");
    // 基线是 adapter=none（不挂）、base_bits=8（8 位底座本身是一项干预）。
    assert_eq!(primitives.len(), 1);
    assert_eq!(
        primitives[0],
        Primitive::Quantize {
            bits: 8,
            scheme: None
        }
    );
}

#[test]
fn request_carries_primitives_and_follows_protocol_shape() {
    let request = InterventionRequest {
        model: "bonsai2:2000".to_string(),
        probe: None,
        adapter: Some("lora.s2000".to_string()),
        rows: Some(vec!["row-1".to_string()]),
        cut: Some(256),
        rowset: Some("pool_compliant".to_string()),
        primitives: vec![Primitive::mount("lora.s2000")],
    };
    let line = request.to_protocol_line().expect("应能序列化");
    let value: JsonValue = serde_json::from_str(&line).expect("应是合法 JSON");
    assert_eq!(value["op"], json!("intervene"));
    assert_eq!(value["model"], json!("bonsai2:2000"));
    assert_eq!(value["adapter"], json!("lora.s2000"));
    assert_eq!(value["rowset"], json!("pool_compliant"));
    assert_eq!(value["cut"], json!(256));
    assert_eq!(value["primitives"][0]["primitive"], json!("mount"));
}

#[test]
fn conflicting_mount_adapters_are_refused() {
    let request = InterventionRequest {
        model: "bonsai2:2000".to_string(),
        probe: None,
        adapter: Some("lora.s2000".to_string()),
        rows: None,
        cut: None,
        rowset: None,
        primitives: Vec::new(),
    };
    let set = PrimitiveSet(vec![Primitive::mount("lora.s3100")]);
    assert!(matches!(
        set.fold_into(&request),
        Err(ExploreError::ConflictingPrimitives { .. })
    ));
}

// -----------------------------------------------------------------------
// 实验记录
// -----------------------------------------------------------------------

#[test]
fn experiment_record_round_trip() {
    let mut point = HypothesisPoint::new();
    point.set("adapter", text("lora.s2000"));
    point.set("base_bits", FactorValue::Int(4));
    let record = ExperimentRecord::new(
        "exp-0007",
        point.clone(),
        vec!["bf16".to_string(), "q4".to_string()],
        Evidence {
            snapshot_digests: vec![Digest("aa".to_string())],
            deltas: Vec::new(),
        },
        "信息增益最高：base_bits 的方差最大",
        Cost {
            gpu_sec: 812,
            rows: 32,
        },
        "2026-10-21T13:00:00+0800",
    );
    let json_text = serde_json::to_string(&record).expect("应能序列化");
    let back: ExperimentRecord = serde_json::from_str(&json_text).expect("应能反序列化");
    assert_eq!(back, record);
    let value: JsonValue = serde_json::from_str(&json_text).expect("应是合法 JSON");
    assert_eq!(value["id"], json!("exp-0007"));
    assert_eq!(value["hypothesis"]["adapter"], json!("lora.s2000"));
    assert_eq!(value["hypothesis"]["base_bits"], json!(4));
    assert_eq!(value["protocol"], json!("atlas.protocol/1"));
    assert_eq!(value["cost"]["gpu_sec"], json!(812));
    assert_eq!(value["engine_version"], json!(ENGINE_VERSION));
}

#[test]
fn scheduler_records_why_and_evidence() {
    let mut scheduler = Scheduler::new(
        sample_space(),
        42,
        Budget::new(4),
        SchedulerConfig::default(),
        base_request(),
    );
    let next = scheduler
        .next_experiment()
        .expect("规划应成功")
        .expect("应有计划");
    assert!(next.why.contains("基线"), "第一步应是基线：{}", next.why);
    let mut result = outcome(1.0);
    result.snapshot_digests = vec![Digest("bb".to_string())];
    result.deltas = vec![Digest("cc".to_string())];
    let record = scheduler.record(result).expect("记录应成功");
    assert_eq!(record.id, next.id);
    assert_eq!(record.why, next.why);
    assert_eq!(record.evidence.snapshot_digests.len(), 1);
    assert_eq!(record.evidence.deltas.len(), 1);
    assert_eq!(record.step, Some(1));
    assert!(record.request.is_some(), "记录里必须有请求才能回放");
    assert!(record.primitives.is_some());
}

// -----------------------------------------------------------------------
// 值解码与证据可复算
// -----------------------------------------------------------------------

#[test]
fn base64_decoder_matches_known_vectors() {
    assert_eq!(
        base64_decode("aGVsbG8=").expect("应能解码"),
        b"hello".to_vec()
    );
    assert_eq!(
        base64_decode("aGVsbG8h").expect("应能解码"),
        b"hello!".to_vec()
    );
    // 单字节的双填充也是合法的。
    assert_eq!(base64_decode("QQ==").expect("应能解码"), b"A".to_vec());
    assert!(base64_decode("aGVsbG8").is_err(), "长度不对应报错");
    assert!(base64_decode("a*=b").is_err(), "非法字符应报错");
    assert!(base64_decode("=AAA").is_err(), "填充位靠前应报错");
    assert!(base64_decode("AB=C").is_err(), "填充位之后还有数据应报错");
}

#[test]
fn values_decode_little_endian() {
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&1.5f64.to_le_bytes());
    bytes.extend_from_slice(&(-2.5f64).to_le_bytes());
    let readout = Readout::from_parts(
        "k",
        BundleKind::Vector,
        Unit::Count,
        sample_caliber("pool", 2),
        DType::F64,
        &[2],
        &bytes,
    )
    .expect("应能解码");
    assert_eq!(readout.values, vec![1.5, -2.5]);
}

#[test]
fn value_length_mismatch_is_refused() {
    let error = Readout::from_parts(
        "k",
        BundleKind::Vector,
        Unit::Count,
        sample_caliber("pool", 2),
        DType::F64,
        &[2],
        &[0u8; 8],
    )
    .expect_err("长度对不上必须报错");
    assert!(matches!(error, ExploreError::ValueLengthMismatch { .. }));
}

#[test]
fn delta_is_recomputable_from_the_store() {
    let dir = std::env::temp_dir().join(format!("atlas-explore-store-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let store = Store::open(&dir).expect("应能开库");

    let meta = |key: &str, rowset: &str| {
        let mut axes = BTreeMap::new();
        axes.insert(
            "position".to_string(),
            atlas_core::Axis {
                name: "position".to_string(),
                labels: vec![JsonValue::from(0i64)],
            },
        );
        atlas_core::BundleMeta {
            schema: atlas_core::SCHEMA_BUNDLE.to_string(),
            level: None,
            key: key.to_string(),
            kind: BundleKind::Vector,
            unit: Unit::Count,
            axes,
            axis_of_dim: vec!["position".to_string()],
            caliber: sample_caliber(rowset, 32),
            provenance: atlas_core::Provenance {
                artifact: Some("snap-001".to_string()),
                script: Some("python -m atlas_runtime.probes.inner".to_string()),
                model_hash: Some("deadbeef".to_string()),
                snapshot_id: Some("snap-001".to_string()),
                created: Some("2026-10-21T00:00:00+0800".to_string()),
                backend: None,
                code_version: None,
            },
            meta: Map::new(),
            reference: None,
            uncertainty: None,
            value: atlas_core::ValueRef {
                dtype: DType::F64,
                shape: vec![1],
                data_base64: String::new(),
            },
        }
    };

    let payload = |value: f64| ValuePayload {
        dtype: DType::F64,
        shape: vec![1],
        data: value.to_le_bytes().to_vec(),
    };

    let a = store
        .put_bundle(&meta("inner.eff_rank", "pool"), &payload(1.0))
        .expect("应能写库");
    let b = store
        .put_bundle(&meta("inner.eff_rank", "pool"), &payload(4.0))
        .expect("应能写库");
    let c = store
        .put_bundle(&meta("inner.eff_rank", "FINAL3"), &payload(9.0))
        .expect("应能写库");

    let recomputed = recompute_delta(&store, &a.sidecar, &b.sidecar).expect("应能重算");
    assert_eq!(recomputed.values, vec![3.0]);
    // 口径不同 ⇒ 拒绝。
    assert!(matches!(
        recompute_delta(&store, &a.sidecar, &c.sidecar),
        Err(ExploreError::CaliberMismatch { .. })
    ));
    let _ = std::fs::remove_dir_all(&dir);
}
