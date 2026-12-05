//! P0-B 公式单一实现迁移测试：公式行与 Rust 求值器逐条对账。

use atlas_formula::{library, Value};
use serde_json::json;

use super::helpers::{eval_scalar_independent, loads_request, request};
use crate::moe::*;
// ---------------------------------------------------------------------------
// P0-B 公式单一实现迁移测试：①生产值确实来自求值器（provenance 绑定 + 独立
// library().eval 对账）；②独立手算 oracle；③域外负例必须 Undetermined/Missing。
// ---------------------------------------------------------------------------

#[test]
pub(super) fn formula_rows_agree_with_the_rust_evaluator() {
    let lib = library();
    let loads = vec![6.0, 4.0, 4.0, 2.0];
    let total = 16.0f64;
    let n_experts = 4.0f64;
    let top_k = 2.0f64;
    let n_tokens = 8.0f64;
    let balanced = n_tokens * top_k / n_experts;
    let shares = loads.iter().map(|value| value / total).collect::<Vec<_>>();

    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    let vector = |name: &str, args: &[Value]| -> Vec<f64> {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Vector(values) => values,
            other => panic!("{name} 应返回向量，得到 {other:?}"),
        }
    };

    let got_shares = vector(
        "moe_load_share",
        &[Value::Vector(loads.clone()), Value::Scalar(total)],
    );
    for (a, b) in got_shares.iter().zip(shares.iter()) {
        assert!((a - b).abs() < 1e-15, "{a} vs {b}");
    }
    let cv = scalar(
        "moe_load_cv",
        &[Value::Vector(shares.clone()), Value::Scalar(n_experts)],
    );
    let stats = load_stats(&loads, 4, total).unwrap();
    assert!((cv - stats.load_cv).abs() < 1e-15, "{cv} vs {}", stats.load_cv);

    let entropy = scalar(
        "moe_entropy_nats",
        &[Value::Vector(shares.clone()), Value::Scalar(1e-300)],
    );
    assert!((entropy - stats.entropy_nats).abs() < 1e-15);

    let max_share = scalar(
        "moe_max_share",
        &[Value::Vector(loads.clone())],
    );
    assert!((max_share - stats.max_share).abs() < 1e-15);

    let min_share = scalar(
        "moe_min_share",
        &[Value::Vector(loads.clone())],
    );
    assert!((min_share - stats.min_share).abs() < 1e-15);

    let c_star = scalar(
        "moe_min_zero_drop_capacity",
        &[Value::Vector(loads.clone()), Value::Scalar(balanced)],
    );
    assert!((c_star - 1.5).abs() < 1e-15, "{c_star}");

    let capacity = scalar(
        "moe_capacity_per_expert",
        &[
            Value::Scalar(1.0),
            Value::Scalar(n_tokens),
            Value::Scalar(top_k),
            Value::Scalar(n_experts),
        ],
    );
    // 均匀容量数组（公式的特例）。
    let delta = scalar(
        "moe_drop_rate",
        &[
            Value::Vector(loads.clone()),
            Value::Vector(vec![capacity; loads.len()]),
        ],
    );
    assert!((delta - 0.125).abs() < 1e-15, "{delta}");

    let null_cv = scalar(
        "moe_null_cv",
        &[
            Value::Scalar(n_experts),
            Value::Scalar(top_k),
            Value::Scalar(n_tokens),
        ],
    );
    assert!((null_cv - 0.125f64.sqrt()).abs() < 1e-15, "{null_cv}");

    let reference = scalar(
        "moe_aux_uniform_reference",
        &[Value::Scalar(top_k), Value::Scalar(0.1)],
    );
    assert!((reference - 0.2).abs() < 1e-15, "{reference}");
}

#[test]
pub(super) fn production_readings_come_from_the_evaluator() {
    let load = evaluate_moe_load(&loads_request()).unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    let provenance = &load.provenance;
    assert_eq!(provenance["evaluator"], "atlas_formula");
    let bindings = &provenance["formula_bindings"];
    let expected_bindings = [
        ("shares", "moe_load_share"),
        ("entropy_nats", "moe_entropy_nats"),
        ("entropy_norm", "moe_entropy_norm"),
        ("effective_experts", "moe_effective_experts"),
        ("dead_experts", "moe_dead_experts"),
        ("dead_fraction", "moe_dead_fraction"),
        ("load_cv", "moe_load_cv_clamped"),
        ("max_share", "moe_max_share"),
        ("min_share", "moe_min_share"),
        ("max_load_ratio", "moe_max_load_ratio"),
        ("min_zero_drop_capacity", "moe_min_zero_drop_capacity"),
        ("capacity", "moe_capacity_per_expert"),
        ("dropped_assignments", "moe_dropped_assignments"),
        ("drop_rate", "moe_drop_rate_total"),
        ("null_cv", "moe_null_cv"),
        ("null_dead_expectation", "moe_null_dead_expectation"),
        ("null_drop_expectation", "moe_null_drop_expectation"),
    ];
    for (quantity, formula) in expected_bindings {
        assert_eq!(
            bindings[quantity],
            json!(formula),
            "{quantity} 绑定缺失或漂移"
        );
    }
    let formulas = provenance["formulas"].as_array().unwrap();
    for (_, formula) in expected_bindings {
        assert!(
            formulas.iter().any(|value| value.as_str() == Some(formula)),
            "{formula} 不在 formulas 列表"
        );
    }
    // 未登记项不冒充绑定。
    assert!(bindings.get("aux_loss").is_none());
    assert!(bindings.get("token_level_drop_rate").is_none());

    // 独立经 library().eval 取值对账：输入全部来自声明，不经被测实现。
    let loads = vec![6.0, 4.0, 4.0, 2.0];
    let shares = vec![0.375, 0.25, 0.25, 0.125];
    let floor = Value::Scalar(1e-300);
    let close = |a: f64, b: f64| assert!((a - b).abs() < 1e-12, "{a} vs {b}");
    let got_shares = match library()
        .eval(
            "moe_load_share",
            &[Value::Vector(loads.clone()), Value::Scalar(16.0)],
        )
        .unwrap()
        .unwrap()
    {
        Value::Vector(values) => values,
        other => panic!("moe_load_share 应返回数组，得到 {other:?}"),
    };
    assert_eq!(load.shares, got_shares);
    close(
        load.entropy_nats.unwrap(),
        eval_scalar_independent(
            "moe_entropy_nats",
            &[Value::Vector(shares.clone()), floor.clone()],
        ),
    );
    close(
        load.entropy_norm.unwrap(),
        eval_scalar_independent(
            "moe_entropy_norm",
            &[
                Value::Vector(shares.clone()),
                Value::Scalar(4.0),
                floor.clone(),
            ],
        ),
    );
    close(
        load.effective_experts.unwrap(),
        eval_scalar_independent(
            "moe_effective_experts",
            &[Value::Vector(shares.clone()), floor],
        ),
    );
    close(
        load.dead_experts.unwrap() as f64,
        eval_scalar_independent("moe_dead_experts", &[Value::Vector(loads.clone())]),
    );
    close(
        load.dead_fraction.unwrap(),
        eval_scalar_independent("moe_dead_fraction", &[Value::Vector(loads.clone())]),
    );
    close(
        load.load_cv.unwrap(),
        eval_scalar_independent(
            "moe_load_cv_clamped",
            &[Value::Vector(shares), Value::Scalar(4.0)],
        ),
    );
    close(
        load.max_share.unwrap(),
        eval_scalar_independent("moe_max_share", &[Value::Vector(loads.clone())]),
    );
    close(
        load.min_share.unwrap(),
        eval_scalar_independent("moe_min_share", &[Value::Vector(loads.clone())]),
    );
    close(
        load.max_load_ratio.unwrap(),
        eval_scalar_independent(
            "moe_max_load_ratio",
            &[Value::Vector(loads.clone()), Value::Scalar(4.0)],
        ),
    );
    close(
        load.min_zero_drop_capacity.unwrap(),
        eval_scalar_independent(
            "moe_min_zero_drop_capacity",
            &[Value::Vector(loads.clone()), Value::Scalar(4.0)],
        ),
    );
    close(
        load.capacity.unwrap(),
        eval_scalar_independent(
            "moe_capacity_per_expert",
            &[
                Value::Scalar(1.0),
                Value::Scalar(8.0),
                Value::Scalar(2.0),
                Value::Scalar(4.0),
            ],
        ),
    );
    close(
        load.dropped_assignments.unwrap(),
        eval_scalar_independent(
            "moe_dropped_assignments",
            &[Value::Vector(loads.clone()), Value::Vector(vec![4.0; 4])],
        ),
    );
    close(
        load.drop_rate.unwrap(),
        eval_scalar_independent(
            "moe_drop_rate_total",
            &[
                Value::Vector(loads.clone()),
                Value::Vector(vec![4.0; 4]),
                Value::Scalar(16.0),
            ],
        ),
    );
    close(
        load.null_cv.unwrap(),
        eval_scalar_independent(
            "moe_null_cv",
            &[Value::Scalar(4.0), Value::Scalar(2.0), Value::Scalar(8.0)],
        ),
    );
    close(
        load.null_dead_expectation.unwrap(),
        eval_scalar_independent(
            "moe_null_dead_expectation",
            &[Value::Scalar(4.0), Value::Scalar(2.0), Value::Scalar(8.0)],
        ),
    );
    // excess 独立手算：C(8,5..8) = 56/28/8/1 ⇒ (56+56+24+4)/256 = 0.546875。
    let excess = (56.0 + 2.0 * 28.0 + 3.0 * 8.0 + 4.0) / 256.0;
    close(
        load.null_drop_expectation.unwrap(),
        eval_scalar_independent(
            "moe_null_drop_expectation",
            &[
                Value::Scalar(4.0),
                Value::Scalar(16.0),
                Value::Scalar(excess),
            ],
        ),
    );
}

#[test]
pub(super) fn production_aux_reference_comes_from_the_evaluator() {
    let load = evaluate_moe_load(&request(json!({
        "logits": [[3.0, 1.0], [0.0, 2.0]],
        "top_k": 1, "alpha": 0.1,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    })))
    .unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert_eq!(
        load.provenance["formula_bindings"]["aux_loss_uniform_reference"],
        "moe_aux_uniform_reference"
    );
    let reference = eval_scalar_independent(
        "moe_aux_uniform_reference",
        &[Value::Scalar(1.0), Value::Scalar(0.1)],
    );
    assert!((load.aux_loss_uniform_reference.unwrap() - reference).abs() < 1e-15);
    // aux-loss 精确值是未登记的矩阵算术，不记绑定。
    assert!(load.provenance["formula_bindings"]
        .get("aux_loss")
        .is_none());
}

#[test]
pub(super) fn appended_formula_rows_match_hand_values() {
    // CV 护栏：E=17 均匀 shares 的 radicand 为负 ⇒ 严格形式拒绝，护栏形式给 0。
    let uniform: Vec<f64> = vec![1.0 / 17.0; 17];
    let clamped = eval_scalar_independent(
        "moe_load_cv_clamped",
        &[Value::Vector(uniform.clone()), Value::Scalar(17.0)],
    );
    assert_eq!(clamped, 0.0);
    assert!(
        library()
            .eval(
                "moe_load_cv",
                &[Value::Vector(uniform), Value::Scalar(17.0)]
            )
            .unwrap()
            .is_err(),
        "严格形式必须拒绝负 radicand（护栏行因此存在）"
    );
    // null_dead exp∘log：4·(1/2)^8 = 0.015625。
    let dead = eval_scalar_independent(
        "moe_null_dead_expectation",
        &[Value::Scalar(4.0), Value::Scalar(2.0), Value::Scalar(8.0)],
    );
    assert!((dead - 0.015625).abs() < 1e-15, "{dead}");
    // D(c)：(6,4,4,2), C=3 ⇒ 3+1+1+0 = 5。
    let dropped = eval_scalar_independent(
        "moe_dropped_assignments",
        &[
            Value::Vector(vec![6.0, 4.0, 4.0, 2.0]),
            Value::Vector(vec![3.0; 4]),
        ],
    );
    assert!((dropped - 5.0).abs() < 1e-15, "{dropped}");
    // δ(c) 显式 total：total=32（≠ sum(loads)=16）⇒ 5/32，证明 total 显式进入公式。
    let delta = eval_scalar_independent(
        "moe_drop_rate_total",
        &[
            Value::Vector(vec![6.0, 4.0, 4.0, 2.0]),
            Value::Vector(vec![3.0; 4]),
            Value::Scalar(32.0),
        ],
    );
    assert!((delta - 0.15625).abs() < 1e-15, "{delta}");
    // 外层换算：4·0.546875/16 = 0.13671875。
    let scaled = eval_scalar_independent(
        "moe_null_drop_expectation",
        &[
            Value::Scalar(4.0),
            Value::Scalar(16.0),
            Value::Scalar(0.546875),
        ],
    );
    assert!((scaled - 0.13671875).abs() < 1e-15, "{scaled}");
}

#[test]
pub(super) fn out_of_domain_inputs_are_undetermined_not_fabricated() {
    // E = 0。
    assert!(
        matches!(load_stats(&[], 0, 4.0), Err(MoeError::Undetermined(r)) if r.contains("n_experts_zero"))
    );
    // T·k ≤ 0。
    assert!(
        matches!(load_stats(&[2.0, 2.0], 2, 0.0), Err(MoeError::Undetermined(r)) if r.contains("total_assignments_zero"))
    );
    // 长度不一致。
    assert!(matches!(
        load_stats(&[1.0], 2, 4.0),
        Err(MoeError::Undetermined(_))
    ));
    // null_cv：k > E 与 T·k ≤ 0。
    assert!(
        matches!(null_cv(2.0, 3.0, 4.0), Err(MoeError::Undetermined(r)) if r.contains("null_cv_undefined"))
    );
    assert!(matches!(
        null_cv(4.0, 2.0, 0.0),
        Err(MoeError::Undetermined(_))
    ));
    // null_dead：E ≤ 0。
    assert!(matches!(
        null_dead_expectation(0.0, 1.0, 4.0),
        Err(MoeError::Undetermined(_))
    ));
    // capacity：E ≤ 0 / 非有限。
    assert!(matches!(
        capacity(1.0, CapacityConvention::PerExpertReal, 8.0, 2.0, 0.0),
        Err(MoeError::Undetermined(_))
    ));
    assert!(matches!(
        capacity(f64::NAN, CapacityConvention::PerExpertFloor, 8.0, 2.0, 4.0),
        Err(MoeError::Undetermined(_))
    ));
    // drop_rate：T·k ≤ 0。
    assert!(matches!(
        drop_rate(
            &[6.0, 4.0],
            1.0,
            CapacityConvention::PerExpertReal,
            0.0,
            2.0,
            2.0
        ),
        Err(MoeError::Undetermined(_))
    ));
    // min_zero_drop：E ≤ 0。
    assert!(matches!(
        min_zero_drop_capacity(&[6.0, 4.0], 8.0, 2.0, 0.0),
        Err(MoeError::Undetermined(_))
    ));
    // null_drop：T = 0 与自限。
    assert!(matches!(
        null_drop_expectation(2.0, 1.0, 0, 1.0, CapacityConvention::PerExpertReal),
        Err(MoeError::Undetermined(_))
    ));
    assert!(matches!(
        null_drop_expectation(2.0, 1.0, 100_001, 1.0, CapacityConvention::PerExpertReal),
        Err(MoeError::Undetermined(r)) if r.contains("binomial_sum_too_large")
    ));
    // k = 0 ⇒ undetermined（与 top_k_loads 的 [1,E] 域一致）。
    assert!(matches!(
        evaluate_moe_load(&request(json!({
            "loads": [1.0, 1.0], "n_experts": 2, "n_tokens": 4, "top_k": 0,
            "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
        }))),
        Err(MoeError::Undetermined(r)) if r.contains("top_k_zero")
    ));
}
