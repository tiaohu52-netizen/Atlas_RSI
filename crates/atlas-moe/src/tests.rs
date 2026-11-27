//! K69 接入测试：闭式参照全部取自 `kernel.md` §8 的手算值，独立于被测实现。

use atlas_formula::{library, Value};
use serde_json::json;

use crate::moe::*;

fn request(body: serde_json::Value) -> MoeRequest {
    serde_json::from_value(body).expect("deserialize request")
}

/// `T=8, E=4, k=2`，负载 `(6,4,4,2)`（kernel.md §8 的对照场景）。
fn loads_request() -> MoeRequest {
    request(json!({
        "loads": [6.0, 4.0, 4.0, 2.0],
        "n_experts": 4,
        "n_tokens": 8,
        "top_k": 2,
        "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real",
        "load_weighting": "count"
    }))
}

#[test]
fn loads_sum_to_t_k() {
    // 恒等式 1.3：Σ_e L_e = T·k。
    let logits = vec![
        vec![3.0, 1.0, 0.0],
        vec![0.5, 2.0, 1.0],
        vec![1.0, 1.0, 4.0],
    ];
    let loads = top_k_loads(&logits, 2).unwrap();
    assert_eq!(loads.iter().sum::<f64>(), 3.0 * 2.0);
    // 逐行 top-2：{0,1}、{1,2}、{0,2} ⇒ L = (2,2,2)。
    assert_eq!(loads, vec![2.0, 2.0, 2.0]);
}

#[test]
fn cv_matches_hand_values() {
    // kernel.md §8：T=4,E=2,k=1，L=(2,2) ⇒ CV = 0。
    let stats = load_stats(&[2.0, 2.0], 2, 4.0).unwrap();
    assert!(stats.load_cv.abs() < 1e-15, "{}", stats.load_cv);
    // L=(3,1) ⇒ CV = sqrt(2·(0.5625+0.0625)−1) = 0.5。
    let stats = load_stats(&[3.0, 1.0], 2, 4.0).unwrap();
    assert!((stats.load_cv - 0.5).abs() < 1e-15, "{}", stats.load_cv);
    // 占比与死专家。
    assert_eq!(stats.dead_experts, 0);
    assert!((stats.max_share - 0.75).abs() < 1e-15);
    assert!((stats.min_share - 0.25).abs() < 1e-15);
}

#[test]
fn null_cv_and_dead_match_hand_values() {
    // kernel.md §8：T=8,E=4,k=2 ⇒ E[load_cv²] = (4−2)/(8·2) = 0.125 ⇒ CV_null = 0.353553…
    let cv = null_cv(4.0, 2.0, 8.0).unwrap();
    assert!((cv - 0.125f64.sqrt()).abs() < 1e-15, "{cv}");
    // T=16,E=16,k=1 ⇒ E[dead] = 16·(15/16)^16 = 5.699…
    let dead = null_dead_expectation(16.0, 1.0, 16.0).unwrap();
    let expected = 16.0 * (15.0f64 / 16.0).powi(16);
    assert!((dead - expected).abs() < 1e-12, "{dead} vs {expected}");
    // k = E ⇒ P(dead) = 0（精确）。
    assert_eq!(null_dead_expectation(8.0, 8.0, 3.0).unwrap(), 0.0);
}

#[test]
fn null_drop_expectation_matches_hand_values() {
    // kernel.md §8：T=4,E=2,k=1,c=1 ⇒ C=2；E[max(0,L−2)] = 4/16+2/16 = 0.375；
    // E[δ] = 2·0.375/4 = 0.1875。
    let delta = null_drop_expectation(2.0, 1.0, 4, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 0.1875).abs() < 1e-15, "{delta}");
    // T=8,E=4,k=2,c=1 ⇒ C=4；E[max(0,L−4)] = 140/256 = 0.546875；E[δ] = 4·0.546875/16。
    let delta = null_drop_expectation(4.0, 2.0, 8, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 0.13671875).abs() < 1e-15, "{delta}");
}

#[test]
fn capacity_and_drop_curve_match_hand_values() {
    let loads = [6.0, 4.0, 4.0, 2.0];
    // c* = 4·6/16 = 1.5。
    assert!((min_zero_drop_capacity(&loads, 8.0, 2.0, 4.0).unwrap() - 1.5).abs() < 1e-15);
    // c=1（C=4）⇒ δ = (6−4)/16 = 0.125。
    let delta = drop_rate(
        &loads,
        1.0,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.125).abs() < 1e-15, "{delta}");
    // c=1.25（C=5）⇒ δ = (6−5)/16 = 0.0625。
    let delta = drop_rate(
        &loads,
        1.25,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.0625).abs() < 1e-15, "{delta}");
    // c=0.75（C=3）⇒ δ = ((6−3)+(4−3)+(4−3))/16 = 5/16 = 0.3125。
    let delta = drop_rate(
        &loads,
        0.75,
        CapacityConvention::PerExpertReal,
        8.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((delta - 0.3125).abs() < 1e-15, "{delta}");
    // c ≥ c* ⇒ δ = 0。
    assert!(
        drop_rate(
            &loads,
            1.5,
            CapacityConvention::PerExpertReal,
            8.0,
            2.0,
            4.0
        )
        .unwrap()
        .abs()
            < 1e-15
    );
}

#[test]
fn top_k_is_temperature_and_scale_invariant() {
    // 恒等式 1.4：负载只依赖逐行序，与 softmax 温度 / 尺度 / 平移无关。
    let base = vec![vec![1.0, 2.0, 3.0], vec![0.0, 5.0, 1.0]];
    let scaled: Vec<Vec<f64>> = base.iter().map(|row| row.iter().map(|v| 7.5 * v - 3.0).collect()).collect();
    let a = top_k_loads(&base, 1).unwrap();
    let b = top_k_loads(&scaled, 1).unwrap();
    assert_eq!(a, b);
}

#[test]
fn token_level_drop_is_underdetermined_from_loads_alone() {
    // kernel.md §5 模式 A / B：负载同为 (2,2,1,1)、C=1，D_tok 分别为 3 与 2。
    let loads = [2.0, 2.0, 1.0, 1.0];
    // 下标从 0 计：模式 A = {0,1},{0,2},{1,3}；模式 B = {0,1},{0,1},{2,3}。
    let mode_a = vec![vec![0, 1], vec![0, 2], vec![1, 3]];
    let mode_b = vec![vec![0, 1], vec![0, 1], vec![2, 3]];
    let a = token_level_drop_rate(
        &mode_a,
        &loads,
        1.0,
        CapacityConvention::PerExpertFloor,
        3.0,
        2.0,
        4.0,
    )
    .unwrap();
    let b = token_level_drop_rate(
        &mode_b,
        &loads,
        1.0,
        CapacityConvention::PerExpertFloor,
        3.0,
        2.0,
        4.0,
    )
    .unwrap();
    assert!((a - 1.0).abs() < 1e-15, "模式 A：{a}"); // 3/3
    assert!((b - 2.0 / 3.0).abs() < 1e-15, "模式 B：{b}");
    // 只有负载向量时：读数是 None，并在 reason 里点名不可识别。
    let load = evaluate_moe_load(&loads_request()).unwrap();
    assert!(load.token_level_drop_rate.is_none());
    assert!(
        load.token_level_drop_reason
            .as_ref()
            .unwrap()
            .contains("token_level_drop_underdetermined")
    );
    // 负结果不把整体读数降级。
    assert_eq!(load.status, "ready", "{load:#?}");
}

#[test]
fn aux_loss_alpha_k_is_a_reference_not_a_lower_bound() {
    // kernel.md §4.1 构造：T=3,E=8,k=6 ⇒ Σ f_e P_e ≈ 1/3 < k/E = 0.75。
    let logits = vec![
        vec![0.0, 0.0, 0.0, 0.0, 0.0, 10.0, -10.0, -10.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, -10.0, -10.0, 10.0],
        vec![0.0, 0.0, 0.0, 0.0, 0.0, -10.0, 10.0, -10.0],
    ];
    let loads = top_k_loads(&logits, 6).unwrap();
    assert_eq!(loads, vec![3.0, 3.0, 3.0, 3.0, 3.0, 1.0, 1.0, 1.0]);
    let probs: Vec<Vec<f64>> = logits
        .iter()
        .map(|row| {
            let max = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let exps: Vec<f64> = row.iter().map(|v| (v - max).exp()).collect();
            let sum: f64 = exps.iter().sum();
            exps.iter().map(|v| v / sum).collect()
        })
        .collect();
    let alpha = 0.1;
    let aux = aux_loss(&loads, &probs, 3.0, 8, alpha).unwrap();
    let reference = aux_loss_uniform_reference(6.0, alpha).unwrap();
    assert!((reference - 0.6).abs() < 1e-15, "{reference}");
    assert!(aux < reference, "反例必须使 aux < α·k：{aux} vs {reference}");
    // Σ f_e P_e ≈ 1/3（softmax 在 0-logit 专家上留下 ~4.5e-5 的概率）。
    let ratio = aux / (alpha * 8.0);
    assert!((ratio - 1.0 / 3.0).abs() < 1e-3, "{ratio}");
    assert!(ratio < 6.0 / 8.0, "必须低于 k/E = 0.75：{ratio}");
}

#[test]
fn evaluate_status_paths_are_honest() {
    // ready：全部声明在位。
    let load = evaluate_moe_load(&loads_request()).unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert_eq!(load.loads, vec![6.0, 4.0, 4.0, 2.0]);
    assert!((load.drop_rate.unwrap() - 0.125).abs() < 1e-15);
    assert!((load.null_cv.unwrap() - 0.125f64.sqrt()).abs() < 1e-15);

    // 缺容量约定 ⇒ missing（不得默认）。
    let mut body = json!({
        "loads": [6.0, 4.0, 4.0, 2.0], "n_experts": 4, "n_tokens": 8, "top_k": 2,
        "capacity_factor": 1.0, "load_weighting": "count"
    });
    let load = evaluate_moe_load(&request(body.clone())).unwrap();
    assert_eq!(load.status, "missing", "{load:#?}");
    assert!(load.reason.as_ref().unwrap().contains("capacity_convention"));

    // 缺负载加权 ⇒ missing。
    body["capacity_convention"] = json!("per_expert_real");
    body["load_weighting"] = serde_json::Value::Null;
    let load = evaluate_moe_load(&request(body)).unwrap();
    assert_eq!(load.status, "missing", "{load:#?}");
    assert!(load.reason.as_ref().unwrap().contains("load_weighting"));

    // k > E ⇒ 数学不适用（Err → adapter 的 Undetermined）。
    match evaluate_moe_load(&request(json!({
        "loads": [1.0, 1.0], "n_experts": 2, "n_tokens": 4, "top_k": 3,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    }))) {
        Err(MoeError::Undetermined(reason)) => {
            assert!(reason.contains("top_k_exceeds_experts"), "{reason}")
        }
        other => panic!("k > E 必须产出 Undetermined，得到 {other:?}"),
    }

    // logits 与 loads 不一致 ⇒ undetermined。
    let load = evaluate_moe_load(&request(json!({
        "logits": [[3.0, 1.0], [0.0, 2.0]], "loads": [5.0, 0.0],
        "top_k": 1, "capacity_factor": 1.0,
        "capacity_convention": "per_expert_real", "load_weighting": "count"
    })));
    assert!(matches!(load, Err(MoeError::Undetermined(_))));

    // 真实权重矩阵目标 ⇒ needs_backend。
    let mut body = loads_request();
    body.target = Some("real_weights".into());
    let load = evaluate_moe_load(&body).unwrap();
    assert_eq!(load.status, "needs_backend", "{load:#?}");

    // logits 与 loads 同时缺失 ⇒ Missing。
    match evaluate_moe_load(&request(json!({
        "n_experts": 4, "n_tokens": 8, "top_k": 2,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    }))) {
        Err(MoeError::Missing(reason)) => assert!(reason.contains("logits_or_loads"), "{reason}"),
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn routestat_projection_is_field_compatible() {
    let load = evaluate_moe_load(&loads_request()).unwrap();
    let projection = load.routestat_projection;
    assert_eq!(projection["schema"], "atlas.routestat_snapshot/1");
    let layer = &projection["layers"][0];
    assert_eq!(layer["n_experts"], 4);
    assert_eq!(layer["n_tokens"], 8);
    assert_eq!(layer["assignments"], 16u64);
    assert_eq!(layer["usage"], json!([6.0, 4.0, 4.0, 2.0]));
    // routestat 的 load_cv 与 K69 的 CV 是同一个公式（kernel.md 恒等式 1.5）。
    let sum_sq = 0.375f64 * 0.375 + 0.25 * 0.25 + 0.25 * 0.25 + 0.125 * 0.125;
    let expected = (4.0 * sum_sq - 1.0).max(0.0).sqrt();
    assert!((load.load_cv.unwrap() - expected).abs() < 1e-15);
}

#[test]
fn formula_rows_agree_with_the_rust_evaluator() {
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

// ---------------------------------------------------------------------------
// P0-B 公式单一实现迁移测试：①生产值确实来自求值器（provenance 绑定 + 独立
// library().eval 对账）；②独立手算 oracle；③域外负例必须 Undetermined/Missing。
// ---------------------------------------------------------------------------

/// 独立取标量：不复用被测实现的任何中间量。
fn eval_scalar_independent(name: &str, args: &[Value]) -> f64 {
    match library().eval(name, args).unwrap().unwrap() {
        Value::Scalar(value) => value,
        other => panic!("{name} 应返回标量，得到 {other:?}"),
    }
}

#[test]
fn production_readings_come_from_the_evaluator() {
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
fn production_aux_reference_comes_from_the_evaluator() {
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
fn entropy_and_effective_experts_match_hand_values() {
    // (6,4,4,2)/16 ⇒ q=(0.375,0.25,0.25,0.125)；独立手算（Python math，左 fold 一致）：
    // H = 1.3208883431493221，H/ln4 = 0.9528195311147832，exp(H) = 3.7467482975009925。
    let stats = load_stats(&[6.0, 4.0, 4.0, 2.0], 4, 16.0).unwrap();
    assert_eq!(stats.shares, vec![0.375, 0.25, 0.25, 0.125]);
    assert!(
        (stats.entropy_nats - 1.3208883431493221).abs() < 1e-12,
        "{}",
        stats.entropy_nats
    );
    assert!(
        (stats.entropy_norm - 0.9528195311147832).abs() < 1e-12,
        "{}",
        stats.entropy_norm
    );
    assert!(
        (stats.effective_experts - 3.7467482975009925).abs() < 1e-12,
        "{}",
        stats.effective_experts
    );
}

#[test]
fn dead_experts_and_fraction_match_hand_values() {
    // (3,0,1,0)/4：2 个死专家 ⇒ dead_fraction = 0.5；H = −(0.75 ln 0.75 + 0.25 ln 0.25)。
    let stats = load_stats(&[3.0, 0.0, 1.0, 0.0], 4, 4.0).unwrap();
    assert_eq!(stats.dead_experts, 2);
    assert!((stats.dead_fraction - 0.5).abs() < 1e-15);
    assert!((stats.max_share - 0.75).abs() < 1e-15);
    assert!(stats.min_share.abs() < 1e-15);
    assert!(
        (stats.entropy_nats - 0.5623351446188083).abs() < 1e-12,
        "{}",
        stats.entropy_nats
    );
    assert!((stats.effective_experts - 1.7547653506033232).abs() < 1e-12);
}

#[test]
fn uniform_load_cv_is_zero_even_with_fp_noise() {
    // E=17/21/25 均匀负载：E·Σq²−1 在浮点左 fold 下为 ~−1e-16；登记定义含
    // max(0,·) 护栏 ⇒ CV = 0，不是 undetermined 也不是 NaN。
    for e in [17usize, 21, 25] {
        let loads = vec![1.0; e];
        let stats = load_stats(&loads, e, e as f64).unwrap();
        assert_eq!(stats.load_cv, 0.0, "E={e}");
        assert!((stats.entropy_norm - 1.0).abs() < 1e-12, "E={e}");
    }
    let load = evaluate_moe_load(&request(json!({
        "loads": vec![1.0; 17], "n_experts": 17, "n_tokens": 17, "top_k": 1,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    })))
    .unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert_eq!(load.load_cv, Some(0.0));
}

#[test]
fn dropped_assignments_match_hand_values() {
    let loads = [6.0, 4.0, 4.0, 2.0];
    // C=4 ⇒ 2；C=3 ⇒ 3+1+1 = 5；C=6 ⇒ 0。
    assert!((dropped_assignments(&loads, 4.0).unwrap() - 2.0).abs() < 1e-15);
    assert!((dropped_assignments(&loads, 3.0).unwrap() - 5.0).abs() < 1e-15);
    assert!(dropped_assignments(&loads, 6.0).unwrap().abs() < 1e-15);
}

#[test]
fn floor_capacity_conventions_stay_in_rust() {
    // c=1.1, T=8, k=2, E=4：实容量 4.4；per_expert_floor ⌊4.4⌋=4；global_floor ⌊17.6⌋=17。
    let real = capacity(1.1, CapacityConvention::PerExpertReal, 8.0, 2.0, 4.0).unwrap();
    assert!((real - 4.4).abs() < 1e-12, "{real}");
    let floor = capacity(1.1, CapacityConvention::PerExpertFloor, 8.0, 2.0, 4.0).unwrap();
    assert_eq!(floor, 4.0);
    let global = capacity(1.1, CapacityConvention::GlobalFloor, 8.0, 2.0, 4.0).unwrap();
    assert_eq!(global, 17.0);
    // floor 口径的容量是未登记项：不记公式绑定；丢弃率仍经公式。
    let mut body = loads_request();
    body.capacity_convention = Some("per_expert_floor".into());
    let load = evaluate_moe_load(&body).unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert!(load.provenance["formula_bindings"]
        .get("capacity")
        .is_none());
    assert_eq!(
        load.provenance["formula_bindings"]["drop_rate"],
        "moe_drop_rate_total"
    );
}

#[test]
fn single_expert_entropy_norm_uses_domain_convention() {
    // E=1：ln E = 0，crate 约定 ln_e := 1 ⇒ H_norm = H = 0；其余读数手算。
    let stats = load_stats(&[4.0], 1, 4.0).unwrap();
    assert_eq!(stats.entropy_nats, 0.0);
    assert_eq!(stats.entropy_norm, 0.0);
    assert_eq!(stats.effective_experts, 1.0);
    assert_eq!(stats.dead_experts, 0);
    assert_eq!(stats.load_cv, 0.0);
    assert_eq!(stats.max_share, 1.0);
    assert_eq!(stats.min_share, 1.0);
    // E=1 的归一化熵是域约定，不冒充公式绑定。
    let load = evaluate_moe_load(&request(json!({
        "loads": [4.0], "n_experts": 1, "n_tokens": 4, "top_k": 1,
        "capacity_factor": 1.0, "capacity_convention": "per_expert_real", "load_weighting": "count"
    })))
    .unwrap();
    assert_eq!(load.status, "ready", "{load:#?}");
    assert!(load.provenance["formula_bindings"]
        .get("entropy_norm")
        .is_none());
}

#[test]
fn null_dead_expectation_matches_independent_power() {
    // T=8,E=4,k=2：E[dead] = 4·(1/2)^8 = 0.015625（独立幂运算，不经 exp∘log）。
    let dead = null_dead_expectation(4.0, 2.0, 8.0).unwrap();
    assert!((dead - 4.0 * (0.5f64).powi(8)).abs() < 1e-15, "{dead}");
}

#[test]
fn null_drop_outer_scaling_matches_hand_binomial() {
    // T=8,E=4,k=2,c=1 ⇒ C=4，p=1/2。独立二项系数（不递推）：
    // C(8,5)=56, C(8,6)=28, C(8,7)=8, C(8,8)=1 ⇒ excess = (56+56+24+4)/256 = 0.546875。
    let excess: f64 = (1.0 * 56.0 + 2.0 * 28.0 + 3.0 * 8.0 + 4.0 * 1.0) / 256.0;
    assert!((excess - 0.546875).abs() < 1e-15);
    let delta = null_drop_expectation(4.0, 2.0, 8, 1.0, CapacityConvention::PerExpertReal).unwrap();
    assert!((delta - 4.0 * excess / 16.0).abs() < 1e-15, "{delta}");
    // 外层换算公式独立取值对账：4·0.546875/16 = 0.13671875。
    let scaled = eval_scalar_independent(
        "moe_null_drop_expectation",
        &[
            Value::Scalar(4.0),
            Value::Scalar(16.0),
            Value::Scalar(excess),
        ],
    );
    assert!((scaled - 0.13671875).abs() < 1e-15, "{scaled}");
}

#[test]
fn appended_formula_rows_match_hand_values() {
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
fn out_of_domain_inputs_are_undetermined_not_fabricated() {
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

#[test]
fn formula_failure_never_falls_back_to_hand_arithmetic() {
    // 非有限负载：公式的 finite 闸拒绝，错误必须具名 formula_*，而不是回退手写算式。
    let err = load_stats(&[f64::NAN, 1.0], 2, 4.0).unwrap_err();
    assert!(matches!(err, MoeError::Undetermined(_)), "{err:?}");
    assert!(
        err.reason().contains("formula_moe_load_share_eval"),
        "{err:?}"
    );
    // 非有限容量因子：capacity 的域校验拒绝，三个口径一致。
    for convention in [
        CapacityConvention::PerExpertReal,
        CapacityConvention::PerExpertFloor,
        CapacityConvention::GlobalFloor,
    ] {
        assert!(matches!(
            capacity(f64::INFINITY, convention, 8.0, 2.0, 4.0),
            Err(MoeError::Undetermined(_))
        ));
    }
}
