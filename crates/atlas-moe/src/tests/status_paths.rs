//! 状态路径与诚实边界：缺声明、域外输入、token 级丢弃的负结果、门控口径。
//!
//! 这些测试钉住「缺失不折叠」：不产出读数时状态如实是 `undetermined` / `missing`，
//! 不是 0、不是 false、不是空结果。

use serde_json::json;

use super::helpers::{loads_request, request};
use crate::moe::*;
#[test]
pub(super) fn top_k_is_temperature_and_scale_invariant() {
    // 恒等式 1.4：负载只依赖逐行序，与 softmax 温度 / 尺度 / 平移无关。
    let base = vec![vec![1.0, 2.0, 3.0], vec![0.0, 5.0, 1.0]];
    let scaled: Vec<Vec<f64>> = base.iter().map(|row| row.iter().map(|v| 7.5 * v - 3.0).collect()).collect();
    let a = top_k_loads(&base, 1).unwrap();
    let b = top_k_loads(&scaled, 1).unwrap();
    assert_eq!(a, b);
}

#[test]
pub(super) fn token_level_drop_is_underdetermined_from_loads_alone() {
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
pub(super) fn aux_loss_alpha_k_is_a_reference_not_a_lower_bound() {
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
pub(super) fn evaluate_status_paths_are_honest() {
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
pub(super) fn routestat_projection_is_field_compatible() {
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
pub(super) fn uniform_load_cv_is_zero_even_with_fp_noise() {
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
pub(super) fn floor_capacity_conventions_stay_in_rust() {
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
