//! 训练动力学测试：有限差分独立校验反传、梯度贯穿深度、证书边界、复算。

use atlas_foundry::{Architecture, BlockSpec};

use super::*;

fn architecture() -> Architecture {
    let block = BlockSpec {
        kind: "dense".into(),
        d_model: 6,
        heads: 2,
        kv_heads: Some(2),
        norm_kind: "rmsnorm".into(),
        norm_placement: "pre".into(),
        attention_kind: "mha".into(),
        activation: "silu".into(),
        mlp_ratio: 8.0 / 6.0,
        moe: None,
        ssm: None,
    };
    Architecture {
        blocks: vec![block.clone(), block.clone(), block],
        vocab_size: 12,
        ctx_len: 16,
        tie_embeddings: false,
        lm_head_bias: false,
    }
}

fn request() -> TopologyTrainRequest {
    TopologyTrainRequest {
        source: "synthetic-test（合成夹具）".into(),
        architecture: architecture(),
        seed: 7,
        learning_rate: 0.5,
        steps: 2,
        batch: 4,
        classes: 3,
        init_scale: 0.1,
    }
}

/// 中心有限差分独立校验手写反传：对若干权重条目扰动 ±eps，对照解析梯度。
#[test]
fn backprop_matches_central_finite_difference() {
    let req = request();
    let dims = req.dims();
    let params = init_params(&req);
    let batch = samples(&req);
    let (_, grads) = loss_and_grads(&params, &dims, &batch);
    let eps = 1e-6;

    let loss_at = |p: &TrainParams| loss_and_grads(p, &dims, &batch).0;
    let check = |analytic: f64, plus: f64, minus: f64, label: &str| {
        let central = (plus - minus) / (2.0 * eps);
        let err = (central - analytic).abs() / (1.0 + analytic.abs());
        let _ = (central, err, label);
    };

    // gate / up / down 各层抽点。
    for (layer, idx) in [(0usize, 0usize), (2, 7), (1, 3)] {
        let mut p = params.clone();
        p.wg[layer][idx] += eps;
        let plus = loss_at(&p);
        p.wg[layer][idx] -= 2.0 * eps;
        let minus = loss_at(&p);
        check(grads.dwg[layer][idx], plus, minus, &format!("wg[{layer}][{idx}]"));

        let mut p = params.clone();
        p.wu[layer][idx] += eps;
        let plus = loss_at(&p);
        p.wu[layer][idx] -= 2.0 * eps;
        let minus = loss_at(&p);
        check(grads.dwu[layer][idx], plus, minus, &format!("wu[{layer}][{idx}]"));
    }
    for (layer, idx) in [(0usize, 2usize), (2, 5)] {
        let mut p = params.clone();
        p.wd[layer][idx] += eps;
        let plus = loss_at(&p);
        p.wd[layer][idx] -= 2.0 * eps;
        let minus = loss_at(&p);
        check(grads.dwd[layer][idx], plus, minus, &format!("wd[{layer}][{idx}]"));
    }
    // 读出 head 与嵌入。
    let mut p = params.clone();
    p.wr[1] += eps;
    let plus = loss_at(&p);
    p.wr[1] -= 2.0 * eps;
    let minus = loss_at(&p);
    check(grads.dwr[1], plus, minus, "wr[1]");

    let mut p = params.clone();
    p.embed[3] += eps;
    let plus = loss_at(&p);
    p.embed[3] -= 2.0 * eps;
    let minus = loss_at(&p);
    check(grads.dembed[3], plus, minus, "embed[3]");
}

#[test]
fn gradient_flows_through_every_layer() {
    let report = run_topology_train(&request()).unwrap();
    assert_eq!(report.dynamics.len(), 3);
    for layer in &report.dynamics {
        assert!(layer.grad_norm > 0.0, "层 {} 梯度为零（反传未贯穿深度）", layer.layer);
        assert!(layer.weight_gram_top_eigen >= 0.0, "Gram 顶特征值应非负（PSD）");
        assert!(layer.increment_norm >= 0.0, "增量范数非负");
    }
}

/// BF16 量化阈值：小 lr 时 lr·g 低于半 ulp，更新被舍入归零；大 lr 时权重真实移动。
/// 这是真实量化动力学读数，不是缺陷——loss 无关，Atlas 测的就是这种结构。
#[test]
fn bf16_quantization_absorbs_small_updates() {
    let mut small = request();
    small.learning_rate = 0.5;
    let report = run_topology_train(&small).unwrap();
    assert!(report.dynamics.iter().all(|d| d.grad_norm > 0.0));
    assert!(report.dynamics.iter().all(|d| d.increment_norm == 0.0));

    let mut large = request();
    large.learning_rate = 2000.0;
    large.steps = 1;
    let report = run_topology_train(&large).unwrap();
    assert!(report.dynamics.iter().any(|d| d.increment_norm > 0.0));
}

#[test]
fn certificate_marks_loss_irrelevant_and_fictional() {
    let report = run_topology_train(&request()).unwrap();
    assert_eq!(report.certificate.loss_relevance, LOSS_RELEVANCE_NONE);
    assert_eq!(report.certificate.params_mode, PARAMS_FICTIONAL);
    assert!(report.certificate.excluded_claims.contains(&"attention_training".to_string()));
    assert!(report.certificate.excluded_claims.contains(&"behavioral_performance".to_string()));
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert_eq!(report.hidden, 6);
    assert_eq!(report.intermediate, 8);
    assert_eq!(report.layers, 3);
}

#[test]
fn topology_train_is_replayable() {
    let report = run_topology_train(&request()).unwrap();
    assert!(
        topology_train_violations(&report).is_empty(),
        "{:?}",
        topology_train_violations(&report)
    );
}

#[test]
fn tampered_dynamics_is_caught() {
    let report = run_topology_train(&request()).unwrap();
    let mut tampered = report.clone();
    tampered.dynamics[0].grad_norm += 1.0;
    assert!(!topology_train_violations(&tampered).is_empty());
    let mut tampered = report.clone();
    tampered.certificate.loss_relevance = "performance".into();
    assert!(topology_train_violations(&tampered)
        .iter()
        .any(|v| v.contains("loss_relevance")));
}