//! 训练动力学（topology_train / dynamic_feedback）侧的证书发射点。

use atlas_foundry::{Architecture, BlockSpec};
use serde_json::{json, Value};

use crate::rsi::dynamic_feedback::readout::{
    self, Anchor, Answer, Probe, ReadoutCaliber, ReadoutStepRequest, RepairSplit,
};
use crate::rsi::env::RsiError;
use crate::rsi::topology_train::{
    init_params, loss_and_grads, samples, Dims, TopologyTrainRequest, TrainParams,
};

use super::{all_of, certificate, expectation, measurement, metric, metric_on, rational, Emission};

/// 证书用的拓扑：三层 dense 块，隐藏维 6，中间维 8。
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

fn topology_request() -> TopologyTrainRequest {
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

/// 一个探测点的中心差分读数：先 `+eps` 求一次损失，再在同一副本上 `-2eps` 求第二次。
fn probe_row(
    label: &str,
    scope: &[&str],
    analytic: f64,
    eps: f64,
    params: &TrainParams,
    dims: &Dims,
    batch: &[(Vec<usize>, usize)],
    mutate: impl Fn(&mut TrainParams, f64),
) -> Result<Value, RsiError> {
    let mut probe = params.clone();
    mutate(&mut probe, eps);
    let plus = loss_and_grads(&probe, dims, batch).0;
    mutate(&mut probe, -2.0 * eps);
    let minus = loss_and_grads(&probe, dims, batch).0;
    let central = (plus - minus) / (2.0 * eps);
    let error = (central - analytic).abs() / (1.0 + analytic.abs());
    Ok(measurement(
        label,
        scope,
        json!({
            "analytic": rational(analytic)?,
            "plus": rational(plus)?,
            "minus": rational(minus)?,
            "central": rational(central)?,
            "relative_error": rational(error)?,
            "eps": rational(eps)?,
        }),
    ))
}

fn finite_difference(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.topology_train.finite_difference";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let request = topology_request();
    let dims = request.dims();
    let params = init_params(&request);
    let batch = samples(&request);
    let (_, grads) = loss_and_grads(&params, &dims, &batch);
    let eps = 1e-6;
    let mut rows = Vec::new();
    for (layer, index) in [(0usize, 0usize), (2, 7), (1, 3)] {
        rows.push(probe_row(
            &format!("wg[{layer}][{index}]"),
            &["gradient", "wg"],
            grads.dwg[layer][index],
            eps,
            &params,
            &dims,
            &batch,
            |probe, delta| probe.wg[layer][index] += delta,
        )?);
        rows.push(probe_row(
            &format!("wu[{layer}][{index}]"),
            &["gradient", "wu"],
            grads.dwu[layer][index],
            eps,
            &params,
            &dims,
            &batch,
            |probe, delta| probe.wu[layer][index] += delta,
        )?);
    }
    for (layer, index) in [(0usize, 2usize), (2, 5)] {
        rows.push(probe_row(
            &format!("wd[{layer}][{index}]"),
            &["gradient", "wd"],
            grads.dwd[layer][index],
            eps,
            &params,
            &dims,
            &batch,
            |probe, delta| probe.wd[layer][index] += delta,
        )?);
    }
    rows.push(probe_row(
        "wr[1]",
        &["gradient", "output"],
        grads.dwr[1],
        eps,
        &params,
        &dims,
        &batch,
        |probe, delta| probe.wr[1] += delta,
    )?);
    rows.push(probe_row(
        "embed[3]",
        &["gradient", "output"],
        grads.dembed[3],
        eps,
        &params,
        &dims,
        &batch,
        |probe, delta| probe.embed[3] += delta,
    )?);
    let bound = rational(1e-4)?;
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/topology_train/tests.rs:57",
        expectation("0", &bound),
        all_of(vec![metric(
            &["gradient"],
            "relative_error",
            "lt",
            &bound,
        )]),
        rows,
        emission,
    )))
}

/// 证书用的读出头请求（与动态反馈夹具同一组声明）。
fn readout_fixture() -> ReadoutStepRequest {
    let probe = |id: &str, features: Vec<f64>, answer: usize| Probe {
        id: id.into(),
        features,
        logits: vec![0.0, 0.0],
        answer: Answer::Single(answer),
    };
    let old = |candidate: Probe| Anchor {
        reference_logits: candidate.logits.clone(),
        probe: candidate,
        loss_limit: 0.125,
    };
    ReadoutStepRequest {
        schema: readout::SCHEMA_READOUT_STEP_REQUEST.into(),
        run_id: "repair".into(),
        frame: "frozen feature coordinates / [0, 1]".into(),
        checkpoint: "parent".into(),
        reference_checkpoint: "parent".into(),
        split: RepairSplit::Dev,
        target: probe("weak", vec![1.0, 1.0, 1.0], 1),
        anchors: vec![
            old(probe("limits", vec![1.0, 0.0, 0.0], 0)),
            old(probe("helps", vec![0.0, 1.0, 0.0], 1)),
        ],
        preserve_rows: vec![vec![0.0, 0.0, 1.0]],
        fixed_anchors: vec![],
        direction: Some(vec![vec![-1.0, -1.0, -5.0], vec![1.0, 1.0, 5.0]]),
        caliber: ReadoutCaliber {
            max_step: 1.0,
            max_bisections: 25,
            rate: 0.5,
            relative_cutoff: 1e-12,
            logit_tolerance: 1e-9,
            loss_error_bound: 1e-10,
        },
        provenance: "synthetic fixture".into(),
    }
}

fn event_probe(id: &str, features: [f64; 3], logits: [f64; 3], answer: Answer) -> Probe {
    Probe {
        id: id.into(),
        features: features.to_vec(),
        logits: logits.to_vec(),
        answer,
    }
}

fn measured_anchor(candidate: Probe, loss_limit: f64) -> Anchor {
    Anchor {
        reference_logits: candidate.logits.clone(),
        probe: candidate,
        loss_limit,
    }
}

fn predicted_gain(emission: &Emission) -> Result<Option<Value>, RsiError> {
    const CLAIM: &str = "atlas.rsi.dynamic_feedback.predicted_gain_nats";
    if !emission.selects(CLAIM) {
        return Ok(None);
    }
    let mut request = readout_fixture();
    request.preserve_rows.clear();
    request.target = event_probe(
        "two answers",
        [1.0, 0.0, 0.0],
        [0.0, 0.0, -9.0],
        Answer::Set(vec![0, 2]),
    );
    request.anchors = vec![measured_anchor(
        event_probe("unchanged", [0.0; 3], [0.0; 3], Answer::Single(0)),
        0.1,
    )];
    request.direction = Some(vec![
        vec![0.0; 3],
        vec![4.0, 0.0, 0.0],
        vec![16.0, 0.0, 0.0],
    ]);
    let stated = readout::propose(&request)
        .map_err(|error| RsiError::Invalid(format!("读出头提议失败：{error}")))?;
    request.direction = None;
    request.target.logits = vec![-1000.0, 0.0, -999.0];
    let searched = readout::propose(&request)
        .map_err(|error| RsiError::Invalid(format!("读出头提议失败：{error}")))?;
    let stated_gain = stated
        .value
        .predicted_gain_nats
        .ok_or_else(|| RsiError::Invalid("声明方向没有预测增益".into()))?;
    let searched_gain = searched
        .value
        .predicted_gain_nats
        .ok_or_else(|| RsiError::Invalid("自选方向没有预测增益".into()))?;
    let rows = vec![
        measurement(
            "stated_direction",
            &["readout"],
            json!({
                "predicted_gain_nats": rational(stated_gain)?,
                "step": match stated.value.step {
                    Some(step) => Value::from(rational(step)?),
                    None => Value::Null,
                },
                "status": format!("{:?}", stated.value.status),
            }),
        ),
        measurement(
            "searched_direction",
            &["readout"],
            json!({
                "predicted_gain_nats": rational(searched_gain)?,
                "step": match searched.value.step {
                    Some(step) => Value::from(rational(step)?),
                    None => Value::Null,
                },
                "status": format!("{:?}", searched.value.status),
            }),
        ),
    ];
    Ok(Some(certificate(
        CLAIM,
        "crates/atlas-recursion/src/rsi/dynamic_feedback/tests.rs:162,170",
        expectation(&rational(0.6)?, "0"),
        all_of(vec![
            metric_on(
                "stated_direction",
                "predicted_gain_nats",
                "gt",
                &rational(0.6)?,
            ),
            metric_on(
                "searched_direction",
                "predicted_gain_nats",
                "gt",
                &rational(0.5)?,
            ),
        ]),
        rows,
        emission,
    )))
}

/// 训练动力学侧的全部证书。
pub(super) fn claims(emission: &Emission) -> Result<Vec<Value>, RsiError> {
    let mut claims = Vec::new();
    if let Some(claim) = finite_difference(emission)? {
        claims.push(claim);
    }
    if let Some(claim) = predicted_gain(emission)? {
        claims.push(claim);
    }
    Ok(claims)
}
