//! crate 级集成测试：端口往返、三态语义与零 payload 纪律。

use serde_json::json;

use crate::cost::{
    evaluate_checkpoint_plan, evaluate_fusion_certificate, evaluate_io_bound, evaluate_op_cost,
    CostRequest, FusionEdge, HardwareParams, IoParams, OpSemantics, CheckpointParams,
};
use crate::{CostError, SCHEMA_OP_COST};

fn hardware() -> HardwareParams {
    HardwareParams {
        schema: crate::SCHEMA_HARDWARE_PARAMS.into(),
        p_peak: 1.0e12,
        b_fast: 1.0e11,
        s_fast: 16 * 1024 * 1024,
        p_io: 4,
    }
}

fn request() -> CostRequest {
    CostRequest {
        op: OpSemantics::Matmul { m: 2, k: 3, n: 4 },
        dtype: "f32".into(),
        hardware: hardware(),
        graph: vec![FusionEdge {
            from: "a".into(),
            to: "b".into(),
        }],
        fusion_group: vec!["a".into(), "b".into()],
        tensor_elements: Default::default(),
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
fn op_cost_json_round_trip() {
    let cost = evaluate_op_cost(&request()).expect("ready");
    let text = serde_json::to_string(&cost).expect("serialize");
    let back: crate::cost::OpCost = serde_json::from_str(&text).expect("deserialize");
    assert_eq!(back, cost);
    assert_eq!(back.schema, SCHEMA_OP_COST);
}

#[test]
fn unknown_dtype_is_missing_not_guessed() {
    match evaluate_op_cost(&CostRequest {
        dtype: "int8".into(),
        ..request()
    }) {
        Err(CostError::Missing(reason)) => {
            assert!(reason.contains("dtype_unknown"), "{reason}");
        }
        other => panic!("未知 dtype 必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn zero_bytes_is_undetermined() {
    match crate::cost::arithmetic_intensity(10, 0) {
        Err(CostError::Undetermined(reason)) => {
            assert!(reason.contains("zero_bytes"), "{reason}");
        }
        other => panic!("bytes=0 必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn io_model_below_threshold_is_undetermined() {
    match evaluate_io_bound(&CostRequest {
        io: Some(IoParams {
            n: 8,
            s: 2,
            block: None,
        }),
        ..request()
    }) {
        Err(CostError::Undetermined(reason)) => {
            assert!(reason.contains("io_model_inapplicable"), "{reason}");
        }
        other => panic!("S < 3 必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn cyclic_graph_is_illegal() {
    let cert = evaluate_fusion_certificate(&CostRequest {
        graph: vec![
            FusionEdge {
                from: "a".into(),
                to: "b".into(),
            },
            FusionEdge {
                from: "b".into(),
                to: "a".into(),
            },
        ],
        ..request()
    })
    .expect("ready");
    assert_eq!(cert.verdict, "illegal");
}

#[test]
fn checkpoint_and_io_ready() {
    let io = evaluate_io_bound(&request()).expect("ready");
    assert!((io.q_min.unwrap() - 128.0).abs() < 1e-12);
    let plan = evaluate_checkpoint_plan(&request()).expect("ready");
    assert!((plan.k_star.unwrap() - 1200.0f64.sqrt()).abs() < 1e-12);
    // 重计算 FLOPs = L × 每层 FLOPs = 12 × 100，不是层数本身。
    assert_eq!(plan.recompute_flops, Some(1200.0));
}

#[test]
fn checkpoint_without_layer_flops_does_not_fake_recompute() {
    let mut request = request();
    request.checkpoint.as_mut().unwrap().per_layer_flops = None;
    let plan = evaluate_checkpoint_plan(&request).expect("ready");
    assert_eq!(plan.recompute_flops, None);
    assert!(plan.k_star.is_some());
}

#[test]
fn json_fixture_is_accepted() {
    let value = json!({
        "op": {"kind": "matmul", "m": 2, "k": 3, "n": 4},
        "dtype": "f32",
        "hardware": {
            "schema": "atlas.hardware_params/1",
            "p_peak": 1.0e12,
            "b_fast": 1.0e11,
            "s_fast": 16777216,
            "p_io": 4
        },
        "io": {"n": 8, "s": 16, "block": 2}
    });
    let request: CostRequest = serde_json::from_value(value).expect("deserialize");
    let cost = evaluate_op_cost(&request).expect("ready");
    assert_eq!(cost.flops, 48);
    let io = evaluate_io_bound(&request).expect("ready");
    assert_eq!(io.status, "ready");
}
