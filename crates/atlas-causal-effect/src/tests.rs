//! X1 接入测试：闭式参照全部手算（线性中介不变量、node vs path confound、
//! 四元组 verdict、needs_backend 延迟态、estimand 公式草图、non_authorities），
//! 独立于被测实现。
//!
//! 闭式（线性中介 m=a*x, y=b*x+c*m, dx=x_src-x_base）：
//! `TE=(b+c*a)dx`、`NDE=b*dx`、`NIE=c*a*dx`、`TE=NDE+NIE`。
//! 取 a=2, b=3, c=5, dx=0.1：TE=1.3、NDE=0.3、NIE=1.0。

use serde_json::json;

use crate::causal_effect::*;

/// 一份带完整 L1 身份八元组的基准请求。
fn request() -> CausalEffectRequest {
    CausalEffectRequest {
        model: "synthetic_linear_circuit".into(),
        pathway: "x->m->y".into(),
        quantity: "effect".into(),
        condition: "fixed_dx".into(),
        variable: "x".into(),
        estimator: "patch".into(),
        scope: "synthetic".into(),
        unit: "nat".into(),
        readout_node: Some("y".into()),
        patch: None,
        circuit: None,
        control: None,
        effects: None,
        abstraction: None,
        faithfulness: None,
        seeds: vec![20261108],
        artifacts: vec![],
    }
}

/// 一份 patch 声明。
fn patch_spec(kind: PatchKind) -> PatchSpec {
    PatchSpec {
        kind,
        source_node: "m".into(),
        edge: Some(PatchEdge {
            src: "m".into(),
            dst: "y".into(),
        }),
        base_input: "x_base".into(),
        source_input: "x_src".into(),
    }
}

#[test]
fn closed_form_mediation_matches_hand_calc() {
    let m = LinearMediation { a: 2.0, b: 3.0, c: 5.0 };
    let dx = 0.1;
    assert!((m.total(dx) - 1.3).abs() < 1e-12);
    assert!((m.direct(dx) - 0.3).abs() < 1e-12);
    assert!((m.indirect(dx) - 1.0).abs() < 1e-12);
    assert!((m.path_patch_mediator(dx) - 1.0).abs() < 1e-12);
    assert!((m.total(dx) - m.direct(dx) - m.indirect(dx)).abs() < 1e-12);
}

#[test]
fn node_vs_path_confound_under_residual_direct_path() {
    // 残差读数 y = wo*(x + p*x + wm*(x + p*x)) 给一个 head 同时有 DIRECT 路径
    // (wo*p*dx) 与 MEDIATION 路径 (wo*wm*p*dx)。node patch = 两者；path patch
    // (head->mlp) = 只有中介。标量实例：wo=1, p=2, wm=3, dx=0.1。
    let (wo, p, wm, dx) = (1.0_f64, 2.0_f64, 3.0_f64, 0.1_f64);
    let direct = wo * p * dx; // 0.2
    let mediation = wo * wm * p * dx; // 0.6
    let node_patch = direct + mediation; // 0.8
    let path_patch = mediation; // 0.6
    assert!((node_patch - 0.8).abs() < 1e-12);
    assert!((path_patch - 0.6).abs() < 1e-12);
    assert!((node_patch - path_patch - direct).abs() < 1e-12);
}

#[test]
fn verdict_logic_matches_numpy_four_tuple() {
    // 定向 dx（确定）：value 0.0632554，点 CI，null 0 ⇒ exceeds_null。
    let directed = readout_from_summary(0.0632554, (0.0632554, 0.0632554), 0.0, Provenance::default());
    assert_eq!(assess(&directed), Verdict::ExceedsNull);
    // 对称 dx（诚实负结果）：CI 含 0 ⇒ undetermined。
    let symmetric = readout_from_summary(0.0674, (-0.038, 0.169), 0.0, Provenance::default());
    assert_eq!(assess(&symmetric), Verdict::Undetermined);
}

#[test]
fn needs_backend_keeps_computed_and_states_reachable() {
    let s = needs_backend_no_executor(vec!["closed_form_algebra".into(), "verdict_logic".into()]);
    match s {
        Status::NeedsBackend {
            computed,
            reachable,
            missing,
        } => {
            assert_eq!(computed.len(), 2);
            assert!(reachable.contains("L1"));
            assert!(missing.contains("executor"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn estimand_formula_sketches_present() {
    assert!(formula_sketch(&Estimand::TotalEffect).contains("TE"));
    assert!(formula_sketch(&Estimand::NaturalIndirectEffect).contains("NIE"));
    assert!(formula_sketch(&Estimand::PathSpecific {
        edges: vec!["h->mlp".into()]
    })
    .contains("PSE"));
    assert!(formula_sketch(&Estimand::InterchangeInterventionAccuracy).contains("IIA"));
    assert!(formula_sketch(&Estimand::CircuitFaithfulness).contains("faith"));
    assert_eq!(MEDIATION_INVARIANT, "TE = NDE + NIE (linear/no-interaction)");
}

#[test]
fn non_authorities_forbid_mutation_and_promotion() {
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("train")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("real_evidence")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("hardcode")));
    assert!(NON_AUTHORITIES.iter().any(|s| s.contains("payload")));
}

#[test]
fn edge_rejects_mixed_estimator_and_unit() {
    let a = Identity {
        unit: "nat".into(),
        estimator: "patch".into(),
        scope: "s".into(),
        condition: "c".into(),
        ..Default::default()
    };
    let mut b = a.clone();
    assert!(edge_admissible(&a, &b).is_ok());
    b.estimator = "ig".into();
    assert!(edge_admissible(&a, &b).is_err());
    b.estimator = "patch".into();
    b.unit = "logit".into();
    assert!(edge_admissible(&a, &b).is_err());
}

#[test]
fn contract_producer_fills_y14_effect_port() {
    let c = contract();
    let producer = c
        .iter()
        .find(|o| o.operation == "causal_effect.patch_effect")
        .unwrap();
    assert_eq!(producer.level, "L1");
    assert_eq!(producer.effect, "read");
    assert!(producer.outputs.iter().any(|p| p.0 == "effect"));
    assert!(producer.outputs.iter().any(|p| p.0 == "witness"));
    // 五个 operation 全部登记。
    assert_eq!(registry_summary().len(), 5);
    assert_eq!(causal_effect_request_schema(), crate::SCHEMA_CAUSAL_EFFECT_REQUEST);
}

#[test]
fn evaluate_patch_effect_closed_form() {
    let mut req = request();
    req.patch = Some(patch_spec(PatchKind::NodeInterchange));
    req.circuit = Some(LinearCircuit {
        a: 2.0,
        b: 3.0,
        c: 5.0,
        dx: 0.1,
    });
    req.control = Some(ControlSpec {
        control_value: 0.0,
        null_half_width: 0.0,
        ci_lo: 0.9,
        ci_hi: 1.1,
        method: Some("bootstrap".into()),
    });
    let reading = evaluate_causal_effect("causal_effect.patch_effect", &req).unwrap();
    assert_eq!(reading.value, Some(1.0));
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.verdict.as_deref(), Some("exceeds_null"));
    assert_eq!(reading.estimand, "patch_effect");
    assert_eq!(reading.schema, crate::SCHEMA_CAUSAL_EFFECT);
    assert_eq!(reading.identity.model, "synthetic_linear_circuit");
}

#[test]
fn evaluate_path_effect_closed_form() {
    let mut req = request();
    req.patch = Some(patch_spec(PatchKind::PathSpecific));
    req.circuit = Some(LinearCircuit {
        a: 2.0,
        b: 3.0,
        c: 5.0,
        dx: 0.1,
    });
    req.control = Some(ControlSpec {
        control_value: 0.0,
        null_half_width: 0.0,
        ci_lo: 0.9,
        ci_hi: 1.1,
        method: None,
    });
    let reading = evaluate_causal_effect("causal_effect.path_effect", &req).unwrap();
    assert_eq!(reading.value, Some(1.0));
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.estimand, "path_effect");
}

#[test]
fn evaluate_decompose_invariant() {
    let mut req = request();
    req.effects = Some(EffectTriple {
        total: 1.3,
        direct: 0.3,
        indirect: 1.0,
        interaction_tol: Some(1e-12),
    });
    let reading = evaluate_causal_effect("causal_effect.decompose", &req).unwrap();
    assert!(reading.value.unwrap().abs() < 1e-12);
    assert_eq!(reading.status, "ready");
    assert!(reading.residual.unwrap().abs() < 1e-12);
    assert_eq!(reading.total, Some(1.3));
    assert_eq!(reading.direct, Some(0.3));
    assert_eq!(reading.indirect, Some(1.0));
}

#[test]
fn evaluate_abstraction_check_iia() {
    let mut req = request();
    req.abstraction = Some(AbstractionSpec {
        low_readouts: vec![1.0, 2.0, 3.0],
        high_readouts: vec![1.0, 2.6, 3.0],
        tol: 0.5,
    });
    let reading = evaluate_causal_effect("causal_effect.abstraction_check", &req).unwrap();
    assert!((reading.value.unwrap() - 2.0 / 3.0).abs() < 1e-15);
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.n_interventions, Some(3));
    assert_eq!(reading.tol, Some(0.5));
}

#[test]
fn evaluate_circuit_faithfulness() {
    let mut req = request();
    req.faithfulness = Some(FaithfulnessSpec {
        full_effect: 1.3,
        circuit_effect: 1.0,
    });
    let reading = evaluate_causal_effect("causal_effect.circuit_faithfulness", &req).unwrap();
    assert!((reading.value.unwrap() - 1.0 / 1.3).abs() < 1e-15);
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.full_effect, Some(1.3));
    assert_eq!(reading.circuit_effect, Some(1.0));
}

#[test]
fn three_state_boundaries() {
    // Missing：patch_effect 缺 patch 声明。
    let mut req = request();
    req.circuit = Some(LinearCircuit {
        a: 2.0,
        b: 3.0,
        c: 5.0,
        dx: 0.1,
    });
    match evaluate_causal_effect("causal_effect.patch_effect", &req) {
        Err(CausalEffectError::Missing(reason)) => {
            assert!(reason.contains("patch_spec_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }

    // NeedsBackend：有 patch 但无显式线性电路 ⇒ 需要 forward-with-patch 执行器。
    let mut req = request();
    req.patch = Some(patch_spec(PatchKind::NodeInterchange));
    match evaluate_causal_effect("causal_effect.patch_effect", &req) {
        Err(CausalEffectError::NeedsBackend(reason)) => {
            assert!(reason.contains("forward-with-patch"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }

    // Undetermined：未知 operation。
    let req = request();
    match evaluate_causal_effect("causal_effect.unknown", &req) {
        Err(CausalEffectError::Undetermined(reason)) => {
            assert!(reason.contains("unknown_operation"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }

    // Undetermined：faithfulness 的完整效应为 0 ⇒ 比值无定义（不补 0）。
    let mut req = request();
    req.faithfulness = Some(FaithfulnessSpec {
        full_effect: 0.0,
        circuit_effect: 1.0,
    });
    match evaluate_causal_effect("causal_effect.circuit_faithfulness", &req) {
        Err(CausalEffectError::Undetermined(reason)) => {
            assert!(reason.contains("full_effect_zero"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }

    // NeedsBackend：abstraction_check 无显式读数 ⇒ 需要后端执行。
    let req = request();
    match evaluate_causal_effect("causal_effect.abstraction_check", &req) {
        Err(CausalEffectError::NeedsBackend(reason)) => {
            assert!(reason.contains("后端"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn soft_undetermined_readings() {
    // CI 含 0 ⇒ undetermined（诚实负结果，不补 0）。
    let mut req = request();
    req.patch = Some(patch_spec(PatchKind::NodeInterchange));
    req.circuit = Some(LinearCircuit {
        a: 2.0,
        b: 3.0,
        c: 5.0,
        dx: 0.1,
    });
    req.control = Some(ControlSpec {
        control_value: 0.0,
        null_half_width: 0.0,
        ci_lo: -0.5,
        ci_hi: 0.5,
        method: None,
    });
    let reading = evaluate_causal_effect("causal_effect.patch_effect", &req).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert_eq!(reading.verdict.as_deref(), Some("undetermined"));

    // 无控制参照 ⇒ undetermined（不发明参照）。
    let mut req = request();
    req.patch = Some(patch_spec(PatchKind::NodeInterchange));
    req.circuit = Some(LinearCircuit {
        a: 2.0,
        b: 3.0,
        c: 5.0,
        dx: 0.1,
    });
    let reading = evaluate_causal_effect("causal_effect.patch_effect", &req).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert_eq!(reading.verdict.as_deref(), Some("missing_reference"));

    // decompose 交互容差缺失 ⇒ undetermined。
    let mut req = request();
    req.effects = Some(EffectTriple {
        total: 1.3,
        direct: 0.3,
        indirect: 1.0,
        interaction_tol: None,
    });
    let reading = evaluate_causal_effect("causal_effect.decompose", &req).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert!(reading.reason.unwrap().contains("interaction_tol_missing"));
}

#[test]
fn request_schema_round_trip() {
    let req: CausalEffectRequest = serde_json::from_value(json!({
        "model": "synthetic_linear_circuit",
        "pathway": "x->m->y",
        "quantity": "effect",
        "condition": "fixed_dx",
        "variable": "x",
        "estimator": "patch",
        "scope": "synthetic",
        "unit": "nat",
        "patch": {
            "kind": "node_interchange",
            "source_node": "m",
            "edge": {"src": "m", "dst": "y"},
            "base_input": "x_base",
            "source_input": "x_src"
        },
        "circuit": {"a": 2.0, "b": 3.0, "c": 5.0, "dx": 0.1},
        "control": {
            "control_value": 0.0,
            "null_half_width": 0.0,
            "ci_lo": 0.9,
            "ci_hi": 1.1,
            "method": "bootstrap"
        },
        "seeds": [20261108]
    }))
    .expect("deserialize request");
    assert_eq!(req.patch.as_ref().unwrap().kind, PatchKind::NodeInterchange);
    let reading = evaluate_causal_effect("causal_effect.patch_effect", &req).unwrap();
    let value = serde_json::to_value(&reading).expect("serialize reading");
    assert_eq!(value["schema"], crate::SCHEMA_CAUSAL_EFFECT);
    assert_eq!(value["status"], "ready");
    assert_eq!(value["reference"]["kind"], "control");
    assert_eq!(value["uncertainty"]["kind"], "ci95");
}
