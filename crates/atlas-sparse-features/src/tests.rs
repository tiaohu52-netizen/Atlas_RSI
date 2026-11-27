//! X9 接入测试：probe 的 closed_form 闭式对照全部手算（线性 encoder/decoder 往返、
//! ReLU/L0/死特征、常数 R² 未定义、相干度、feature edit 闭式、置换/尺度匹配、零原子、
//! 缺 planted 状态、只读契约），独立于被测实现；另补四个 operation 求值器的三态语义。
//!
//! 这些测试不读任何 payload、不加载模型、不训练 SAE、不执行前向。

use crate::sparse_features::*;

fn approx(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} vs {b} (tol {tol})");
}

fn identity_2() -> Vec<Vec<f64>> {
    vec![vec![1.0, 0.0], vec![0.0, 1.0]]
}

// ---------------------------------------------------------------------------
// probe 单元测试（src/lib.rs 的 closed-form 对照）
// ---------------------------------------------------------------------------

#[test]
fn linear_encoder_decoder_roundtrip() {
    let h = [vec![2.0, 3.0], vec![4.0, 1.0]];
    let enc = identity_2();
    let dec = identity_2();
    let b = [0.0, 0.0];
    let codes: Vec<Vec<f64>> = h.iter().map(|row| encode(row, &enc, &b).unwrap()).collect();
    assert_eq!(codes[0], vec![2.0, 3.0]);
    let xh: Vec<Vec<f64>> = codes.iter().map(|row| decode(row, &dec, &b).unwrap()).collect();
    assert_eq!(xh, h);
    approx(reconstruction_r2(&h, &xh).unwrap(), 1.0, 1e-15);
}

#[test]
fn relu_encoder_and_sparsity_counts() {
    let enc = vec![vec![1.0, 0.0], vec![0.0, 1.0], vec![0.0, 0.0]];
    let b = [0.0, 0.0, 0.0];
    let codes = encode(&[2.0, -1.0], &enc, &b).unwrap();
    assert_eq!(codes, vec![2.0, 0.0, 0.0]);
    let batch = vec![codes.clone(), vec![0.0, 2.0, 0.0]];
    approx(mean_l0(&batch, 1e-9).unwrap(), 1.0, 1e-15);
    assert_eq!(dead_feature_count(&batch, 1e-9).unwrap(), 1);
}

#[test]
fn constant_observations_have_no_r2() {
    assert!(reconstruction_r2(&[vec![1.0, 1.0]], &[vec![0.0, 1.0]]).is_none());
}

#[test]
fn orthogonal_atoms_have_zero_coherence() {
    approx(coherence(&identity_2()).unwrap(), 0.0, 1e-15);
}

#[test]
fn feature_effect_is_declared_readout_algebra() {
    // delta * w . atom = 3 * ([1,2].[2,1]) = 12.
    approx(feature_effect(&[1.0, 2.0], &[2.0, 1.0], 3.0).unwrap(), 12.0, 1e-15);
}

#[test]
fn atom_matching_is_sign_and_permutation_insensitive_but_scale_is_lost() {
    let learned = vec![vec![0.0, 2.0], vec![3.0, 0.0]];
    let planted = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    let m = atom_matches(&learned, &planted).unwrap();
    assert_eq!(m[0].as_ref().unwrap().atom, 1);
    assert_eq!(m[1].as_ref().unwrap().atom, 0);
    approx(m[0].as_ref().unwrap().best_abs_cos, 1.0, 1e-15);
    approx(m[1].as_ref().unwrap().best_abs_cos, 1.0, 1e-15);
}

#[test]
fn zero_atom_has_no_match() {
    let learned = vec![vec![0.0, 0.0]];
    let planted = vec![vec![1.0, 0.0]];
    assert!(atom_matches(&learned, &planted).unwrap()[0].is_none());
}

#[test]
fn missing_planted_is_undetermined_not_zero() {
    assert_eq!(identify_status(false), Status::Undetermined);
    match dictionary_status(true, true, false) {
        Status::NeedsBackend {
            missing,
            already_computed,
            ..
        } => {
            assert!(missing.contains("sparse codes"));
            assert!(already_computed.contains("pure-arithmetic"));
        }
        _ => panic!("expected needs_backend"),
    }
}

#[test]
fn contract_is_read_only_and_separates_identification() {
    assert_eq!(crate::KIND, "atlas.sparse_features/1");
    assert_eq!(crate::KIND_REQUEST, "atlas.sparse_features_request/1");
    assert_eq!(crate::OPERATIONS.len(), 4);
    assert_eq!(crate::OPERATIONS[0].0, "sparse_features.encode");
    assert_eq!(
        crate::OPERATIONS[1].0,
        "sparse_features.dictionary_metrics"
    );
    assert_eq!(
        crate::OPERATIONS[2].0,
        "sparse_features.feature_effect"
    );
    assert_eq!(crate::OPERATIONS[3].0, "sparse_features.identify");
    assert!(crate::NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("unique model mechanism")));
    assert!(crate::NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("reconstruction")));
    assert!(crate::NON_AUTHORITIES
        .iter()
        .any(|s| s.contains("real_evidence")));
}

// ---------------------------------------------------------------------------
// 四个 operation 求值器的三态语义
// ---------------------------------------------------------------------------

#[test]
fn encode_ready_and_honest_states() {
    let request = SparseFeaturesRequest {
        activations: Some(vec![vec![2.0, 3.0], vec![4.0, 1.0]]),
        encoder: Some(identity_2()),
        encoder_bias: Some(vec![0.0, 0.0]),
        decoder: Some(identity_2()),
        decoder_bias: Some(vec![0.0, 0.0]),
        threshold: Some(1e-9),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_encode(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.operation, "sparse_features.encode");
    match reading.value {
        Some(Payload::Encoded(encoded)) => {
            assert_eq!(encoded.codes, vec![vec![2.0, 3.0], vec![4.0, 1.0]]);
            assert!(encoded.support.is_some());
            assert!(encoded.reconstruction.is_some());
            approx(encoded.reconstruction_r2.unwrap(), 1.0, 1e-15);
        }
        other => panic!("expected encoded payload，得到 {other:?}"),
    }

    // 无激活 ⇒ needs_backend（本组件不执行模型）。
    match evaluate_encode(&SparseFeaturesRequest::default()) {
        Err(SparseFeaturesError::NeedsBackend(reason)) => {
            assert!(reason.contains("activations_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }

    // 维度不匹配 ⇒ incomparable（不静默截断）。
    let ragged = SparseFeaturesRequest {
        activations: Some(vec![vec![1.0, 2.0], vec![3.0]]),
        encoder: Some(identity_2()),
        encoder_bias: Some(vec![0.0, 0.0]),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_encode(&ragged).unwrap();
    assert_eq!(reading.status, Status::Incomparable);
    assert!(reading.reason.unwrap().contains("activations_ragged"));
}

#[test]
fn dictionary_metrics_ready_and_undefined_r2() {
    let request = SparseFeaturesRequest {
        activations: Some(vec![vec![2.0, 3.0], vec![4.0, 1.0]]),
        codes: Some(vec![vec![2.0, 3.0], vec![4.0, 1.0]]),
        decoder: Some(identity_2()),
        decoder_bias: Some(vec![0.0, 0.0]),
        threshold: Some(1e-9),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_dictionary_metrics(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    match reading.value {
        Some(Payload::DictionaryMetrics(metrics)) => {
            approx(metrics.r2.unwrap(), 1.0, 1e-15);
            approx(metrics.mean_l0.unwrap(), 2.0, 1e-15);
            assert_eq!(metrics.dead_features.unwrap(), 0);
            approx(metrics.coherence.unwrap(), 0.0, 1e-15);
        }
        other => panic!("expected dictionary metrics payload，得到 {other:?}"),
    }

    // 常数观测 ⇒ r2 未定义 ⇒ undetermined（不补 0）。
    let constant = SparseFeaturesRequest {
        activations: Some(vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        codes: Some(vec![vec![1.0, 1.0], vec![1.0, 1.0]]),
        decoder: Some(identity_2()),
        decoder_bias: Some(vec![0.0, 0.0]),
        threshold: Some(1e-9),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_dictionary_metrics(&constant).unwrap();
    assert_eq!(reading.status, Status::Undetermined);
    let reason = reading.reason.unwrap();
    assert!(reason.contains("metrics_undefined"), "{reason}");
    match reading.value {
        Some(Payload::DictionaryMetrics(metrics)) => assert!(metrics.r2.is_none()),
        other => panic!("expected dictionary metrics payload，得到 {other:?}"),
    }

    // 缺阈值 ⇒ missing（显式输入）。
    match evaluate_dictionary_metrics(&SparseFeaturesRequest {
        activations: Some(vec![vec![1.0, 0.0]]),
        codes: Some(vec![vec![1.0, 0.0]]),
        decoder: Some(identity_2()),
        decoder_bias: Some(vec![0.0, 0.0]),
        ..SparseFeaturesRequest::default()
    }) {
        Err(SparseFeaturesError::Missing(reason)) => {
            assert!(reason.contains("threshold_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}

#[test]
fn feature_effect_ready_and_dimension_mismatch() {
    let request = SparseFeaturesRequest {
        readout_weights: Some(vec![1.0, 2.0]),
        atom: Some(vec![2.0, 1.0]),
        delta: Some(3.0),
        unit: Some("logits".into()),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_feature_effect(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.unit, "logits");
    match reading.value {
        Some(Payload::Scalar(effect)) => approx(effect, 12.0, 1e-15),
        other => panic!("expected scalar payload，得到 {other:?}"),
    }
    assert!(reading.provenance.contains("NOT a causal estimate"));

    // 无读出 ⇒ needs_backend。
    match evaluate_feature_effect(&SparseFeaturesRequest::default()) {
        Err(SparseFeaturesError::NeedsBackend(reason)) => {
            assert!(reason.contains("readout_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }

    // 维度不匹配 ⇒ incomparable。
    let mismatch = SparseFeaturesRequest {
        readout_weights: Some(vec![1.0, 2.0, 3.0]),
        atom: Some(vec![2.0, 1.0]),
        delta: Some(3.0),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_feature_effect(&mismatch).unwrap();
    assert_eq!(reading.status, Status::Incomparable);
    assert!(reading
        .reason
        .unwrap()
        .contains("readout_atom_dimension_mismatch"));
}

#[test]
fn identify_ready_and_planted_absent() {
    let request = SparseFeaturesRequest {
        learned_atoms: Some(vec![vec![0.0, 2.0], vec![3.0, 0.0]]),
        planted_atoms: Some(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_identify(&request).unwrap();
    assert_eq!(reading.status, Status::Ready);
    assert_eq!(reading.reference, Reference::PlantedMatch(1.0));
    match reading.value {
        Some(Payload::AtomMatches(matches)) => {
            assert_eq!(matches[0].as_ref().unwrap().atom, 1);
            assert_eq!(matches[1].as_ref().unwrap().atom, 0);
        }
        other => panic!("expected atom matches payload，得到 {other:?}"),
    }

    // 无 planted ⇒ undetermined（不是 0 匹配）。
    let no_planted = SparseFeaturesRequest {
        learned_atoms: Some(vec![vec![1.0, 0.0]]),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_identify(&no_planted).unwrap();
    assert_eq!(reading.status, Status::Undetermined);
    assert!(reading.reason.unwrap().contains("planted_absent"));

    // 无 learned ⇒ needs_backend。
    match evaluate_identify(&SparseFeaturesRequest::default()) {
        Err(SparseFeaturesError::NeedsBackend(reason)) => {
            assert!(reason.contains("learned_atoms_missing"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn unified_dispatch_matches_port_operations() {
    let request = SparseFeaturesRequest {
        operation: Some("identify".into()),
        learned_atoms: Some(vec![vec![0.0, 2.0], vec![3.0, 0.0]]),
        planted_atoms: Some(vec![vec![1.0, 0.0], vec![0.0, 1.0]]),
        ..SparseFeaturesRequest::default()
    };
    let reading = evaluate_sparse_features(&request).unwrap();
    assert_eq!(reading.operation, "sparse_features.identify");
    assert_eq!(reading.status, Status::Ready);

    match evaluate_sparse_features(&SparseFeaturesRequest::default()) {
        Err(SparseFeaturesError::Missing(reason)) => {
            assert!(reason.contains("operation_missing"), "{reason}")
        }
        other => panic!("必须产出 Missing，得到 {other:?}"),
    }
}
