use super::*;

fn module(role: &str, energy: f64, best: f64, path: f64) -> FieldModule {
    FieldModule {
        module: format!("m.{role}"),
        role: role.to_string(),
        weight_numel: 100.0,
        layer: None,
        response_rms_weight: None,
        target_rms_weight: (energy / 100.0).sqrt(),
        reach_lora: u8::from(role == "attn" || role == "mlp"),
        best_capture_r: Some(best),
        random_capture_r: Some(0.03),
        cos_response_path: Some(path),
    }
}

fn field() -> FieldArtifact {
    let modules = vec![
        module("attn", 30.0, 0.95, 0.4),
        module("mlp", 20.0, 0.90, 0.2),
        module("embed", 50.0, 0.99, -0.1),
    ];
    FieldArtifact {
        schema: SCHEMA_FIELD_PROBE.to_string(),
        model: FieldModel {
            id: "hf:/tmp/model".to_string(),
        },
        corpus: FieldCorpus {
            id: "/tmp/corpus.json".to_string(),
        },
        summary: FieldSummary {
            target_energy_total: 100.0,
            reachable_energy_frac: 0.5,
        },
        field: BTreeMap::from([("null".to_string(), "random rank-8 capture".to_string())]),
        modules,
    }
}

#[test]
fn lora_stats_match_structure_mask() {
    let f = field();
    let st = ReachStats::compute(
        &f,
        OperatorKind::Tangent,
        &["attention-like", "mlp-like"],
        Some(8),
    );
    assert!((st.struct_reach - 0.5).abs() < 1e-9);
    assert!((st.gaps["embed"] - 0.5).abs() < 1e-9);
    let cap = st.capacity.expect("rank 8 可算容量");
    assert!((cap.value - 0.93).abs() < 1e-9);
    assert!((st.path_conflict.unwrap() - 0.32).abs() < 1e-9);
}

#[test]
fn capacity_is_none_when_rank_mismatches() {
    let f = field();
    let st = ReachStats::compute(
        &f,
        OperatorKind::Tangent,
        &["attention-like", "mlp-like"],
        Some(4),
    );
    assert!(st.capacity.is_none());
}

#[test]
fn validation_rejects_energy_drift() {
    let mut f = field();
    f.summary.target_energy_total = 90.0;
    assert!(f.validate().is_err());
}

#[test]
fn parses_rank_from_free_text() {
    assert_eq!(parse_rank("random rank-8 subspace capture"), Some(8));
    assert_eq!(parse_rank("no rank here"), None);
    assert_eq!(parse_rank("rank-16"), Some(16));
}
