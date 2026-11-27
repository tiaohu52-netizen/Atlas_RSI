use super::*;

fn tensor(object: &str) -> Target {
    Target {
        object: object.into(),
        object_kind: "tensor".into(),
    }
}

fn cost(forwards: u64, memory_gib: f64, seconds: u64) -> Cost {
    Cost {
        forwards: Some(forwards),
        memory_gib: Some(memory_gib),
        seconds: Some(seconds),
    }
}

fn probe(id: &str, forwards: u64) -> Probe {
    Probe {
        id: id.into(),
        target: tensor("blk.12.attn_q.weight"),
        change: "1.75bpw/group128 → 1.5bpw/group64".into(),
        observable: Observable {
            name: "nll_mean".into(),
            direction: "decrease".into(),
            magnitude: Some(Magnitude {
                low: 0.02,
                high: 0.08,
                unit: "nats/token".into(),
            }),
        },
        falsifier: Falsifier {
            metric: "nll_mean".into(),
            condition: "value - reference > 0".into(),
            first_break: "nll_mean 上升超过 0.02 时假设先崩".into(),
        },
        cost: cost(forwards, 59.2, 900),
    }
}

fn ready_reading() -> Measurement {
    Measurement {
        status: "ready".into(),
        value: Some(2.31),
        reference: Some(2.38),
        uncertainty: Some(0.004),
        provenance: Some(Provenance {
            provider: "fixture".into(),
            operation: "synthetic_forward".into(),
            input_digest: Some("sha256:fixture".into()),
            ..Default::default()
        }),
        reason: None,
    }
}

fn budget(max_forwards: Option<u64>) -> Budget {
    Budget {
        max_forwards,
        max_memory_gib: Some(63.98),
        max_seconds: Some(3600),
    }
}

fn request(
    probes: Vec<Probe>,
    readings: BTreeMap<String, Measurement>,
    budget: Budget,
) -> WitnessRequest {
    WitnessRequest {
        intent: Intent {
            kind: "precision".into(),
            description: "降低 blk.12 的权重量化位宽".into(),
            objects: vec![tensor("blk.12.attn_q.weight")],
        },
        budget,
        provider: ProviderDecl {
            kind: "fixture".into(),
            readings,
            real_forward: None,
        },
        probes,
    }
}

fn readings(entries: Vec<(&str, Measurement)>) -> BTreeMap<String, Measurement> {
    entries
        .into_iter()
        .map(|(key, value)| (key.to_string(), value))
        .collect()
}

#[test]
fn empty_probe_set_is_empty_not_error() {
    let set = search(&request(Vec::new(), BTreeMap::new(), budget(Some(32))));
    assert_eq!(set.status, "empty");
    assert!(set.candidates.is_empty());
    assert!(!set.reasons.is_empty());
}

#[test]
fn over_budget_candidate_is_excluded() {
    let set = search(&request(
        vec![probe("c1", 4)],
        BTreeMap::new(),
        budget(Some(1)),
    ));
    assert!(set.candidates.is_empty());
    assert_eq!(set.status, "empty");
    assert_eq!(set.rejected.len(), 1);
    assert_eq!(set.rejected[0].code, "over_budget");
    assert!(set.rejected[0].reason.contains("forwards"));
}

#[test]
fn provider_missing_is_named_and_never_zeroed() {
    let set = search(&request(
        vec![probe("c1", 4)],
        BTreeMap::new(),
        budget(Some(32)),
    ));
    assert_eq!(set.candidates.len(), 1);
    assert_eq!(set.candidates[0].status, "missing");
    assert!(set.candidates[0].evidence.value.is_none());
    let json = serde_json::to_value(&set).unwrap();
    assert!(json["candidates"][0]["evidence"].get("value").is_none());
    assert_eq!(set.status, "partial");
}

#[test]
fn duplicate_identical_probe_is_idempotent() {
    let single = request(
        vec![probe("c1", 4)],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    );
    let doubled = request(
        vec![probe("c1", 4), probe("c1", 4)],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    );
    assert_eq!(search(&doubled), search(&single));
}

#[test]
fn conflicting_duplicate_id_is_rejected() {
    let mut second = probe("c1", 4);
    second.change = "另一处改动".into();
    let set = search(&request(
        vec![probe("c1", 4), second],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    ));
    assert_eq!(set.candidates.len(), 1);
    assert!(set
        .rejected
        .iter()
        .any(|rejected| rejected.code == "duplicate_conflict"));
}

#[test]
fn undecidable_falsifier_is_rejected() {
    let mut broken = probe("c1", 4);
    broken.falsifier.condition = "  ".into();
    let set = search(&request(
        vec![broken],
        BTreeMap::new(),
        budget(Some(32)),
    ));
    assert!(set.candidates.is_empty());
    assert_eq!(set.rejected[0].code, "unresolvable_falsifier");
}

#[test]
fn declaration_order_is_preserved_without_ranking() {
    let set = search(&request(
        vec![probe("c2", 4), probe("c1", 4)],
        readings(vec![
            ("c2", ready_reading()),
            ("c1", ready_reading()),
        ]),
        budget(Some(32)),
    ));
    let ids: Vec<&str> = set
        .candidates
        .iter()
        .map(|candidate| candidate.id.as_str())
        .collect();
    assert_eq!(ids, vec!["c2", "c1"]);
    assert_eq!(set.status, "ready");
}

#[test]
fn ready_candidate_carries_all_four_readings() {
    let set = search(&request(
        vec![probe("c1", 4)],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    ));
    let candidate = &set.candidates[0];
    assert_eq!(candidate.status, "ready");
    assert_eq!(candidate.cost_status, "known");
    let evidence = &candidate.evidence;
    assert_eq!(evidence.value, Some(2.31));
    assert_eq!(evidence.reference, Some(2.38));
    assert_eq!(evidence.uncertainty, Some(0.004));
    assert!(evidence.provenance.is_some());
}

#[test]
fn unknown_cost_is_undetermined_not_zeroed() {
    let mut incomplete = probe("c1", 4);
    incomplete.cost.forwards = None;
    let set = search(&request(
        vec![incomplete],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    ));
    assert_eq!(set.candidates[0].cost_status, "missing");
    assert_eq!(set.candidates[0].status, "undetermined");
    assert!(set.candidates[0].cost.forwards.is_none());
}

#[test]
fn missing_magnitude_is_undetermined() {
    let mut vague = probe("c1", 4);
    vague.observable.magnitude = None;
    let set = search(&request(
        vec![vague],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    ));
    assert_eq!(set.candidates[0].status, "undetermined");
    assert!(set.candidates[0].observable.magnitude.is_none());
}

#[test]
fn unimplemented_provider_is_reported_not_guessed() {
    let mut unbound = request(
        vec![probe("c1", 4)],
        readings(vec![("c1", ready_reading())]),
        budget(Some(32)),
    );
    unbound.provider.kind = "packed_ternary".into();
    let set = search(&unbound);
    assert_eq!(set.status, "needs_provider");
    assert!(set.candidates.is_empty());
    assert!(set.reasons.iter().any(|reason| reason.contains("packed_ternary")));
}

#[test]
fn real_forward_without_config_is_needs_provider() {
    let mut unconfigured = request(
        vec![probe("c1", 4)],
        BTreeMap::new(),
        budget(Some(32)),
    );
    unconfigured.provider.kind = "real_forward".into();
    let set = search(&unconfigured);
    assert_eq!(set.status, "needs_provider");
    assert!(set.candidates.is_empty());
    assert!(set
        .reasons
        .iter()
        .any(|reason| reason.contains("缺运行参数")));
}
