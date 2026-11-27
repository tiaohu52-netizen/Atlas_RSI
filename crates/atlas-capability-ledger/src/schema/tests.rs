use super::*;

#[test]
fn every_kind_has_a_schema_and_an_id() {
    assert_eq!(SCHEMA_KINDS.len(), SCHEMA_IDS.len());
    for kind in SCHEMA_KINDS {
        assert!(schema_of(kind).is_some(), "kind `{kind}` 没有 schema");
        let (_, id) = SCHEMA_IDS
            .iter()
            .find(|(mapped, _)| *mapped == kind)
            .expect("kind 不在 SCHEMA_IDS");
        assert_eq!(kind_of_schema(id), Some(kind));
        assert!(file_name(kind).starts_with("atlas."));
    }
}

#[test]
fn schema_ids_stay_in_the_new_family() {
    for (_, id) in SCHEMA_IDS {
        assert!(
            id.starts_with("atlas.capability_ledger_"),
            "`{id}` 跑出了新前缀"
        );
        assert!(id.ends_with("/1"));
    }
}

#[test]
fn evidence_gate_uses_two_orders_of_magnitude() {
    let threshold = 0.01;
    assert_eq!(EvidenceGrade::new(0.0001, threshold).class, EvidenceClass::Resolved);
    assert_eq!(
        EvidenceGrade::new(0.0001000001, threshold).class,
        EvidenceClass::Marginal
    );
    assert_eq!(EvidenceGrade::new(0.001, threshold).class, EvidenceClass::Marginal);
    assert_eq!(
        EvidenceGrade::new(0.0010000001, threshold).class,
        EvidenceClass::Blocked
    );
    // T = 0 是审计里真实出现过的情形（m1 console 的 null band=0 声称）。
    assert_eq!(EvidenceGrade::new(0.0, 0.0).class, EvidenceClass::Blocked);
    assert_eq!(
        EvidenceGrade::new(f64::NAN, threshold).class,
        EvidenceClass::Blocked
    );
}

#[test]
fn combining_evidence_keeps_the_weaker_grade() {
    let resolved = EvidenceGrade::new(1e-7, 1e-2);
    let blocked = EvidenceGrade::new(1e-2, 1e-2);
    let merged = EvidenceGrade::combine(Some(&resolved), Some(&blocked)).unwrap();
    assert_eq!(merged.class, EvidenceClass::Blocked);
    assert_eq!(merged.resolution, 1e-2);
    assert_eq!(merged.threshold, 1e-2);
    assert_eq!(EvidenceGrade::combine(None, None), None);
    assert_eq!(
        EvidenceGrade::combine(Some(&resolved), None).unwrap().class,
        EvidenceClass::Resolved
    );
}

#[test]
fn slot_key_is_stable() {
    let slot = CapabilitySlot::new("Bonsai2", "nll", "A0_base").with_unit("nat/token");
    assert_eq!(slot.key(), "Bonsai2/nll/A0_base");
    assert_eq!(slot.schema, SCHEMA_SLOT);
}

#[test]
fn entry_round_trips_and_checks_its_version() {
    let entry = LedgerEntry::new(CapabilitySlot::new("m", "nll", "arm"), 7.169342)
        .with_estimate(Estimate::new(Some(0.01), Some(3072)))
        .with_evidence(EvidenceGrade::new(9.5e-7, 0.010312))
        .with_provenance(Provenance::new("m1_anchor.json", "anchors[0]"))
        .with_tag("anchor");
    let text = serde_json::to_string(&entry).unwrap();
    let back: LedgerEntry = serde_json::from_str(&text).unwrap();
    assert_eq!(back, entry);
    assert!(back.check_schema().is_ok());

    let mut wrong = entry;
    wrong.schema = "atlas.ledger_audit/1".into();
    assert!(wrong.check_schema().is_err());
}
