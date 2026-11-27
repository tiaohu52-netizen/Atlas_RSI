use super::*;

fn s(band: Band, n: usize) -> Reliability {
    Reliability {
        kind: ReliabilityType::S,
        radius: None,
        n: Some(n),
        band: Some(band),
        cond_g: None,
    }
}

#[test]
fn weakest_type_wins() {
    let a = Reliability::exact();
    let b = s(Band { lo: -1.0, hi: 1.0 }, 2);
    let combined = a.combine(&b).unwrap();
    assert_eq!(combined.kind, ReliabilityType::S);
}

#[test]
fn radius_takes_intersection() {
    let a = Reliability {
        kind: ReliabilityType::B,
        radius: Some(0.5),
        n: None,
        band: None,
        cond_g: None,
    };
    let b = Reliability {
        kind: ReliabilityType::B,
        radius: Some(0.2),
        n: None,
        band: None,
        cond_g: None,
    };
    let combined = a.combine(&b).unwrap();
    assert_eq!(combined.radius, Some(0.2));
}

#[test]
fn variance_adds_for_s() {
    let a = s(Band { lo: 0.0, hi: 2.0 }, 10);
    let b = s(Band { lo: 2.0, hi: 6.0 }, 30);
    let combined = a.combine(&b).unwrap();
    let band = combined.band.unwrap();
    let expected_center = (1.0 * 10.0 + 4.0 * 30.0) / 40.0;
    let expected_half = (1.0f64 + 4.0).sqrt();
    assert!((band.center() - expected_center).abs() < 1e-12);
    assert!((band.half_width() - expected_half).abs() < 1e-12);
    assert_eq!(combined.n, Some(40));
}

#[test]
fn beyond_radius_becomes_p() {
    let b = Reliability {
        kind: ReliabilityType::B,
        radius: Some(0.1),
        n: None,
        band: None,
        cond_g: None,
    };
    assert_eq!(
        b.clone().enforce_radius(0.05).unwrap().kind,
        ReliabilityType::B
    );
    assert_eq!(b.enforce_radius(0.2).unwrap().kind, ReliabilityType::P);
}

#[test]
fn cross_model_transfer_downgrades_e_only() {
    assert_eq!(Reliability::exact().cross_model().kind, ReliabilityType::P);
    let b = Reliability {
        kind: ReliabilityType::B,
        radius: Some(0.1),
        n: None,
        band: None,
        cond_g: None,
    };
    assert_eq!(b.cross_model().kind, ReliabilityType::B);
}

#[test]
fn admission_rules() {
    let e = Reliability::exact();
    assert_eq!(admit(&e, Some(0.3), Some(0.0)), AllowedUse::Decision);
    let b = Reliability {
        kind: ReliabilityType::B,
        radius: Some(0.5),
        n: None,
        band: None,
        cond_g: None,
    };
    assert_eq!(admit(&b, Some(0.3), Some(0.0)), AllowedUse::Decision);
    assert_eq!(admit(&b, Some(0.6), Some(0.0)), AllowedUse::ReportOnly);
    assert_eq!(admit(&b, None, Some(0.0)), AllowedUse::ReportOnly);
    // 距离按 |statistic - threshold| 算，不是统计量本身的绝对值。
    assert_eq!(admit(&b, Some(1.4), Some(1.0)), AllowedUse::Decision);
    assert_eq!(admit(&b, Some(0.4), Some(1.0)), AllowedUse::ReportOnly);
    let s_clear = s(Band { lo: 0.2, hi: 0.8 }, 5);
    assert_eq!(admit(&s_clear, Some(0.5), Some(0.0)), AllowedUse::Decision);
    let s_cross = s(Band { lo: -0.2, hi: 0.8 }, 5);
    assert_eq!(
        admit(&s_cross, Some(0.5), Some(0.0)),
        AllowedUse::Exploration
    );
    let u = Reliability {
        kind: ReliabilityType::U,
        radius: None,
        n: None,
        band: Some(Band { lo: 2.0, hi: 4.0 }),
        cond_g: None,
    };
    assert_eq!(admit(&u, Some(3.0), Some(0.0)), AllowedUse::Exploration);
}

#[test]
fn l3_without_evidence_is_p() {
    let rel = evidence_guard(Level::L3, Reliability::exact(), &[]);
    assert_eq!(rel.kind, ReliabilityType::P);
    let rel = evidence_guard(
        Level::L3,
        Reliability::exact(),
        &["atlas.role:doc-1".to_string()],
    );
    assert_eq!(rel.kind, ReliabilityType::E);
}

#[test]
fn b_without_radius_is_rejected() {
    let b = Reliability {
        kind: ReliabilityType::B,
        radius: None,
        n: None,
        band: None,
        cond_g: None,
    };
    assert!(b.validate().is_err());
}
