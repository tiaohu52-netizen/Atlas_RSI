use super::*;

fn rec(id: &str, delta: f64, deltas: &[f64], cost: f64, p: f64) -> Record {
    Record {
        id: id.to_string(),
        delta_loss: delta,
        delta_loss_per_batch: deltas.to_vec(),
        cost_forward: cost,
        p,
    }
}

#[test]
fn bh_matches_reference() {
    let p = [0.01, 0.04, 0.03, 0.005];
    let q = benjamini_hochberg(&p).unwrap();
    let want = [0.02, 0.04, 0.04, 0.02];
    for (a, b) in q.iter().zip(want.iter()) {
        assert!((a - b).abs() < 1e-12, "{:?} != {:?}", q, want);
    }
}

#[test]
fn bh_clips_and_is_monotone() {
    let p = [0.5, 0.9, 0.99];
    let q = benjamini_hochberg(&p).unwrap();
    assert!(q.iter().all(|v| *v >= 0.0 && *v <= 1.0));
    // 排序后 q 非降
    let mut p2 = p.to_vec();
    p2.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let q2 = benjamini_hochberg(&p2).unwrap();
    assert!(q2.windows(2).all(|w| w[0] <= w[1] + 1e-12));
}

#[test]
fn priority_formula_and_consistency() {
    let r = rec("x", 2.0, &[1.0, 1.0, 1.0, 1.0], 4.0, 0.01);
    let pr = priority_of(&r).unwrap();
    assert!((pr.consistency - 1.0).abs() < 1e-15);
    assert!((pr.priority - 0.5).abs() < 1e-15);
    let r2 = rec("y", -1.0, &[-1.0, 1.0, -1.0], 3.0, 0.01);
    let pr2 = priority_of(&r2).unwrap();
    assert!((pr2.consistency - 2.0 / 3.0).abs() < 1e-12);
    assert!((pr2.priority - (2.0 / 3.0) * 1.0 / 3.0).abs() < 1e-12);
}

#[test]
fn zero_delta_consistency_is_zero() {
    assert_eq!(consistency(&[0.0, 0.0]), 0.0);
}

#[test]
fn rejects_bad_cost_and_sorts() {
    let bad = rec("bad", 1.0, &[1.0], 0.0, 0.1);
    assert!(matches!(priority_of(&bad), Err(RoleError::BadCost(_))));
    let input = ImpactInput {
        schema: None,
        records: vec![
            rec("a", 1.0, &[1.0, 1.0], 4.0, 0.2),
            rec("b", 4.0, &[4.0, 4.0], 4.0, 0.01),
        ],
    };
    let out = compute(&input).unwrap();
    assert_eq!(out.schema, SCHEMA_IMPACT);
    assert_eq!(out.n, 2);
    assert_eq!(out.priorities[0].id, "b");
    assert!((out.priorities[0].priority - 1.0).abs() < 1e-15);
}

#[test]
fn q_is_assigned_to_records() {
    let input = ImpactInput {
        schema: None,
        records: vec![
            rec("a", 1.0, &[1.0, 1.0], 4.0, 0.01),
            rec("b", 1.0, &[1.0, 1.0], 4.0, 0.04),
        ],
    };
    let out = compute(&input).unwrap();
    let by_id = |id: &str| out.priorities.iter().find(|p| p.id == id).unwrap();
    assert!((by_id("a").q - 0.02).abs() < 1e-12);
    assert!((by_id("b").q - 0.04).abs() < 1e-12);
}
