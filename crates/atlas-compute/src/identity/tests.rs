use std::collections::BTreeMap;

use atlas_core::{Scope, Unit};

use super::*;

fn identity(unit: Unit, estimator: &str, condition: Option<&str>) -> ValueIdentity {
    ValueIdentity {
        quantity: None,
        pathway: "p".to_string(),
        scope: Scope::Train,
        unit,
        estimator: estimator.to_string(),
        model: None,
        corpus: None,
        condition: condition.map(str::to_string),
        variable: None,
        task: None,
        frame: None,
    }
}

#[test]
fn edge_conditions_are_typed() {
    let base = identity(Unit::from_name("nat/token"), "ce", None);
    assert!(base.comparable_with(&base).is_empty());
    assert_eq!(
        base.comparable_with(&identity(Unit::Count, "ce", None)),
        vec!["unit"]
    );
    assert_eq!(
        base.comparable_with(&identity(Unit::from_name("nat/token"), "bits", None)),
        vec!["estimator"]
    );
    assert_eq!(
        base.comparable_with(&identity(Unit::from_name("nat/token"), "ce", Some("c1"))),
        vec!["condition"]
    );
}

#[test]
fn null_band_requires_real_samples() {
    let mut arms = BTreeMap::new();
    arms.insert(
        "lora_null".to_string(),
        NullBandEntry {
            mean: 0.0,
            sd: 0.1,
            n: 0,
            source: "frozen".to_string(),
        },
    );
    let reference = Reference::NullBand {
        arms,
        unit: Unit::from_name("nat/token"),
        source: "multi-seed".to_string(),
    };
    let violations = reference.violations(&Unit::from_name("nat/token"), "o.ref");
    assert!(violations.iter().any(|item| item.contains("n 为 0")));
}

#[test]
fn uncertainty_unit_must_match_the_value() {
    let uncertainty = Uncertainty::Interval {
        low: 1.0,
        high: 0.5,
        unit: Unit::Ratio,
        level: 0.95,
        method: "bootstrap".to_string(),
    };
    let violations = uncertainty.violations(&Unit::from_name("nat/token"), "o.unc");
    assert!(violations.iter().any(|item| item.contains("单位")));
    assert!(violations.iter().any(|item| item.contains("区间无效")));
}
