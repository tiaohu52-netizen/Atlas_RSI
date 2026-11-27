use super::*;

#[test]
fn ssm_energy_lowers_reach_and_is_reported() {
    let mut energy = BTreeMap::new();
    energy.insert("attention-like".to_string(), 60.0);
    energy.insert("ssm-like".to_string(), 40.0);
    energy.insert("lm_head".to_string(), 100.0);
    let targetable = vec!["attention-like".to_string()];
    let (reach, gaps) = reach_from_energy(&energy, &targetable);
    assert!((reach - 0.6).abs() < 1e-12);
    assert_eq!(gaps.get("ssm-like"), Some(&0.4));
    assert!(!gaps.contains_key("lm_head"));
}

#[test]
fn fully_targetable_model_reaches_one() {
    let mut energy = BTreeMap::new();
    energy.insert("attention-like".to_string(), 60.0);
    energy.insert("mlp-like".to_string(), 40.0);
    let targetable = vec!["attention-like".to_string(), "mlp-like".to_string()];
    let (reach, gaps) = reach_from_energy(&energy, &targetable);
    assert_eq!(reach, 1.0);
    assert!(gaps.is_empty());
}
