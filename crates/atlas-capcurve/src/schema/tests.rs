use super::*;

#[test]
fn schema_ids_are_self_consistent() {
    for kind in SCHEMA_KINDS {
        let id = SCHEMA_IDS.iter().find(|(k, _)| *k == kind).unwrap().1;
        assert_eq!(kind_of_schema(id), Some(kind));
        assert!(schema_of(kind).is_some(), "kind {kind} 必须能生成 schema");
        assert!(file_name(kind).starts_with("atlas.capcurve_"));
    }
    assert_eq!(kind_of_schema("atlas.capcurve_points/2"), None);
    assert_eq!(kind_of_schema(SCHEMA_SCALING_INPUT), Some("capcurve_scaling_input"));
    assert_eq!(kind_of_schema(SCHEMA_SCALING_ESTIMATE), Some("capcurve_scaling_estimate"));
    assert!(schema_of("capcurve_scaling_input").is_some());
    assert!(schema_of("capcurve_scaling_estimate").is_some());
}

#[test]
fn default_family_is_isotonic() {
    assert_eq!(CurveFamily::default(), CurveFamily::Isotonic);
}
