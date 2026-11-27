use super::*;
use serde_json::json;

fn model(identity: Map<String, Value>) -> ModelObject {
    ModelObject {
        schema: SCHEMA_MODEL.to_string(),
        id: "m".to_string(),
        identity,
        provenance: ObjectProvenance::default(),
        visibility: Visibility::White,
        meta: Map::new(),
    }
}

#[test]
fn schema_id_is_the_kind() {
    let object = ModelObject {
        schema: SCHEMA_CORPUS.to_string(),
        id: "m".to_string(),
        identity: Map::new(),
        provenance: ObjectProvenance::default(),
        visibility: Visibility::White,
        meta: Map::new(),
    };
    assert!(object
        .violations()
        .iter()
        .any(|item| item.contains("atlas.model/1")));
    assert_eq!(ModelObject::KIND, ObjectKind::Model);
    assert_eq!(ConditionObject::SCHEMA_ID, SCHEMA_CONDITION);
}

#[test]
fn quantity_facets_are_envelopes() {
    let mut identity = Map::new();
    identity.insert("n_params".to_string(), json!({"value": 7, "unit": "count"}));
    identity.insert("layers".to_string(), json!({"value": 12}));
    let violations = model(identity).violations();
    assert_eq!(violations.len(), 1);
    assert!(violations[0].contains("identity.layers"));
}

#[test]
fn declarations_convert_to_coordinates() {
    let mut identity = Map::new();
    identity.insert("architecture".to_string(), json!("gpt2"));
    let object = model(identity).to_object();
    assert_eq!(object.kind, ObjectKind::Model);
    assert_eq!(object.identity["architecture"], json!("gpt2"));
}

#[test]
fn empty_facet_names_are_rejected() {
    let mut identity = Map::new();
    identity.insert(String::new(), json!(1));
    assert!(model(identity)
        .violations()
        .iter()
        .any(|item| item.contains("空 facet 名")));
}
