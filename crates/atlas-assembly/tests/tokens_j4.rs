use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn direct(schema: &str, value: Value) -> TypedValue { TypedValue { schema: schema.into(), value } }

#[test]
fn tokenizer_census_is_catalog_callable_and_preserves_missing_sections() {
    let request = json!({
        "vocab": [{"id":0,"token":"a"},{"id":2,"token":"b"}],
        "merges": [{"left":"a","right":"b","result":"ab"}],
        "added_tokens": [],
        "byte_alphabet": null
    });
    let inputs = BTreeMap::from([("request".into(), direct(atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_CENSUS_INPUT, request))]);
    let result = Catalog::discover().invoke("tokenizer.artifact_census", &inputs);
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_tokens::SCHEMA_TOKENIZER_ARTIFACT_CENSUS);
    assert_eq!(output.value["vocab"]["id_holes"], json!([1]));
    assert_eq!(output.value["byte_alphabet"], Value::Null);
}
