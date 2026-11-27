//! K90 接入集成测试：`learning.game_complexity` 走 Catalog → adapter → atlas-game。

use atlas_assembly::{Catalog, ResultStatus, TypedValue};
use serde_json::{json, Value};
use std::collections::BTreeMap;

fn invoke(value: Value) -> atlas_assembly::OperationResult {
    Catalog::discover().invoke(
        "learning.game_complexity",
        &BTreeMap::from([(
            "request".into(),
            TypedValue { schema: atlas_game::SCHEMA_GAME_REQUEST.into(), value },
        )]),
    )
}

#[test]
fn reading_is_reported() {
    let result = invoke(json!({"n": 1, "m": 3, "n_cols": 4}));
    assert_eq!(result.status, ResultStatus::Ready, "{result:#?}");
    let output = result.output.unwrap();
    assert_eq!(output.schema, atlas_game::SCHEMA_GAME);
    assert_eq!(output.value["matrix_size"], 12.0);}

#[test]
fn honest_path_is_undetermined() {
    let result = invoke(json!({"n": 0, "m": 3, "n_cols": 4}));
    assert_eq!(result.status, ResultStatus::Undetermined, "{result:#?}");
}
