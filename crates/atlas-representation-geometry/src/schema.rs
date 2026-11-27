//! 表征几何契约的 JSON Schema 生成（`schema` feature 打开时编译）。
//!
//! 两份 kind 都由本 crate 的真实类型生成。与 X6 裁决一致：一份输入端口与一份产物。
//! CKA 是复用为边的 building block，不在这里重新拥有其算子白名单。

use schemars::schema_for;
use serde_json::Value;

use crate::representation_geometry::{Reading, RepresentationGeometryRequest};
use crate::{SCHEMA_REPRESENTATION_GEOMETRY, SCHEMA_REPRESENTATION_GEOMETRY_REQUEST};

/// 可导出的表征几何契约 kind。
pub const SCHEMA_KINDS: [&str; 2] = ["representation_geometry_request", "representation_geometry"];

/// kind ↔ schema id 对照表。
pub const SCHEMA_IDS: [(&str, &str); 2] = [
    ("representation_geometry_request", SCHEMA_REPRESENTATION_GEOMETRY_REQUEST),
    ("representation_geometry", SCHEMA_REPRESENTATION_GEOMETRY),
];

/// 由 schema id 反查 kind。
pub fn kind_of_schema(schema: &str) -> Option<&'static str> {
    SCHEMA_IDS
        .iter()
        .find(|(_, id)| *id == schema)
        .map(|(kind, _)| *kind)
}

/// 生成 schema；未知 kind 返回 `None`。
pub fn schema_of(kind: &str) -> Option<Value> {
    let schema = match kind {
        "representation_geometry_request" => schema_for!(RepresentationGeometryRequest),
        "representation_geometry" => schema_for!(Reading),
        _ => return None,
    };
    Some(
        serde_json::to_value(schema)
            .expect("representation geometry schema is JSON serializable"),
    )
}

/// 落盘文件名。
pub fn file_name(kind: &str) -> String {
    format!("atlas.{kind}.schema.json")
}

#[cfg(test)]
mod tests;
