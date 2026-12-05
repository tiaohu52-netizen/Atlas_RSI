//! atlas-specimens —— 虚构模型（标本）侧六份产物的契约。
//!
//! 这六份产物由 Python 侧产出（`atlas_runtime/specimens/registry.py` 与
//! `atlas_runtime/specimens/instrument_check.py`），但**契约只在 Rust 声明一次**：
//! 本 crate 的类型 → `atlas schema --all --out schemas` → Python 生成表。
//! Python 侧查 `schema_id(kind)` 取 id，不写 `atlas.x/N` 字面量（PY-7）。
//!
//! 写法纪律见 [`schema`] 模块的文档：键集合已知的对象一律
//! `additionalProperties: false`，比真实产物更松的写法不许。

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod schema;

pub use schema::{
    SCHEMA_FICTIONAL_MODEL_CALIBRATION_STANDARD, SCHEMA_FICTIONAL_MODEL_CATALOGUE,
    SCHEMA_FICTIONAL_MODEL_GATE, SCHEMA_FICTIONAL_MODEL_REGISTRY,
    SCHEMA_FICTIONAL_MODEL_REGISTRY_CHECK, SCHEMA_INSTRUMENT_CERTIFICATE,
};
