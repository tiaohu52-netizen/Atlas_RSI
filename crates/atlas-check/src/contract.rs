//! 契约层：按产物版本分派 schema 并校验。

use serde_json::Value;

use crate::report::{CheckEntry, UNVERIFIED_SUFFIX};

// ---------------------------------------------------------------------------
// 第一层：契约层
// ---------------------------------------------------------------------------

/// 契约层：拿 atlas-core 或 atlas-prescribe 生成的 JSON Schema 校验产物。
pub(crate) fn contract_check(kind: &str, artifact: &Value) -> CheckEntry {
    let name = format!("contract:{kind}");

    // schema 只从 Rust 类型取 —— 手写 schema 会和类型漂移，闸门就白设了。
    // 版本分派也在这里：`atlas.bundle/1` 用 /1 契约，不用 /2。
    let schema = match atlas_registry::schema_for_artifact(kind, artifact) {
        Some(schema) => schema,
        None => {
            return unverified(
                name,
                format!("契约层未执行：注册表没有 kind `{kind}` 的 schema；不视为通过"),
            )
        }
    };

    match contract_errors(&schema, artifact) {
        Ok(errors) => CheckEntry {
            name,
            ok: errors.is_empty(),
            details: errors,
        },
        Err(err) => unverified(
            name,
            format!("契约层降级：{err}，未执行 schema 校验（不视为通过）"),
        ),
    }
}

/// 契约层的实际校验：编译 schema 并逐条收集违规。
///
/// **为什么显式钉 Draft7**：schemars 0.8 生成的 schema 带 draft-07 的 `$schema`，
/// 显式指定 draft 可以让行为不随依赖的默认值变化。
#[cfg(feature = "contract")]
fn contract_errors(schema: &Value, instance: &Value) -> Result<Vec<String>, String> {
    let mut options = jsonschema::JSONSchema::options();
    let validator = options
        .with_draft(jsonschema::Draft::Draft7)
        .compile(schema)
        .map_err(|err| err.to_string())?;
    // 结果先落到具名局部量：错误迭代器借用了 validator，
    // 若把它写成 match 表达式里的临时值，它会在 validator 之后才析构（E0597）。
    let outcome = validator.validate(instance);
    match outcome {
        Ok(()) => Ok(Vec::new()),
        Err(errors) => Ok(errors.map(|err| format!("schema 违规：{err}")).collect()),
    }
}

/// 没有 jsonschema 依赖时的契约层：明确降级，不假装通过。
#[cfg(not(feature = "contract"))]
fn contract_errors(_schema: &Value, _instance: &Value) -> Result<Vec<String>, String> {
    Err("本次构建未启用 jsonschema 依赖（cargo feature `contract`）".to_string())
}

/// 降级项：显式告警 + 标为不通过（不崩，也不假装通过）。
fn unverified(name: String, message: String) -> CheckEntry {
    CheckEntry {
        name: format!("{name}{UNVERIFIED_SUFFIX}"),
        ok: false,
        details: vec![message],
    }
}
