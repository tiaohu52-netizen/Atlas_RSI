//! `/1` 计算产物 → `/2` 的迁移。
//!
//! `/2` 把单位升级成值身份（[`crate::identity::ValueIdentity`]）、给节点加级别、
//! 给输出加参照 / 不确定性、给整包加 L0 对象。旧产物没有这些字段，迁移必须
//! **如实补 `unknown`**，不拿默认值冒充测量：
//!
//! - 级别：只从声明表推断；`atlas.add/sub/ratio/share/const` 推 L2，`corpus.*` 等
//!   声明了 `@level=L1` 的推 L1；未声明的 op 推 `unknown`，不按名字猜；
//!   其它未知 op 记 `unknown`（外部执行器才知道它碰了什么）。
//! - 端口身份：从注册该端口的输出回填 pathway / scope / estimator / 引用；
//!   多个输出口径不一致时留空（未声明），不挑一个当真。
//! - 参照 / 不确定性：保留源记录提供的字段。
//!
//! 迁移只读 JSON、不访问模型；失败不猜，原样报错。

use serde_json::{Map, Value};

use crate::contract::{Computation, ComputationResult};
use crate::dispatch::ComputationDispatch;
use crate::identity::{Level, ValueIdentity};
use crate::{
    SCHEMA_COMPUTATION, SCHEMA_COMPUTATION_DISPATCH, SCHEMA_COMPUTATION_RESULT, SCHEMA_QUERY,
};

/// `/1` 的 schema 标识（识别 + 迁移入口）。
pub const LEGACY_KIND_IDS: [(&str, &str); 3] = [
    ("atlas.computation/1", "computation"),
    ("atlas.computation_result/1", "computation_result"),
    ("atlas.computation_dispatch/1", "computation_dispatch"),
];

/// 旧 schema → 产物 kind；新 schema 返回 `None`（由注册表正常解析）。
pub fn legacy_kind(schema: &str) -> Option<&'static str> {
    LEGACY_KIND_IDS
        .iter()
        .find(|(id, _)| *id == schema)
        .map(|(_, kind)| *kind)
}

/// 把任意版本的 computation 家族 JSON 迁到 `/2`。
///
/// 已是 `/2` 时原样返回；不认识的 schema 原样返回（让契约层如实报错）。
pub fn migrate(value: &Value) -> Value {
    let schema = value
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match schema {
        "atlas.computation/1" => migrate_computation_v1(value),
        "atlas.computation_result/1" => with_schema(value, SCHEMA_COMPUTATION_RESULT),
        "atlas.computation_dispatch/1" => {
            let mut migrated = with_schema(value, SCHEMA_COMPUTATION_DISPATCH);
            if let Some(computation) = migrated.get_mut("computation") {
                *computation = migrate(computation);
            }
            migrated
        }
        _ => value.clone(),
    }
}

/// 把任意已注册产物迁到当前契约版本。
///
/// 计算家族走 [`migrate`]；`atlas.query/1` 内嵌的计算包也一并迁移——
/// 查询契约本身没有升版，但内嵌的计算包已经从 `/1` 升到 `/2`。
/// 其它 schema 原样返回，由契约层如实报错。
pub fn migrate_artifact(value: &Value) -> Value {
    let schema = value
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if schema != SCHEMA_QUERY {
        return migrate(value);
    }
    let mut migrated = value.clone();
    if let Some(computation) = migrated
        .as_object_mut()
        .and_then(|root| root.get_mut("computation"))
    {
        *computation = migrate(computation);
    }
    migrated
}

/// 读取一份计算包；`/1` 自动迁移。
pub fn load_computation(value: &Value) -> Result<Computation, String> {
    let migrated = migrate(value);
    serde_json::from_value(migrated).map_err(|err| format!("不是 atlas.computation/2：{err}"))
}

/// 读取一份计算结果；`/1` 自动迁移。
///
/// 读入即自检：schema 不对、输出 id 重复、ok 缺单位这类问题的产物不进比较，
/// 否则一份「身份不明的结果」会被当成可比读数。
pub fn load_result(value: &Value) -> Result<ComputationResult, String> {
    let schema = value
        .get("schema")
        .and_then(Value::as_str)
        .unwrap_or_default();
    if schema != SCHEMA_COMPUTATION_RESULT && legacy_kind(schema) != Some("computation_result") {
        return Err(format!(
            "schema `{schema}` 不是 {SCHEMA_COMPUTATION_RESULT}（/1 会自动迁移）；别的产物不能当结果读"
        ));
    }
    let migrated = migrate(value);
    let result: ComputationResult = serde_json::from_value(migrated)
        .map_err(|err| format!("不是 atlas.computation_result/2：{err}"))?;
    let violations = result.violations();
    if !violations.is_empty() {
        return Err(format!("结果未通过自检：{}", violations.join("；")));
    }
    Ok(result)
}

/// 读取一份派发包；`/1` 自动迁移。
pub fn load_dispatch(value: &Value) -> Result<ComputationDispatch, String> {
    let migrated = migrate(value);
    let dispatch: ComputationDispatch = serde_json::from_value(migrated)
        .map_err(|err| format!("不是 atlas.computation_dispatch/2：{err}"))?;
    let violations = dispatch.violations();
    if !violations.is_empty() {
        return Err(format!("派发未通过自检：{}", violations.join("；")));
    }
    Ok(dispatch)
}

fn with_schema(value: &Value, schema: &str) -> Value {
    let mut cloned = value.clone();
    if let Some(object) = cloned.as_object_mut() {
        object.insert("schema".to_string(), Value::String(schema.to_string()));
    }
    cloned
}

fn migrate_computation_v1(value: &Value) -> Value {
    let mut migrated = with_schema(value, SCHEMA_COMPUTATION);
    let Some(root) = migrated.as_object_mut() else {
        return migrated;
    };
    root.entry("objects".to_string())
        .or_insert_with(|| Value::Array(Vec::new()));
    let outputs = root
        .get("outputs")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if let Some(nodes) = root.get_mut("nodes").and_then(Value::as_array_mut) {
        for node in nodes {
            migrate_node(node, &outputs);
        }
    }
    migrated
}

fn migrate_node(node: &mut Value, outputs: &[Value]) {
    let Some(object) = node.as_object_mut() else {
        return;
    };
    let op = object
        .get("op")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    object
        .entry("level".to_string())
        .or_insert_with(|| Value::String(inferred_level(&op).as_str().to_string()));

    let node_id = object
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    if let Some(ports) = object.get_mut("outputs").and_then(Value::as_array_mut) {
        for port in ports {
            migrate_port(port, &node_id, outputs);
        }
    }
}

fn migrate_port(port: &mut Value, node_id: &str, outputs: &[Value]) {
    let Some(object) = port.as_object_mut() else {
        return;
    };
    let name = object
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_string();
    let unit = object
        .get("unit")
        .cloned()
        .unwrap_or_else(|| Value::String("unknown".to_string()));
    let registered: Vec<&Map<String, Value>> = outputs
        .iter()
        .filter_map(Value::as_object)
        .filter(|output| {
            output.get("node").and_then(Value::as_str) == Some(node_id)
                && output.get("port").and_then(Value::as_str) == Some(name.as_str())
        })
        .collect();
    let identity = identity_from_registrations(&unit, &registered);
    object.remove("unit");
    object.insert("identity".to_string(), identity);
}

fn identity_from_registrations(unit: &Value, outputs: &[&Map<String, Value>]) -> Value {
    let pick = |field: &str| -> Option<Value> {
        let mut values = outputs
            .iter()
            .map(|output| output.get(field).cloned().unwrap_or(Value::Null));
        let first = values.next()?;
        values
            .all(|value| value == first)
            .then_some(first)
            .filter(|value| !value.is_null())
    };
    let estimator = pick("estimator").unwrap_or_else(|| Value::String("unknown".to_string()));
    let scope = pick("scope").unwrap_or_else(|| Value::String("n/a".to_string()));
    let mut identity = Map::new();
    identity.insert("unit".to_string(), unit.clone());
    identity.insert("estimator".to_string(), estimator);
    identity.insert("scope".to_string(), scope);
    identity.insert(
        "pathway".to_string(),
        pick("pathway").unwrap_or_else(|| Value::String(String::new())),
    );
    for field in ["quantity", "model", "corpus", "condition", "variable"] {
        if let Some(value) = pick(field) {
            identity.insert(field.to_string(), value);
        }
    }
    Value::Object(identity)
}

fn inferred_level(op: &str) -> Level {
    crate::op_meta::level(op, atlas_formula::library())
}

/// 迁移后端口身份是否完整（estimator 非 unknown）——给测试与审计用。
pub fn identity_is_declared(identity: &ValueIdentity) -> bool {
    !identity.estimator.trim().is_empty() && identity.estimator != "unknown"
}

#[cfg(test)]
mod tests;
