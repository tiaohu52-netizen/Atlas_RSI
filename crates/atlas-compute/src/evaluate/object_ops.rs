//! `atlas.object.facet` / `atlas.object.has`：只读 L0 对象**声明的** facet。
//!
//! 对象是坐标，不是值；结构查询必须显式、可门控：
//!
//! - white / grey：可以读声明；
//! - black：拒绝结构查询，只留行为等价路径（`needs_backend`）；
//! - 可见度未声明 / 未知名字：`missing`，不假设可读；
//! - facet 缺失：`missing`，不补默认值；
//! - `params.path` 指向声明内部的真实位置，越界是错误而不是空值。
//!
//! 数量型 facet 用 `{value, unit}` 信封声明；信封单位必须与端口单位完全相等，
//! 否则拒绝建值。裸值（数组 / 字符串 / 对象）按端口声明的单位解释——声明方
//! 没给单位时，Atlas 不替它发明一个换算。

use atlas_core::Unit;
use serde_json::{json, Value};

use super::{error, missing, needs_backend, Env, Failure};
use crate::contract::{ComputationNode, NodePort};
use crate::identity::{ComputationObject, Visibility};

/// 读一个 facet（可带嵌套路径）。
pub(super) fn facet(node: &ComputationNode, env: &Env<'_>) -> Result<(Value, Unit), Failure> {
    let port = single_port(node)?;
    let object = object_operand(node, env)?;
    let name = facet_name(node)?;
    let raw = object
        .facet(name)
        .ok_or_else(|| missing_facet(&object.id, name))?;
    let value = match node.params.get("path") {
        None | Some(Value::Null) => raw.clone(),
        Some(path) => navigate(raw, path).ok_or_else(|| {
            error(format!(
                "对象 `{}` 的 facet `{name}` 没有路径 {}；不越界补空值",
                object.id,
                path_summary(path)
            ))
        })?,
    };
    envelope_value(&object.id, name, value, port)
}

/// 声明里是否有该 facet。
pub(super) fn has(node: &ComputationNode, env: &Env<'_>) -> Result<(Value, Unit), Failure> {
    let port = single_port(node)?;
    let object = object_operand(node, env)?;
    let name = facet_name(node)?;
    if port.identity.unit != Unit::Boolean {
        return Err(error(format!(
            "`atlas.object.has` 的输出单位必须是 boolean，端口 `{}` 声明的是 `{}`",
            port.name,
            port.identity.unit.as_str()
        )));
    }
    if node.params.get("path").is_some() {
        return Err(error(
            "`atlas.object.has` 只回答 facet 是否存在；嵌套路径请用 `atlas.object.facet` + \
             消费方判断",
        ));
    }
    Ok((json!(object.facet(name).is_some()), Unit::Boolean))
}

/// 解析对象操作数：`arg.object` 或 `arg.input` → `input.object`。
///
/// 两类来源都落到同一个对象坐标；input 形式让查询层能把对象引用纳入
/// free / domain 绑定（P6 的对象条件查询）。
fn object_operand<'a>(
    node: &ComputationNode,
    env: &Env<'a>,
) -> Result<&'a ComputationObject, Failure> {
    if node.args.len() != 1 {
        return Err(error(format!(
            "`{}` 需要恰好一个对象操作数，收到 {} 个",
            node.op,
            node.args.len()
        )));
    }
    let arg = &node.args[0];
    let id = if let Some(id) = arg.object.as_deref() {
        id
    } else if let Some(input_id) = arg.input.as_deref() {
        let input = env
            .inputs
            .get(input_id)
            .ok_or_else(|| error(format!("输入 `{input_id}` 不存在（校验应已拦住）")))?;
        input.object.as_deref().ok_or_else(|| {
            error(format!(
                "输入 `{input_id}` 没有 object；`{}` 只读 L0 对象声明",
                node.op
            ))
        })?
    } else {
        return Err(error(format!(
            "`{}` 的操作数必须引用 object 或 input.object；节点输出不是对象坐标",
            node.op
        )));
    };
    let object = env
        .object(id)
        .ok_or_else(|| error(format!("对象 `{id}` 不存在（校验应已拦住）")))?;
    gate(object)?;
    Ok(object)
}

/// 可见度门控。
fn gate(object: &ComputationObject) -> Result<(), Failure> {
    match &object.visibility {
        Visibility::White | Visibility::Grey => Ok(()),
        Visibility::Black => Err(needs_backend(format!(
            "对象 `{}` 是黑盒；结构 facet 只对 white / grey 开放，黑盒只能做行为等价查询",
            object.id
        ))),
        Visibility::Unknown => Err(missing(format!(
            "对象 `{}` 的可见度未声明；Atlas 不假设可以读结构",
            object.id
        ))),
        Visibility::Other(name) => Err(missing(format!(
            "对象 `{}` 的可见度 `{}` 未识别；结构访问不能按猜测定级",
            object.id,
            name.as_str()
        ))),
    }
}

/// `params.facet`：必填、非空。
fn facet_name(node: &ComputationNode) -> Result<&str, Failure> {
    node.params
        .get("facet")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .ok_or_else(|| {
            error(format!(
                "`{}` 缺 params.facet；结构查询必须指明 facet",
                node.op
            ))
        })
}

fn single_port(node: &ComputationNode) -> Result<&NodePort, Failure> {
    if node.outputs.len() != 1 {
        return Err(error(format!(
            "内部 op `{}` 只产出一个端口，节点 `{}` 声明了 {} 个",
            node.op,
            node.id,
            node.outputs.len()
        )));
    }
    Ok(&node.outputs[0])
}

fn missing_facet(object: &str, facet: &str) -> Failure {
    missing(format!(
        "对象 `{object}` 没有声明 facet `{facet}`；声明缺失不补默认值"
    ))
}

/// 按 `params.path`（字符串键 / 数组下标）走声明内部。
fn navigate(value: &Value, path: &Value) -> Option<Value> {
    let steps = path.as_array()?;
    if steps.is_empty() {
        return Some(value.clone());
    }
    let mut current = value.clone();
    for step in steps {
        current = match step {
            Value::String(key) => current.get(key)?.clone(),
            Value::Number(number) => current.get(number.as_u64()? as usize)?.clone(),
            _ => return None,
        };
    }
    Some(current)
}

fn path_summary(path: &Value) -> String {
    path.as_array()
        .map(|steps| {
            steps
                .iter()
                .map(|step| match step {
                    Value::String(text) => text.clone(),
                    other => other.to_string(),
                })
                .collect::<Vec<_>>()
                .join(" / ")
        })
        .unwrap_or_else(|| path.to_string())
}

/// `{value, unit}` 信封：成对出现，单位必须等于端口单位。
fn envelope_value(
    object: &str,
    name: &str,
    value: Value,
    port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    let Some(map) = value.as_object() else {
        return Ok((value, port.identity.unit.clone()));
    };
    let has_value = map.contains_key("value");
    let has_unit = map.contains_key("unit");
    if !has_value && !has_unit {
        // 结构化 facet（架构、模块表……）本身不是数量，按端口单位解释。
        return Ok((value, port.identity.unit.clone()));
    }
    if !has_value || !has_unit {
        return Err(error(format!(
            "对象 `{object}` 的 facet `{name}` 只声明了 value / unit 之一；数量型 facet 必须成对"
        )));
    }
    let declared = map
        .get("unit")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|unit| !unit.is_empty())
        .ok_or_else(|| {
            error(format!(
                "对象 `{object}` 的 facet `{name}` 的 unit 不是非空字符串"
            ))
        })?;
    let declared = Unit::from_name(declared);
    if declared != port.identity.unit {
        return Err(error(format!(
            "对象 `{object}` 的 facet `{name}` 单位是 `{}`，端口 `{}` 声明的是 `{}`；\
             声明单位是类型，不做隐式换算",
            declared.as_str(),
            port.name,
            port.identity.unit.as_str()
        )));
    }
    let value = map
        .get("value")
        .cloned()
        .ok_or_else(|| error(format!("对象 `{object}` 的 facet `{name}` 缺 value")))?;
    Ok((value, declared))
}
