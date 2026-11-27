//! 离线端口 / 访问面检查（不执行模型也能算出的部分）。

use serde_json::Value;
use std::collections::BTreeMap;

use super::types::*;

/// 状态字符串是否可用（LP1 的 `available` 与 capability 的 `ready` / `ok` 都算）。
pub fn is_usable_status(status: &str) -> bool {
    status == "available" || status == "ready" || status == "ok"
}

/// 边界 status 归一化：LP1 的 `available` → capability 的 `ready`。
///
/// 这是 LP1 词表与 `atlas-capability` 词表的**唯一**翻译点；其它值原样透传
/// （`unavailable` / `undetermined` 保持不可用语义，不被静默升级）。
pub fn normalize_status(status: &str) -> String {
    match status {
        "available" => "ready".into(),
        other => other.into(),
    }
}

/// 按层级名或面名查访问面声明。
pub fn find_surface<'a>(
    contract: &'a BehaviorContract,
    level: &str,
) -> Option<&'a AccessSurfaceDecl> {
    contract
        .access
        .surfaces
        .iter()
        .find(|surface| surface.level.as_deref() == Some(level) || surface.surface == level)
}

/// 递归计算 JSON 值的形状。
fn value_shape(value: &Value) -> Vec<i64> {
    match value {
        Value::Array(items) => {
            if items.is_empty() {
                vec![0]
            } else {
                let mut shape = vec![items.len() as i64];
                shape.extend(value_shape(&items[0]));
                shape
            }
        }
        _ => Vec::new(),
    }
}

/// 形状兼容：rank 必须一致，固定维必须相等；命名轴 / `*` / `?` 绑定任意维。
pub fn shape_compatible(value: &Value, port: &Port) -> Result<(), String> {
    let actual = value_shape(value);
    if actual.len() != port.shape.len() {
        return Err(format!(
            "rank {} != declared {}",
            actual.len(),
            port.shape.len()
        ));
    }
    for (index, (dim, axis)) in actual.iter().zip(port.shape.iter()).enumerate() {
        if let ShapeAxis::Fixed(fixed) = axis {
            if *fixed != *dim {
                return Err(format!("axis {}: {} != fixed {}", index, dim, fixed));
            }
        }
    }
    Ok(())
}

/// 消费边兼容：unit 严格相等（ATLAS §4，无隐式换算），dtype / rank 兼容。
/// reject 是正确输出，不是失败。
pub fn can_connect(out_port: &Port, in_port: &Port) -> Result<(), String> {
    if out_port.unit != in_port.unit {
        return Err(format!(
            "unit mismatch: {} != {} (no implicit conversion)",
            out_port.unit, in_port.unit
        ));
    }
    if out_port.dtype != "opaque"
        && out_port.dtype != "any"
        && in_port.dtype != "opaque"
        && in_port.dtype != "any"
        && out_port.dtype != in_port.dtype
    {
        return Err(format!(
            "dtype mismatch: {} != {}",
            out_port.dtype, in_port.dtype
        ));
    }
    if out_port.shape.len() != in_port.shape.len() {
        return Err("rank mismatch".into());
    }
    Ok(())
}

/// 离线端口检查：探针绑定 vs 声明端口形状、output→input 边的 unit/dtype/rank。
///
/// 这是 `needs_backend` 里 `computed` 字段的内容：不执行模型也能算出的部分。
pub fn offline_port_checks(contract: &BehaviorContract) -> Vec<String> {
    let mut issues = Vec::new();
    let ports: BTreeMap<&str, &Port> = contract
        .ports
        .iter()
        .map(|port| (port.name.as_str(), port))
        .collect();
    for probe in &contract.probes {
        for (name, value) in &probe.bindings {
            match ports.get(name.as_str()) {
                Some(port) => {
                    if let Err(reason) = shape_compatible(value, port) {
                        issues.push(format!("probe {} binding {}: {}", probe.name, name, reason));
                    }
                }
                None => issues.push(format!(
                    "probe {} binding {}: no declared port",
                    probe.name, name
                )),
            }
        }
    }
    let inputs: Vec<&Port> = contract
        .ports
        .iter()
        .filter(|port| port.direction == "input")
        .collect();
    let outputs: Vec<&Port> = contract
        .ports
        .iter()
        .filter(|port| port.direction == "output")
        .collect();
    for out in &outputs {
        for input in &inputs {
            if let Err(reason) = can_connect(out, input) {
                issues.push(format!("edge {}->{}: {}", out.name, input.name, reason));
            }
        }
    }
    issues
}
