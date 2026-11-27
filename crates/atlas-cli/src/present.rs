//! 统一呈现层：把任意 bundle 渲染成「单位 / 形状 / n / 估计器 / 口径 + 人话卡片」。
//!
//! 消费入口（`atlas consume`）与快照终端（`atlas report`）共用同一呈现器：
//! 一份卡片逻辑，两个调用方，不立第二份。只渲染产物已有字段，不重算、不补缺失值
//! （缺字段照实显示 `-` / `n/a`）。呈现不是计算，CLI 仍只消费组件 / worker 生产的数据。

use serde_json::Value;

/// 人话卡片：优先用产物自带的 plain，其次 meaning，都没有就按 key 说一句。
pub(crate) fn plain_of(meta: &Value, key: &str, unit: &str) -> String {
    for field in ["plain", "meaning"] {
        if let Some(text) = meta.get(field).and_then(|v| v.as_str()) {
            if !text.trim().is_empty() {
                return text.to_string();
            }
        }
    }
    format!("{key}（单位 {unit}）")
}

/// 单个 bundle 的量行 + 人话卡片。`bundle` 即协议 sidecar 形状（unit / value / caliber / meta）。
pub(crate) fn bundle_card(key: &str, bundle: &Value) -> String {
    let unit = bundle.get("unit").and_then(|v| v.as_str()).unwrap_or("-");
    let shape = bundle
        .get("value")
        .and_then(|v| v.get("shape"))
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string());
    let caliber = bundle.get("caliber").cloned().unwrap_or(Value::Null);
    let n = caliber
        .get("n")
        .map(|v| v.to_string())
        .unwrap_or_else(|| "-".to_string());
    let estimator = caliber
        .get("estimator")
        .and_then(|v| v.as_str())
        .unwrap_or("-");
    let scope = caliber
        .get("scope")
        .and_then(|v| v.as_str())
        .unwrap_or("n/a");
    let meta = bundle.get("meta").cloned().unwrap_or(Value::Null);
    format!(
        "  {:<34} 单位={:<10} 形状={:<12} n={:<6} 估计器={} 口径={}\n      ┗ {}",
        key,
        unit,
        shape,
        n,
        estimator,
        scope,
        plain_of(&meta, key, unit)
    )
}

/// 人类模式的统一呈现：逐条消费结果，bundle 行渲染卡片，其余产物原样标注回显。
/// `values` 是 `consume_value` 的包裹（consumer / source / protocol_version / result）。
/// 机器消费走 `--json`（纯标注包裹），不经这里。
pub(crate) fn present_consumed(values: &[Value]) {
    for wrap in values {
        let source = wrap
            .get("source")
            .and_then(|v| v.as_str())
            .unwrap_or("component");
        let version = wrap
            .get("protocol_version")
            .and_then(|v| v.as_str())
            .unwrap_or("-");
        let result = wrap.get("result").cloned().unwrap_or(Value::Null);
        match result.get("bundle").filter(|b| b.is_object()) {
            Some(bundle) => {
                let key = bundle
                    .get("key")
                    .and_then(|v| v.as_str())
                    .unwrap_or("(unnamed)");
                println!("[{source} · protocol v{version}]");
                println!("{}", bundle_card(key, bundle));
            }
            None => println!("{}", serde_json::to_string_pretty(wrap).unwrap_or_default()),
        }
    }
}

#[cfg(test)]
mod tests;