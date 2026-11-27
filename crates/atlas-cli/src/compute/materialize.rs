//! Materialize explicitly selected bundle observations as computation inputs.
use std::collections::BTreeMap;
use std::path::Path;

use atlas_compute::Computation;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use super::compare::bundle;
use crate::Fault;

pub(super) fn bundle_inputs(computation: &mut Computation, computation_path: &Path) -> Result<(), Fault> {
    for input in &mut computation.inputs {
        let Some(spec) = input.meta.get("bundle_observation").cloned() else { continue; };
        let spec = spec.as_object().ok_or_else(|| Fault::Usage(format!("输入 `{}` 的 bundle_observation 必须是对象", input.id)))?;
        let path = spec.get("path").and_then(Value::as_str).filter(|s| !s.is_empty())
            .ok_or_else(|| Fault::Usage(format!("输入 `{}` 缺 bundle_observation.path", input.id)))?;
        let module = spec.get("module").and_then(Value::as_str).filter(|s| !s.is_empty())
            .ok_or_else(|| Fault::Usage(format!("输入 `{}` 缺 bundle_observation.module", input.id)))?;
        let resolved = if Path::new(path).is_absolute() { Path::new(path).to_path_buf() }
            else { computation_path.parent().unwrap_or(Path::new(".")).join(path) };
        let bytes = std::fs::read(&resolved).map_err(|e| Fault::Runtime(format!("读取 {} 失败：{e}", resolved.display())))?;
        let fingerprint = format!("sha256:{}", hex::encode(Sha256::digest(&bytes)));
        if let Some(expected) = spec.get("source_sha256") {
            if expected.as_str() != Some(fingerprint.as_str()) {
                return Err(Fault::Runtime(format!("输入 `{}` 的 bundle 内容摘要不匹配", input.id)));
            }
        }
        let source: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Fault::Runtime(format!("{} 不是 JSON：{e}", resolved.display())))?;
        let candidate = source.get("bundle").unwrap_or(&source);
        let select = spec.get("select");
        if let Some(value) = select.filter(|value| !value.is_object()) {
            return Err(Fault::Usage(format!(
                "输入 `{}` 的 bundle_observation.select 必须是 {{轴名: 标签}} 对象，收到 {value}",
                input.id
            )));
        }
        // 两种绑定：`scalar`（默认，取恰好一个元素）与 `tensor`（整份 L1 读数进计算图，
        // 折叠由公式节点做）。选哪一种由调用方声明，Atlas 不按形状猜——猜就会把
        // 「一份 [pos, vocab] 的 logits」当「一个数」。
        let bind = spec.get("bind").and_then(Value::as_str).filter(|text| !text.is_empty())
            .unwrap_or("scalar");
        if !matches!(bind, "scalar" | "tensor") {
            return Err(Fault::Usage(format!(
                "输入 `{}` 的 bundle_observation.bind 只认 scalar 或 tensor，收到 {bind:?}",
                input.id
            )));
        }
        let located = resolved.display().to_string();
        let (number, reading_unit, mut context, model_locator) = match bind {
            "tensor" => {
                if select.is_some() {
                    return Err(Fault::Usage(format!(
                        "输入 `{}` 同时给了 bind=tensor 与 select；整份读数不能再钉位取元素",
                        input.id
                    )));
                }
                let whole = bundle::whole_reading(&located, module, candidate)?;
                (whole.nested, whole.unit, whole.context, whole.model)
            }
            _ => {
                let reading = bundle::operand(&located, module, select, BTreeMap::new(), candidate)?;
                let number = reading.value.ok_or_else(|| Fault::Runtime(format!("输入 `{}` 无读数", input.id)))?;
                let context = reading.measurement_context.unwrap_or_default();
                (json!(number), reading.identity.unit, context, reading.identity.model.clone())
            }
        };
        if let Some(existing) = &input.value {
            if existing != &number {
                return Err(Fault::Usage(format!("输入 `{}` 的 value 与 bundle 读数冲突", input.id)));
            }
        }
        if let Some(unit) = &input.unit {
            if *unit != reading_unit {
                return Err(Fault::Usage(format!("输入 `{}` 的单位与 bundle 冲突", input.id)));
            }
        }
        let witness = match spec.get("model_witness") {
            None => Value::Null,
            Some(Value::String(value)) if !value.trim().is_empty() => json!(value),
            _ => return Err(Fault::Usage(format!("输入 `{}` 的 model_witness 必须是非空字符串", input.id))),
        };
        context.insert("model_witness".into(), witness);
        if let Some(existing) = input.meta.get("measurement_context") {
            if existing != &Value::Object(context.clone()) {
                return Err(Fault::Usage(format!("输入 `{}` 的 measurement_context 与 bundle 冲突", input.id)));
            }
        }
        input.value = Some(number);
        input.unit = Some(reading_unit);
        input.meta.insert("measurement_context".into(), Value::Object(context));
        input.meta.insert("bundle_source".into(), json!({
            "path": resolved.to_string_lossy(), "sha256": fingerprint,
            "module": module, "model_locator": model_locator,
            "bind": bind, "shape": candidate.get("value").and_then(|v| v.get("shape")).cloned().unwrap_or(Value::Null),
            "select": select.cloned().unwrap_or(Value::Null),
            "interpretation": "source bundle and caller-declared model witness; not verified model contents"
        }));
    }
    Ok(())
}
