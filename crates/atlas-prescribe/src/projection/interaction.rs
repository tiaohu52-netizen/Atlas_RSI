//! 从 `atlas.fitness_test/1` 提取组合 `ΔΔ`。
//!
//! 只认已注册的臂；原始 `delta_ce` 的符号约定原样保留，不做翻转。

use std::collections::BTreeMap;

use crate::fitness::FitnessMeasurement;
use crate::verdict::registry::OperatorRegistry;

use super::types::MeasuredInteraction;

/// 测量文件里的组合交互；只认已注册臂。
pub(super) fn interactions_from_measurement(
    measurement: &FitnessMeasurement,
    registry: &OperatorRegistry,
) -> Vec<MeasuredInteraction> {
    let mut out = Vec::new();
    for mode in measurement.arm_names() {
        let Ok(resolved) = registry.resolve_arm(&mode) else {
            continue;
        };
        if resolved.components.is_empty() {
            continue;
        }
        let combined = measurement
            .arms
            .get(&mode)
            .and_then(|arm| arm.delta_ce.get("__overall__"))
            .copied();
        let Some(combined) = combined.filter(|value| value.is_finite()) else {
            continue;
        };
        let mut component_effects = BTreeMap::new();
        let mut complete = true;
        for component in &resolved.components {
            let delta = measurement
                .arms
                .get(component)
                .and_then(|arm| arm.delta_ce.get("__overall__"))
                .copied();
            let Some(delta) = delta.filter(|value| value.is_finite()) else {
                complete = false;
                break;
            };
            let id = registry
                .resolve_single(component)
                .map(|spec| spec.id.clone())
                .unwrap_or_else(|| component.clone());
            component_effects.insert(id, delta);
        }
        if !complete {
            continue;
        }
        let additive: f64 = component_effects.values().sum();
        out.push(MeasuredInteraction {
            source: format!("atlas.fitness_test/1:{}:{}", measurement.model, mode),
            components: component_effects.keys().cloned().collect(),
            component_delta_ce: component_effects,
            combined_delta_ce: combined,
            delta_delta: combined - additive,
        });
    }
    out
}

/// 选中集合与实测组合的算子集合完全一致才算匹配。
pub(super) fn matching_interaction(
    selected: &[String],
    interactions: &[MeasuredInteraction],
) -> Option<MeasuredInteraction> {
    interactions
        .iter()
        .find(|item| item.components == selected)
        .cloned()
}
