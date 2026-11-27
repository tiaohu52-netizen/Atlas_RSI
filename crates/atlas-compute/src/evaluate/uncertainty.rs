use crate::contract::{Computation, ComputationInput, ComputationNode};
use crate::correlation::{combine_variance, CorrelationEntry, CorrelationPolicy};
use crate::identity::Uncertainty;
use atlas_core::Unit;
use serde_json::Value;
use std::collections::BTreeMap;

pub(super) fn propagate_uncertainty(
    node: &ComputationNode,
    computation: &Computation,
    inputs: &BTreeMap<&str, &ComputationInput>,
    values: &BTreeMap<(String, String), (Value, Unit)>,
    propagated: &BTreeMap<(String, String), Option<Uncertainty>>,
    lineage: &BTreeMap<(String, String), BTreeMap<String, f64>>,
    formulas: &atlas_formula::Library,
) -> (Option<Uncertainty>, BTreeMap<String, f64>, Option<String>) {
    // 不确定度来源的 SD 按**输入 id** 建立一份全图索引：下游节点通过 lineage
    // 继承上游来源名，不能只看本节点的直接操作数，否则 `sum(a(x), b(x))` 这类
    // 共享来源的菱形会在父节点处拿不到 SD，被误判成「来源缺失」。
    let mut source_sds: BTreeMap<String, f64> = computation
        .inputs
        .iter()
        .filter_map(|input| match input.uncertainty.as_ref() {
            Some(Uncertainty::Sd { value, .. }) => Some((input.id.clone(), *value)),
            _ => None,
        })
        .collect();
    // 相关性口径只解析一次：`correlation_assumption = independent` 是**显式**独立声明；
    // 否则逐对读 `correlations`，缺对由核报 `MissingPair`，不按 0 处理。
    let extra = computation
        .meta
        .get("caliber")
        .and_then(|caliber| caliber.get("extra"));
    let independent = extra
        .and_then(|extra| extra.get("correlation_assumption"))
        .and_then(Value::as_str)
        == Some("independent");
    let correlations: Vec<CorrelationEntry> = extra
        .and_then(|extra| extra.get("correlations"))
        .and_then(Value::as_array)
        .map(|entries| {
            entries
                .iter()
                .filter_map(|entry| {
                    Some(CorrelationEntry {
                        left: entry.get("left")?.as_str()?.to_string(),
                        right: entry.get("right")?.as_str()?.to_string(),
                        coefficient: entry.get("coefficient")?.as_f64()?,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let policy = if independent {
        CorrelationPolicy::Independent
    } else {
        CorrelationPolicy::Declared(&correlations)
    };
    let mut arg_sources = Vec::new();
    let mut arg_values = Vec::new();
    for arg in &node.args {
        if let Some(id) = arg.input.as_deref() {
            let Some(input) = inputs.get(id) else {
                return (None, BTreeMap::new(), Some(format!("input `{id}` missing")));
            };
            let Some(Uncertainty::Sd { value, unit, .. }) = input.uncertainty.as_ref() else {
                return (None, BTreeMap::new(), Some(format!("input `{id}` has no supported sd uncertainty")));
            };
            if input.unit.as_ref() != Some(unit) {
                return (None, BTreeMap::new(), Some(format!("input `{id}` uncertainty unit does not match value unit")));
            }
            let Some(value_at_input) = input.value.as_ref().and_then(Value::as_f64) else {
                return (None, BTreeMap::new(), Some(format!("input `{id}` has no scalar value for derivative evaluation")));
            };
            source_sds.insert(id.to_string(), *value);
            arg_sources.push(BTreeMap::from([(id.to_string(), 1.0)]));
            arg_values.push(value_at_input);
        } else if let Some(id) = arg.node.as_deref() {
            let actual = if arg.output.is_empty() {
                propagated.keys().find(|(node_id, _)| node_id == id).cloned()
            } else {
                Some((id.to_string(), arg.output.clone()))
            };
            let Some(actual) = actual else {
                return (None, BTreeMap::new(), Some(format!("node `{id}` output is absent")));
            };
            let Some(Some(Uncertainty::Sd { .. })) = propagated.get(&actual) else {
                return (None, lineage.get(&actual).cloned().unwrap_or_default(), Some(format!("node `{id}` uncertainty is unavailable")));
            };
            let Some((value, _)) = values.get(&actual) else {
                return (None, BTreeMap::new(), Some(format!("node `{id}` value unavailable for derivative")));
            };
            arg_sources.push(lineage.get(&actual).cloned().unwrap_or_default());
            let Some(value) = value.as_f64() else {
                return (None, BTreeMap::new(), Some(format!("node `{id}` value is not scalar")));
            };
            arg_values.push(value);
        } else {
            return (None, BTreeMap::new(), Some("object operand has no uncertainty source".to_string()));
        }
    }
    let declaration = formulas.op_decl(&node.op);
    let formula_name = declaration.and_then(|decl| decl.formula.as_deref());
    let Some(formula_name) = formula_name else {
        return (None, BTreeMap::new(), Some(format!("op `{}` has no analytic formula derivative", node.op)));
    };
    let Some(compiled) = formulas.get(formula_name) else {
        return (None, BTreeMap::new(), Some(format!("formula `{formula_name}` is unavailable")));
    };
    // 折叠算子（`@fold`）的每个实参都是操作数，不能套 `binding_plan` 的
    // 「前 N 个形参接实参」：那会把第 N+1 个及以后的操作数静默截掉（变长
    // `atlas.add(x, x, y)` 的 y 曾在不确定度里消失，而值里仍在）。非折叠公式
    // 才按签名绑定，缺的形参从 `node.params` 补。
    let folds = declaration.is_some_and(|decl| decl.fold_formula.is_some());
    if !folds {
        let binding = crate::op_meta::binding_plan(
            &compiled.formula.params.iter().map(|param| param.name.as_str()).collect::<Vec<_>>(),
            node.args.len(),
        );
        let mut bound_values = Vec::with_capacity(binding.len());
        let mut bound_sources = Vec::with_capacity(binding.len());
        for slot in binding {
            match slot {
                crate::op_meta::Slot::Operand(index) => {
                    let Some(value) = arg_values.get(index).copied() else { return (None, BTreeMap::new(), Some("formula operand missing for derivative".to_string())); };
                    bound_values.push(value);
                    bound_sources.push(arg_sources.get(index).cloned().unwrap_or_default());
                }
                crate::op_meta::Slot::Param(name) => {
                    let Some(value) = node.params.get(&name).and_then(Value::as_f64) else { return (None, BTreeMap::new(), Some(format!("formula parameter `{name}` missing for derivative"))); };
                    bound_values.push(value);
                    bound_sources.push(BTreeMap::new());
                }
            }
        }
        arg_values = bound_values;
        arg_sources = bound_sources;
    }
    if arg_values.len() != compiled.formula.params.len() {
        if arg_values.is_empty() {
            return (None, BTreeMap::new(), Some("fold derivative has no operands".to_string()));
        }
        let Some(binary) = declaration.and_then(|decl| decl.fold_formula.as_deref()) else {
            return (None, BTreeMap::new(), Some("formula derivative requires unsupported parameter binding".to_string()));
        };
        let binary_name = binary;
        let Some(binary) = formulas.get(binary_name) else {
            return (None, BTreeMap::new(), Some(format!("fold formula `{binary_name}` unavailable")));
        };
        let mut combined = arg_sources[0].clone();
        let mut accum_value = arg_values[0];
        let mut accum_sources = arg_sources[0].clone();
        for index in 1..arg_values.len() {
            let left = &binary.formula.params[0].name;
            let right = &binary.formula.params[1].name;
            let mut left_env = BTreeMap::new();
            left_env.insert(left.as_str(), atlas_formula::ad::Dual { value: accum_value, deriv: 1.0 });
            left_env.insert(right.as_str(), atlas_formula::ad::Dual { value: arg_values[index], deriv: 0.0 });
            let Ok(left_dual) = atlas_formula::ad::jvp(&binary.formula.body, &left_env, formulas) else {
                return (None, BTreeMap::new(), Some("fold formula derivative unsupported".to_string()));
            };
            let mut right_env = BTreeMap::new();
            right_env.insert(left.as_str(), atlas_formula::ad::Dual { value: accum_value, deriv: 0.0 });
            right_env.insert(right.as_str(), atlas_formula::ad::Dual { value: arg_values[index], deriv: 1.0 });
            let Ok(right_dual) = atlas_formula::ad::jvp(&binary.formula.body, &right_env, formulas) else {
                return (None, BTreeMap::new(), Some("fold formula derivative unsupported".to_string()));
            };
            for (source, derivative) in &accum_sources { *combined.entry(source.clone()).or_insert(0.0) += left_dual.deriv * derivative; }
            for (source, derivative) in &arg_sources[index] { *combined.entry(source.clone()).or_insert(0.0) += right_dual.deriv * derivative; }
            accum_value = left_dual.value;
            accum_sources = combined.clone();
        }

        let has_declared_correlations = !correlations.is_empty();
        // 只有携带实际来源的槽位才算独立输入；公式的口径参数（a / b / …）没有
        // 不确定性来源，不能把它们当成「另一个独立测量」而拒绝传播。
        let contributing: Vec<&BTreeMap<String, f64>> =
            arg_sources.iter().filter(|sources| !sources.is_empty()).collect();
        let unique_sources = contributing
            .iter()
            .flat_map(|sources| sources.keys())
            .collect::<std::collections::BTreeSet<_>>()
            .len();
        let shared_source = unique_sources < contributing.iter().map(|sources| sources.len()).sum::<usize>();
        if contributing.len() > 1 && !shared_source && !independent && !has_declared_correlations {
            return (None, BTreeMap::new(), Some("correlation assumption absent; independent inputs are not presumed".to_string()));
        }
        let variance = match combine_variance(&contributing, &source_sds, policy) {
            Ok(variance) => variance,
            Err(error) => return (None, combined, Some(error.reason())),
        };
        let Some(port) = node.outputs.first() else { return (None, combined, Some("node has no output port".to_string())); };
        let n = node.args.iter().filter_map(|arg| arg.input.as_deref()).filter_map(|id| inputs.get(id)).filter_map(|input| input.uncertainty.as_ref()).filter_map(|uncertainty| match uncertainty { Uncertainty::Sd { n, .. } => Some(*n), _ => None }).min().unwrap_or(1);
        return (Some(Uncertainty::Sd { value: variance.sqrt(), unit: port.identity.unit.clone(), n, method: "first_order_jvp".to_string() }), combined, None);
    }
    let has_declared_correlations = !correlations.is_empty();
    // 同 fold 分支：只有携带实际来源的槽位才算独立输入，口径参数不参与相关性判断。
    let contributing: Vec<&BTreeMap<String, f64>> =
        arg_sources.iter().filter(|sources| !sources.is_empty()).collect();
    let unique_sources = contributing
        .iter()
        .flat_map(|sources| sources.keys())
        .collect::<std::collections::BTreeSet<_>>()
        .len();
    let shared_source = unique_sources < contributing.iter().map(|sources| sources.len()).sum::<usize>();
    if contributing.len() > 1 && !shared_source && !independent && !has_declared_correlations {
        return (None, BTreeMap::new(), Some("correlation assumption absent; independent inputs are not presumed".to_string()));
    }
    let variance = match combine_variance(&contributing, &source_sds, policy) {
        Ok(variance) => variance,
        Err(error) => return (None, BTreeMap::new(), Some(error.reason())),
    };
    let mut combined = BTreeMap::<String, f64>::new();
    for index in 0..arg_values.len() {
        let mut env = BTreeMap::new();
        for (slot, param) in compiled.formula.params.iter().enumerate() {
            let Some(value) = arg_values.get(slot).copied().or_else(|| node.params.get(&param.name).and_then(Value::as_f64)) else {
                return (None, BTreeMap::new(), Some(format!("formula parameter `{}` unavailable for derivative", param.name)));
            };
            env.insert(param.name.as_str(), atlas_formula::ad::Dual { value, deriv: f64::from(slot == index) });
        }
        let Ok(dual) = atlas_formula::ad::jvp(&compiled.formula.body, &env, formulas) else {
            return (None, BTreeMap::new(), Some(format!("formula `{formula_name}` has no supported first-order derivative")));
        };
        for (source, derivative) in &arg_sources[index] { *combined.entry(source.clone()).or_insert(0.0) += dual.deriv * derivative; }
    }
    let Some(port) = node.outputs.first() else { return (None, combined, Some("node has no output port".to_string())); };
    let n = node.args.iter().filter_map(|arg| arg.input.as_deref()).filter_map(|id| inputs.get(id)).filter_map(|input| input.uncertainty.as_ref()).filter_map(|uncertainty| match uncertainty { Uncertainty::Sd { n, .. } => Some(*n), _ => None }).min().unwrap_or(1);
    (Some(Uncertainty::Sd { value: variance.sqrt(), unit: port.identity.unit.clone(), n, method: "first_order_jvp".to_string() }), combined, None)
}

