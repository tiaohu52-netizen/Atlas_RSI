//! `unit.evaluate`: evaluate one declared observation functional over measured
//! signals. This module never executes a model.
//!
//! Estimators are **formula data, not Rust branches**: `observation_fn.estimator`
//! is an open name resolved against the shipped formula library as
//! `estimator_<name>`, declared in `crates/atlas-formula/formulas/estimator.atlas`.
//! Adding an estimator is adding one formula line there; this file never lists
//! estimator names and never hand-writes their math.

use std::collections::BTreeMap;

use atlas_core::Unit;
use atlas_formula::{library, ArgType, Library, Value as FormulaValue};
use atlas_space::SCHEMA_UNIT;
use serde_json::{Map, Value};

use super::{
    unit_identity, ObservationFn, ResultFrame, UnitEvaluateRequest, UnitResponse, UnitResult,
    UnitSignal, SCHEMA_UNIT_EVALUATE_REQUEST,
};

/// 名字→公式的解析约定（唯一登记处是 `formulas/estimator.atlas`）：
/// estimator `<名字>` 就是公式 `estimator_<名字>`，签名 `(x: u[]) -> u`。
fn estimator_formula_name(estimator: &str) -> String {
    format!("estimator_{estimator}")
}

/// 一个可用的估计量：公式存在、在声明单位下实例化成立、归约回元素单位并给出标量。
///
/// 单位与类型全部来自公式实例化（`return_unit`），这里没有算子清单。
/// 返回 `Err(原因)` 表示这次求值在 Atlas 侧就成立不起来，调用点延后判定。
fn resolve_estimator<'a>(
    lib: &'a Library,
    estimator: &str,
    unit: &Unit,
) -> Result<&'a atlas_formula::Compiled, String> {
    let formula_name = estimator_formula_name(estimator);
    let compiled = lib.get(&formula_name).ok_or_else(|| format!(
        "estimator `{estimator}` 在工程公式库里解析不到公式 `{formula_name}`；这是 Atlas 的公式数据缺口——在 crates/atlas-formula/formulas/estimator.atlas 加一行 `formula {formula_name}<u>(x: u[]) -> u = …` 即可闭合，不是后端缺失，也不在这里给默认聚合"
    ))?;
    if compiled.signature.params.len() != 1 || compiled.signature.params[0].rank != atlas_formula::Rank::Vector {
        let params: Vec<String> = compiled
            .signature
            .params
            .iter()
            .map(atlas_formula::ast::Ty::label)
            .collect();
        return Err(format!(
            "估计量公式 `{formula_name}` 的签名不是单个数组参数（{}）；估计量必须是 `(x: u[]) -> u` 形态的归约",
            params.join(", ")
        ));
    }
    if compiled.signature.ret.rank != atlas_formula::Rank::Scalar {
        return Err(format!(
            "估计量公式 `{formula_name}` 返回数组（{}）；聚合必须给出标量读数",
            compiled.signature.ret.label()
        ));
    }
    let return_unit = lib
        .return_unit(&formula_name, &[ArgType { unit: unit.clone(), array: true }])
        .ok_or_else(|| format!("`{formula_name}` 在工程公式库里没有定义"))?
        .map_err(|err| format!("估计量公式 `{formula_name}` 在单位 `{}` 下类型不成立：{err}", unit.as_str()))?;
    if !atlas_formula::equivalent_units(&return_unit, unit) {
        return Err(format!(
            "估计量公式 `{formula_name}` 在单位 `{}` 上归约到 `{}`；声明单位与公式类型不一致，不静默换算",
            unit.as_str(),
            return_unit.as_str()
        ));
    }
    Ok(compiled)
}

/// 用解析到的公式聚合信号值；数学完全来自公式数据，通用求值器执行。
fn evaluate_estimator(
    lib: &Library,
    estimator: &str,
    values: Vec<f64>,
) -> Result<f64, String> {
    let formula_name = estimator_formula_name(estimator);
    match lib
        .eval(&formula_name, &[FormulaValue::Vector(values)])
        .ok_or_else(|| format!("`{formula_name}` 在求值时已不在工程公式库里"))?
    {
        Ok(FormulaValue::Scalar(value)) => Ok(value),
        Ok(FormulaValue::Vector(_) | FormulaValue::Matrix { .. } | FormulaValue::Tensor(_)) => Err(format!(
            "估计量公式 `{formula_name}` 返回了数组；聚合必须给出标量读数"
        )),
        Err(error) => Err(error.to_string()),
    }
}

struct SignalAudit {
    missing: Vec<String>,
    unit_mismatch: Vec<String>,
    estimator_mismatch: Vec<String>,
    non_finite: Vec<String>,
}

fn audit_signals(
    signals: &BTreeMap<String, UnitSignal>,
    region: &[String],
    observation: &ObservationFn,
) -> SignalAudit {
    let mut audit = SignalAudit {
        missing: Vec::new(),
        unit_mismatch: Vec::new(),
        estimator_mismatch: Vec::new(),
        non_finite: Vec::new(),
    };
    for id in region {
        let Some(signal) = signals.get(id) else {
            audit.missing.push(id.clone());
            continue;
        };
        if signal.unit != observation.unit {
            audit.unit_mismatch.push(format!(
                "`{id}`: signal unit `{}` != declared `{}`",
                signal.unit.as_str(),
                observation.unit.as_str()
            ));
        }
        if signal.estimator != observation.estimator {
            audit.estimator_mismatch.push(format!(
                "`{id}`: signal estimator `{}` != declared `{}`",
                signal.estimator, observation.estimator
            ));
        }
        if !signal.value.is_finite() {
            audit.non_finite.push(id.clone());
        }
    }
    audit
}

fn values(signals: &BTreeMap<String, UnitSignal>, region: &[String]) -> Vec<f64> {
    region
        .iter()
        .filter_map(|id| signals.get(id).map(|signal| signal.value))
        .collect()
}

fn signal_provenance(signals: &BTreeMap<String, UnitSignal>, region: &[String]) -> Value {
    let mut out = Map::new();
    for id in region {
        if let Some(signal) = signals.get(id) {
            out.insert(id.clone(), Value::Object(signal.provenance.clone()));
        }
    }
    Value::Object(out)
}

/// Evaluate one unit. A missing signal or baseline keeps the result `partial`;
/// a unit/estimator mismatch keeps it `undetermined`; an estimator name that
/// resolves to no formula in the shipped library keeps it `undetermined`
/// (公式数据缺口，由后续一行公式闭合), never `error`, never `ok`; an
/// undeclared bypass keeps it `undetermined`, never `ok`.
pub fn evaluate_unit(request: &UnitEvaluateRequest) -> UnitResult {
    let identity = unit_identity(&request.unit, &request.observation_fn);
    let mut provenance = Map::new();
    provenance.insert("unit".into(), Value::String(request.unit.id.clone()));
    provenance.insert(
        "observation_quantity".into(),
        Value::String(request.observation_fn.quantity.clone()),
    );
    provenance.insert(
        "observation_unit".into(),
        Value::String(request.observation_fn.unit.as_str().to_string()),
    );
    provenance.insert(
        "estimator".into(),
        Value::String(request.observation_fn.estimator.clone()),
    );
    let frame = ResultFrame {
        unit_id: request.unit.id.clone(),
        identity,
        region: request.unit.region.clone(),
        history_window: request.unit.history_window.clone(),
        bypass_unresolved: request.unit.boundary.bypass_undeclared,
        provenance,
    };
    if request.schema != SCHEMA_UNIT_EVALUATE_REQUEST {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "schema 必须是 {SCHEMA_UNIT_EVALUATE_REQUEST}，实际是 {}",
                request.schema
            )),
        );
    }
    if request.unit.schema != SCHEMA_UNIT {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "unit.schema 必须是 {SCHEMA_UNIT}，实际是 {}",
                request.unit.schema
            )),
        );
    }
    if request.observation_fn.quantity != request.unit.observation_quantity {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "observation_fn.quantity `{}` 与 unit.observation_quantity `{}` 不一致",
                request.observation_fn.quantity, request.unit.observation_quantity
            )),
        );
    }
    if request.observation_fn.unit != request.unit.observation_unit {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "observation_fn.unit `{}` 与 unit.observation_unit `{}` 不一致",
                request.observation_fn.unit.as_str(),
                request.unit.observation_unit.as_str()
            )),
        );
    }
    if request.unit.region.is_empty() {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some("unit.region 为空；没有可测量的区域实体".into()),
        );
    }
    // estimator 是开放名字：解析走公式库（数据），不走 Rust 清单。
    // 解析不到公式 = Atlas 的公式数据缺口。本文件对「既不是契约违规、也不是
    // 测量不足，而是 Atlas 侧声明成立不起来」的情形，既有先例是 `undetermined`
    // （单位/估计量身份不一致、未声明旁路都走这一档）；`needs_backend`
    // 在本模块语义是缺后端测量，不适用于公式缺口。绝不 `error`，绝不 `ok`。
    let lib = library();
    if let Err(why) = resolve_estimator(
        lib,
        &request.observation_fn.estimator,
        &request.observation_fn.unit,
    ) {
        return frame.result("undetermined", None, Vec::new(), Vec::new(), Some(why));
    }

    let current = audit_signals(&request.signals, &request.unit.region, &request.observation_fn);
    if !current.non_finite.is_empty() {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!("signal 含非有限值：{}", current.non_finite.join(", "))),
        );
    }
    if !current.unit_mismatch.is_empty() || !current.estimator_mismatch.is_empty() {
        let mut gaps = current.unit_mismatch;
        gaps.extend(current.estimator_mismatch);
        return frame.result(
            "undetermined",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "signal 身份与声明不一致，不能静默聚合：{}",
                gaps.join("；")
            )),
        );
    }
    if !current.missing.is_empty() {
        return frame.result(
            "partial",
            None,
            current.missing,
            Vec::new(),
            Some("region 中部分实体没有当前 signal；不补 0".into()),
        );
    }
    let Some(baseline) = &request.baseline else {
        return frame.result(
            "partial",
            None,
            Vec::new(),
            Vec::new(),
            Some("缺 baseline；response 不能凭空计算".into()),
        );
    };
    let base = audit_signals(baseline, &request.unit.region, &request.observation_fn);
    if !base.non_finite.is_empty() {
        return frame.result(
            "error",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!("baseline 含非有限值：{}", base.non_finite.join(", "))),
        );
    }
    if !base.unit_mismatch.is_empty() || !base.estimator_mismatch.is_empty() {
        let mut gaps = base.unit_mismatch;
        gaps.extend(base.estimator_mismatch);
        return frame.result(
            "undetermined",
            None,
            Vec::new(),
            Vec::new(),
            Some(format!(
                "baseline 身份与声明不一致，不能静默聚合：{}",
                gaps.join("；")
            )),
        );
    }
    if !base.missing.is_empty() {
        return frame.result(
            "partial",
            None,
            Vec::new(),
            base.missing,
            Some("baseline 缺 region 实体；不补 0".into()),
        );
    }

    let current_value = match evaluate_estimator(
        lib,
        &request.observation_fn.estimator,
        values(&request.signals, &request.unit.region),
    ) {
        Ok(value) => value,
        Err(why) => {
            return frame.result(
                "error",
                None,
                Vec::new(),
                Vec::new(),
                Some(format!("当前 signal 无法聚合：{why}")),
            )
        }
    };
    let baseline_value = match evaluate_estimator(
        lib,
        &request.observation_fn.estimator,
        values(baseline, &request.unit.region),
    ) {
        Ok(value) => value,
        Err(why) => {
            return frame.result(
                "error",
                None,
                Vec::new(),
                Vec::new(),
                Some(format!("baseline signal 无法聚合：{why}")),
            )
        }
    };

    let mut response_provenance = Map::new();
    response_provenance.insert(
        "signals".into(),
        signal_provenance(&request.signals, &request.unit.region),
    );
    response_provenance.insert(
        "baseline".into(),
        signal_provenance(baseline, &request.unit.region),
    );
    response_provenance.insert(
        "n_signals".into(),
        Value::Number(serde_json::Number::from(request.unit.region.len())),
    );
    response_provenance.insert(
        "aggregation".into(),
        Value::String(request.observation_fn.estimator.clone()),
    );
    let response = UnitResponse {
        value: current_value - baseline_value,
        reference: baseline_value,
        uncertainty: None,
        provenance: response_provenance,
    };
    if request.unit.boundary.bypass_undeclared {
        return frame.result(
            "undetermined",
            Some(response),
            Vec::new(),
            Vec::new(),
            Some("unit 声明了未观测旁路；不能把差异报告为 ok".into()),
        );
    }
    frame.result("ok", Some(response), Vec::new(), Vec::new(), None)
}
