//! 四态诚实协议见证：对声明的断言应用 bounded-evidence 协议。

use serde_json::{json, Value};

use super::checks::offline_port_checks;
use super::types::*;
use crate::{SCHEMA_IO_WITNESS, SCHEMA_WITNESS_REPORT, SCHEMA_WITNESS_REQUEST};

fn overall_witness_status(witnesses: &[IoWitness]) -> String {
    if witnesses.is_empty() {
        return "undetermined".into();
    }
    if witnesses.iter().any(|w| w.status == "refuted") {
        return "refuted".into();
    }
    if witnesses.iter().any(|w| w.status == "needs_backend") {
        return "needs_backend".into();
    }
    if witnesses.iter().all(|w| w.status == "supported_on_probes") {
        return "supported_on_probes".into();
    }
    "undetermined".into()
}

fn make_witness(
    name: &str,
    status: &str,
    value: Option<Value>,
    reference: Option<String>,
    detail: &str,
    provenance: Value,
    counterexample: Option<Value>,
    state_linked: bool,
    tolerance: Option<&ExprOrNumber>,
) -> IoWitness {
    let uncertainty = if status == "undetermined" || status == "needs_backend" {
        "undetermined".into()
    } else if let Some(tolerance) = tolerance {
        format!(
            "bounded by tolerance={}",
            serde_json::to_string(tolerance).unwrap_or_else(|_| "?".into())
        )
    } else {
        "unbounded => undetermined".into()
    };
    let provenance = match provenance {
        Value::Object(mut map) => {
            map.insert("detail".into(), Value::String(detail.into()));
            Value::Object(map)
        }
        other => other,
    };
    IoWitness {
        schema: SCHEMA_IO_WITNESS.into(),
        assertion: name.into(),
        status: status.into(),
        value,
        reference,
        uncertainty,
        provenance,
        counterexample,
        quantifier_note: Some(
            "forall claim: finite probes give bounded evidence, never proof".into(),
        ),
        internal_state_equality: if state_linked {
            Some("undetermined".into())
        } else {
            None
        },
        needs_backend: None,
    }
}

fn needs_backend_witness(
    name: &str,
    reference: Option<String>,
    computed: String,
) -> IoWitness {
    IoWitness {
        schema: SCHEMA_IO_WITNESS.into(),
        assertion: name.into(),
        status: "needs_backend".into(),
        value: None,
        reference,
        uncertainty: "undetermined".into(),
        provenance: json!({"adapter": "absent", "evidence_class": "synthetic-only"}),
        counterexample: None,
        quantifier_note: Some(
            "forall claim: finite probes give bounded evidence, never proof".into(),
        ),
        internal_state_equality: None,
        needs_backend: Some(NeedsBackend {
            missing: "I/O probe adapter/backend".into(),
            unlock: "provide adapter to run probes against the model".into(),
            computed,
        }),
    }
}

fn evaluate_assertion(
    contract: &BehaviorContract,
    assertion: &Assertion,
    results: &[ProbeResult],
) -> IoWitness {
    let name = &assertion.name;
    let state_linked = contract
        .state_ops
        .iter()
        .any(|op| op.postcondition.as_deref() == Some(name.as_str()));
    let reference = assertion
        .relation
        .clone()
        .or_else(|| assertion.predicate.clone());
    let provenance = json!({
        "adapter": "declared_probe_results",
        "evidence_class": "synthetic-only",
        "probes": results.iter().map(|r| r.probe.clone()).collect::<Vec<_>>(),
    });
    let is_metamorphic = assertion.relation.is_some() || assertion.transform.is_some();
    if is_metamorphic {
        let tolerance = match assertion.tolerance.as_ref() {
            Some(ExprOrNumber::Number(value)) => *value,
            Some(ExprOrNumber::Expr(expr)) => {
                return make_witness(
                    name,
                    "undetermined",
                    None,
                    reference,
                    &format!(
                        "tolerance is a formula expression `{expr}`; evaluation requires atlas-formula"
                    ),
                    provenance,
                    None,
                    state_linked,
                    assertion.tolerance.as_ref(),
                );
            }
            None => {
                return make_witness(
                    name,
                    "undetermined",
                    None,
                    reference,
                    "no declared tolerance => residual unbounded (not defaulted to 0)",
                    provenance,
                    None,
                    state_linked,
                    None,
                );
            }
        };
        let mut values: Vec<Value> = Vec::new();
        let mut counterexample: Option<Value> = None;
        for result in results {
            if let Some(residual) = result.residual {
                values.push(json!(residual));
                if residual > tolerance && counterexample.is_none() {
                    counterexample = Some(json!({
                        "probe": result.probe,
                        "residual": residual,
                        "tolerance": tolerance,
                    }));
                }
            }
        }
        if values.is_empty() {
            return make_witness(
                name,
                "undetermined",
                None,
                reference,
                "no probe results declared",
                provenance,
                None,
                state_linked,
                assertion.tolerance.as_ref(),
            );
        }
        if let Some(counterexample) = counterexample {
            return make_witness(
                name,
                "refuted",
                Some(values.into()),
                reference,
                "residual exceeds tolerance on at least one probe",
                provenance,
                Some(counterexample.clone()),
                state_linked,
                assertion.tolerance.as_ref(),
            );
        }
        return make_witness(
            name,
            "supported_on_probes",
            Some(values.into()),
            reference,
            "all declared probes within tolerance; forall never proved",
            provenance,
            None,
            state_linked,
            assertion.tolerance.as_ref(),
        );
    }
    let mut values: Vec<Value> = Vec::new();
    let mut counterexample: Option<Value> = None;
    for result in results {
        if let Some(predicate) = result.predicate_value {
            values.push(json!(predicate));
            if !predicate && counterexample.is_none() {
                counterexample = Some(json!({"probe": result.probe, "predicate_value": predicate}));
            }
        }
    }
    if values.is_empty() {
        return make_witness(
            name,
            "undetermined",
            None,
            reference,
            "no probe results declared",
            provenance,
            None,
            state_linked,
            assertion.tolerance.as_ref(),
        );
    }
    if let Some(counterexample) = counterexample {
        return make_witness(
            name,
            "refuted",
            Some(values.into()),
            reference,
            "predicate false on at least one probe",
            provenance,
            Some(counterexample.clone()),
            state_linked,
            assertion.tolerance.as_ref(),
        );
    }
    make_witness(
        name,
        "supported_on_probes",
        Some(values.into()),
        reference,
        "all declared probes satisfy predicate; forall never proved",
        provenance,
        None,
        state_linked,
        assertion.tolerance.as_ref(),
    )
}

/// 对契约的断言应用四态诚实协议，产 `atlas.io_witness/1` 报告。
///
/// 本 crate 不执行模型：残差 / 谓词值由 adapter/backend 用公式语言求值后喂入。
/// 未声明 adapter/backend ⇒ `needs_backend`（带 `computed` 离线检查）。
pub fn witness_contract(request: &WitnessRequest) -> WitnessReport {
    let contract = &request.contract;
    let checks = offline_port_checks(contract);
    let computed = if checks.is_empty() {
        "port shape/unit compatibility checked offline: no issues".into()
    } else {
        format!(
            "port shape/unit compatibility checked offline: {} issue(s): {}",
            checks.len(),
            checks.join("; ")
        )
    };
    let mut witnesses = Vec::new();
    for assertion in &contract.assertions {
        if !request.adapter_available {
            witnesses.push(needs_backend_witness(
                &assertion.name,
                assertion
                    .relation
                    .clone()
                    .or_else(|| assertion.predicate.clone()),
                computed.clone(),
            ));
            continue;
        }
        let results: Vec<ProbeResult> = request
            .probe_results
            .iter()
            .filter(|result| result.assertion == assertion.name)
            .cloned()
            .collect();
        witnesses.push(evaluate_assertion(contract, assertion, &results));
    }
    let status = if !request.adapter_available {
        "needs_backend".into()
    } else {
        overall_witness_status(&witnesses)
    };
    WitnessReport {
        schema: SCHEMA_WITNESS_REPORT.into(),
        id: format!("{}.witness", contract.id),
        contract: contract.id.clone(),
        status,
        witnesses,
        reason: None,
        provenance: json!({
            "estimator": "behavior.witness",
            "source": "declared_probe_results",
            "synthetic_only": true,
            "zero_model": true,
            "note": "本 crate 不执行模型；残差/谓词值由 adapter/backend 用公式语言求值后喂入",
        }),
    }
}

/// 见证请求端口的载荷标识。
pub fn witness_request_schema() -> &'static str {
    SCHEMA_WITNESS_REQUEST
}
