//! `unit.transport`: compare two unit responses only through a validated
//! mapping and only when both sources are `ok`.

use std::collections::BTreeMap;

use atlas_compute::compare::{verdict, ComparisonOperand, ContextOrigin, RelationRef, REFERENCE_FACETS};
use atlas_core::identity::ValueIdentity;
use serde_json::{Map, Value};

use super::{
    result_binding_errors, UnitTransportRequest, UnitTransportResult, SCHEMA_UNIT_TRANSPORT,
    SCHEMA_UNIT_TRANSPORT_REQUEST,
};

fn base(request: &UnitTransportRequest) -> UnitTransportResult {
    let mut provenance = Map::new();
    provenance.insert(
        "transport".into(),
        Value::String(request.transport.id.clone()),
    );
    provenance.insert(
        "transport_kind".into(),
        Value::String(request.transport.kind.clone()),
    );
    provenance.insert(
        "validation_refs".into(),
        Value::Array(
            request
                .transport
                .validation_refs
                .iter()
                .cloned()
                .map(Value::String)
                .collect(),
        ),
    );
    UnitTransportResult {
        schema: SCHEMA_UNIT_TRANSPORT.into(),
        transport_id: request.transport.id.clone(),
        from_unit: request.transport.from_unit.clone(),
        to_unit: request.transport.to_unit.clone(),
        status: "undetermined".into(),
        outcome: "undetermined".into(),
        difference: None,
        relative_difference: None,
        reason: None,
        unexplained: Vec::new(),
        domain: request.transport.domain.clone(),
        transport_status: request.transport.status.clone(),
        validation_refs: request.transport.validation_refs.clone(),
        provenance,
    }
}

fn fail(mut result: UnitTransportResult, status: &str, reason: String) -> UnitTransportResult {
    result.status = status.into();
    result.outcome = status.into();
    result.reason = Some(reason);
    result
}

/// Compare two unit responses through a declared transport.
///
/// The transport must be `validated`, its endpoints must match the declared
/// unit ids, both results must be `ok` and their identities must agree. A
/// non-`ok` source is never folded into a comparison, even when it happens to
/// carry a response value.
pub fn transport_unit(request: &UnitTransportRequest) -> UnitTransportResult {
    let mut result = base(request);
    if request.schema != SCHEMA_UNIT_TRANSPORT_REQUEST {
        return fail(
            result,
            "undetermined",
            format!(
                "schema 必须是 {SCHEMA_UNIT_TRANSPORT_REQUEST}，实际是 {}",
                request.schema
            ),
        );
    }
    if !matches!(
        request.transport.status.as_str(),
        "proposed" | "validated" | "invalidated"
    ) {
        return fail(
            result,
            "undetermined",
            "transport.status 必须是 proposed/validated/invalidated".into(),
        );
    }
    if request.transport.status != "validated" {
        return fail(
            result,
            "undetermined",
            format!(
                "transport 状态是 `{}`，只有 validated 才能比较",
                request.transport.status
            ),
        );
    }
    if request.transport.validation_refs.is_empty() {
        return fail(
            result,
            "undetermined",
            "validated transport 必须给出至少一个 validation_refs 引用".into(),
        );
    }
    if request.transport.domain.trim().is_empty() {
        return fail(
            result,
            "undetermined",
            "transport.domain 不能为空；映射必须声明适用域".into(),
        );
    }
    if !request.transport.tolerance.is_finite() || request.transport.tolerance < 0.0 {
        return fail(
            result,
            "undetermined",
            "transport.tolerance 必须是有限非负数".into(),
        );
    }
    if request.transport.from_unit != request.unit_a.id
        || request.transport.to_unit != request.unit_b.id
    {
        return fail(
            result,
            "undetermined",
            format!(
                "transport 端点 `{}`/`{}` 与 unit id `{}`/`{}` 不一致",
                request.transport.from_unit,
                request.transport.to_unit,
                request.unit_a.id,
                request.unit_b.id
            ),
        );
    }
    if request.result_a.unit_id != request.unit_a.id
        || request.result_b.unit_id != request.unit_b.id
    {
        return fail(
            result,
            "undetermined",
            format!(
                "result unit_id `{}`/`{}` 与声明 `{}`/`{}` 不一致",
                request.result_a.unit_id,
                request.result_b.unit_id,
                request.unit_a.id,
                request.unit_b.id
            ),
        );
    }
    for (side, unit_result) in [("a", &request.result_a), ("b", &request.result_b)] {
        if unit_result.status != "ok" {
            return fail(
                result,
                "undetermined",
                format!(
                    "result_{side}.status 是 `{}`；非 ok 结果不能进入 transport",
                    unit_result.status
                ),
            );
        }
        if unit_result.bypass_unresolved {
            return fail(
                result,
                "undetermined",
                format!("result_{side} 仍有未解决的 bypass"),
            );
        }
        if unit_result.response.is_none() {
            return fail(
                result,
                "undetermined",
                format!("result_{side} 缺 response"),
            );
        }
    }
    if request.unit_a.observation_quantity != request.unit_b.observation_quantity {
        return fail(
            result,
            "incomparable",
            "两个 unit 的 observation_quantity 不同；需显式 transport/归一化".into(),
        );
    }
    if request.unit_a.observation_unit != request.unit_b.observation_unit {
        result.status = "incomparable".into();
        result.outcome = "incomparable".into();
        result.reason = Some("两个 unit 的 observation_unit 不同；没有隐式换算".into());
        result.unexplained = vec!["unit 两侧不同".into()];
        return result;
    }
    for (side, unit_result, unit) in [
        ("a", &request.result_a, &request.unit_a),
        ("b", &request.result_b, &request.unit_b),
    ] {
        let errors = result_binding_errors(unit_result, unit);
        if !errors.is_empty() {
            return fail(
                result,
                "undetermined",
                format!("result_{side} 与声明不一致：{}", errors.join("；")),
            );
        }
    }

    let witnesses = witness_map(
        &request.result_a.identity,
        &request.result_b.identity,
        &request.transport.id,
    );
    let left = ComparisonOperand {
        artifact: "unit_a".into(),
        output: request.result_a.unit_id.clone(),
        identity: request.result_a.identity.clone(),
        witnesses: witnesses.clone(),
        // No observation context is carried across units; the declared
        // identities plus the validated transport decide, and neither side
        // claims an upstream measurement witness here.
        context_origin: ContextOrigin::Unknown,
        measurement_context: None,
        value: request
            .result_a
            .response
            .as_ref()
            .map(|item| item.value),
    };
    let right = ComparisonOperand {
        artifact: "unit_b".into(),
        output: request.result_b.unit_id.clone(),
        identity: request.result_b.identity.clone(),
        witnesses,
        context_origin: ContextOrigin::Unknown,
        measurement_context: None,
        value: request
            .result_b
            .response
            .as_ref()
            .map(|item| item.value),
    };
    let relation = RelationRef {
        relation: "equal_within_tolerance".into(),
        domain: request.transport.domain.clone(),
        tolerance: Some(request.transport.tolerance),
        proof: None,
        meta: Map::new(),
    };
    let verdict = verdict(&left, &right, &relation);
    result.outcome = verdict.outcome.as_str().to_string();
    result.difference = verdict.difference;
    result.relative_difference = verdict.relative_difference;
    result.reason = verdict.reason;
    result.unexplained = verdict.unexplained;
    result.status = match verdict.outcome.as_str() {
        "incomparable" => "incomparable".into(),
        "undetermined" => "undetermined".into(),
        _ => "comparable".into(),
    };
    result
}

/// Equal references are witnessed by the declared transport, not by assuming
/// that equal strings across two artifacts point at the same object.
fn witness_map(
    left: &ValueIdentity,
    right: &ValueIdentity,
    transport_id: &str,
) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    for facet in REFERENCE_FACETS {
        let (Some(locator), Some(other)) = (left.reference(facet), right.reference(facet)) else {
            continue;
        };
        if locator == other {
            out.insert(facet.to_string(), format!("transport:{transport_id}:{facet}"));
        }
    }
    out
}
