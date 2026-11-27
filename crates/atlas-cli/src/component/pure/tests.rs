use super::*;
use atlas_assembly::{
    operation, operation_result_ready, Component, ComponentAdapter, CompositionDefinition,
    InputValue, Operation, TypedValue, SCHEMA_COMPONENT_DEFINITION,
};
use serde_json::json;
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

const INPUT: &str = "atlas.fixture_input/1";
const OUTPUT: &str = "atlas.fixture_output/1";

struct Fixture {
    ops: Vec<Operation>,
    calls: Arc<AtomicUsize>,
}
impl ComponentAdapter for Fixture {
    fn component(&self) -> Component {
        Component {
            id: "fixture".into(),
            version: "1".into(),
            operations: self.ops.clone(),
            non_authorities: vec![],
        }
    }
    fn invoke(&self, op: &Operation, inputs: &BTreeMap<String, TypedValue>) -> OperationResult {
        self.calls.fetch_add(1, Ordering::Relaxed);
        operation_result_ready(op, json!(17), inputs)
    }
    fn invoke_in(
        &self,
        catalog: &Catalog,
        op: &Operation,
        inputs: &BTreeMap<String, TypedValue>,
    ) -> OperationResult {
        if op.id == "fixture.route" {
            let mut result = catalog.invoke("fixture.write", inputs);
            result.operation = op.id.clone();
            return result;
        }
        self.invoke(op, inputs)
    }
}
fn op(name: &str, read_only: bool, deterministic: bool) -> Operation {
    let mut desc = operation(
        "fixture",
        name,
        &[("request", INPUT, "case")],
        ("result", OUTPUT, "measurement"),
        true,
        None,
    );
    desc.read_only = read_only;
    desc.deterministic = deterministic;
    desc
}
fn fixture() -> (Catalog, Arc<AtomicUsize>) {
    let calls = Arc::new(AtomicUsize::new(0));
    let mut catalog = Catalog::new();
    catalog.register(Fixture {
        ops: vec![
            op("read", true, true),
            op("write", false, true),
            op("elapsed", true, false),
            op("route", true, true),
        ],
        calls: calls.clone(),
    });
    (catalog, calls)
}
fn alias(id: &str, steps: &[&str]) -> CompositionDefinition {
    let steps: Vec<_> = steps
        .iter()
        .enumerate()
        .map(|(i, op)| {
            json!({"id":format!("s{i}"),"operation":op,
        "inputs":{"request":{"kind":"named","name":"request","schema":INPUT}}})
        })
        .collect();
    serde_json::from_value(
        json!({"schema":SCHEMA_COMPONENT_DEFINITION,"id":id,"version":"1",
        "inputs":[{"name":"request","schema":INPUT,"description":"case","required":true}],
        "steps":steps,"outputs":["s0"],"typed_output":{"step":"s0","schema":OUTPUT}}),
    )
    .unwrap()
}
fn call(catalog: &Catalog, id: &str, variant: Option<&str>) -> OperationResult {
    let value = TypedValue {
        schema: INPUT.into(),
        value: json!("data"),
    };
    let args = BTreeMap::from([("request".into(), value.clone())]);
    let request = Invocation {
        operation: id.into(),
        id: None,
        inputs: BTreeMap::from([("request".into(), InputValue::Inline { value })]),
    };
    PureContracts::parse(&format!("{INPUT}={OUTPUT}"))
        .unwrap()
        .evaluate(catalog, &request, || match variant {
            Some(name) => catalog.invoke_variant(id, name, &args),
            None => catalog.invoke(id, &args),
        })
}

#[test]
fn unknown_wrong_signature_and_missing_input_are_rejected_before_evaluation() {
    let (catalog, _) = fixture();
    let mut request = Invocation {
        operation: "unknown".into(),
        id: None,
        inputs: BTreeMap::new(),
    };
    let contracts = PureContracts::parse(&format!("{INPUT}={OUTPUT}")).unwrap();
    let unknown = contracts.evaluate(&catalog, &request, || panic!("unknown callback executed"));
    assert_eq!(unknown.issues[0].code, "unknown_operation");
    request.operation = "fixture.read".into();
    let missing = contracts.evaluate(&catalog, &request, || panic!("missing input executed"));
    assert_eq!(missing.issues[0].code, "pure_contract_input");
    assert_eq!(missing.provenance["invocation_guard"], stamp());
    let wrong = PureContracts::parse(&format!("{INPUT}=elsewhere"))
        .unwrap()
        .evaluate(&catalog, &request, || panic!("wrong output allowed"));
    assert_eq!(wrong.issues[0].code, "pure_contract_mismatch");
    for bad in ["", "a=", "=b", "a=b=c", "a=b,", "a=b,a=b"] {
        assert!(PureContracts::parse(bad).is_err());
    }
}

#[test]
fn hidden_writes_or_nondeterminism_in_nonterminal_nested_steps_are_denied() {
    for child in ["fixture.write", "fixture.elapsed"] {
        let (mut catalog, calls) = fixture();
        catalog
            .register_composition(alias("research.inner", &["fixture.read", child]))
            .unwrap();
        catalog
            .register_composition(alias("research.outer", &["research.inner"]))
            .unwrap();
        assert!(catalog
            .register_composition(alias("fixture.read", &["research.outer"]))
            .is_err());
        let mut restricted = catalog.clone();
        restricted.enforce_pure_execution();
        let denied = call(&restricted, "research.outer", None);
        assert_eq!(denied.status, ResultStatus::Error);
        assert_eq!(denied.issues[0].code, "impure_operation");
        assert!(denied.issues[0].message.contains(child));
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        assert_eq!(
            call(&catalog, "research.outer", None).status,
            ResultStatus::Ready
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2);
    }
}

#[test]
fn pure_alias_runs_and_variant_effects_are_resolved_from_the_selected_adapter() {
    let (mut catalog, calls) = fixture();
    catalog
        .register_composition(alias("research.inner", &["fixture.read"]))
        .unwrap();
    catalog
        .register_composition(alias("research.outer", &["research.inner"]))
        .unwrap();
    for (name, allowed) in [("clean", true), ("mutating", false)] {
        catalog
            .register_variant(
                name,
                Arc::new(Fixture {
                    ops: vec![op("read", allowed, true)],
                    calls: calls.clone(),
                }),
            )
            .unwrap();
    }
    catalog.enforce_pure_execution();
    let ready = call(&catalog, "research.outer", None);
    assert_eq!(ready.status, ResultStatus::Ready);
    assert_eq!(ready.provenance["invocation_guard"], stamp());
    assert_eq!(ready.provenance["callback_operation"], "research.outer");
    assert_eq!(
        ready.provenance["callback_input_digest"],
        atlas_assembly::digest_typed(&TypedValue {
            schema: INPUT.into(),
            value: json!("data"),
        })
    );
    assert_eq!(
        ready.provenance["callback_output_digest"],
        atlas_assembly::digest_typed(ready.output.as_ref().unwrap())
    );
    assert_eq!(
        call(&catalog, "fixture.read", Some("mutating")).status,
        ResultStatus::Error
    );
    assert_eq!(
        call(&catalog, "fixture.read", Some("missing")).status,
        ResultStatus::Error
    );
    assert_eq!(
        call(&catalog, "fixture.read", Some("clean")).status,
        ResultStatus::Ready
    );
    assert_eq!(calls.load(Ordering::Relaxed), 2);
}

#[test]
fn native_coordinator_cannot_dispatch_a_mutable_child_in_the_pure_stream() {
    let (mut catalog, calls) = fixture();
    assert_eq!(
        call(&catalog, "fixture.route", None).status,
        ResultStatus::Ready
    );
    assert_eq!(calls.load(Ordering::Relaxed), 1);
    catalog.enforce_pure_execution();
    let guarded = call(&catalog, "fixture.route", None);
    assert_eq!(guarded.issues[0].code, "impure_operation");
    assert_eq!(calls.load(Ordering::Relaxed), 1);
}
