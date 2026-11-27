use super::*;
use crate::{digest_typed, CompositionDefinition, SharedPlan, SCHEMA_COMPONENT_DEFINITION, SCHEMA_VALUE_JSON};
use serde_json::{json, Value};

const FACTORS: &str = "atlas.routing_factors/1";
const TARGET: &str = "atlas.routing_reroute_forecast/1";

fn factors(subject: &str, edited_weight: f64) -> TypedValue {
    TypedValue { schema: FACTORS.into(), value: json!({"schema": FACTORS, "subject": subject,
        "edited_state": 3.0, "base_expert_weight": 1.5, "edited_expert_weight": edited_weight}) }
}

fn call(c: &Catalog, id: &str, inputs: &[(&str, &TypedValue)]) -> OperationResult {
    c.invoke(id, &inputs.iter().map(|(k, v)| (k.to_string(), (*v).clone())).collect())
}

fn ready(r: OperationResult) -> TypedValue {
    assert_eq!(r.status, ResultStatus::Ready, "{:?}", r.issues);
    r.output.unwrap()
}

fn unary(id: &str, formula: &str, axes: &[&str], out_axes: &[&str]) -> MathMethod {
    serde_json::from_value(json!({
        "id": id, "formula": formula,
        "ports": {"object": {"schema": SCHEMA_VALUE_JSON, "subject_pointer": "/physical/case"}},
        "args": [{"port":"object","pointer":"/samples~1raw","role":"sample","quantity":"amplitude",
                  "estimator":"direct","unit":"scalar","rank":axes.len(),"axes":axes}],
        "output": {"schema":SCHEMA_MATH_METHOD_VALUE,"quantity":"derived_amplitude","estimator":formula,
                   "unit":"scalar","rank":out_axes.len(),"axes":out_axes}
    })).unwrap()
}

fn pack(src: &str, methods: Vec<MathMethod>) -> MathMethodManifest {
    MathMethodManifest { schema: SCHEMA_MATH_METHOD_MANIFEST.into(),
        formula_sources: if src.is_empty() { vec![] } else { vec![src.into()] }, methods }
}

fn raw(samples: Value) -> TypedValue {
    TypedValue { schema: SCHEMA_VALUE_JSON.into(), value: json!({"schema":SCHEMA_VALUE_JSON,
        "physical":{"case":{"model":"m","input":"i"}},"samples/raw":samples}) }
}

#[test]
fn routing_competitors_share_a_target_not_an_estimator_and_bind_the_actual_sources() {
    let mut c = Catalog::new();
    register_bundled(&mut c).unwrap();
    let f = factors("physical:case-A", -0.5);
    let null = ready(call(&c, "math.additive_null", &[("factors", &f)]));
    let mut gap = ready(call(&c, "math.gate_difference", &[("factors", &f)]));
    let transport = ready(call(&c, "math.gate_transport", &[("factors", &f), ("gap", &gap)]));
    assert_eq!(gap.value["value"], -2.0);
    for (v, expected) in [(&null, 0.0), (&transport, -6.0)] {
        assert_eq!(v.schema, TARGET);
        assert_eq!(v.value["subject"], f.value["subject"]);
        assert_eq!(v.value["quantity"], "reroute_contribution");
        assert_eq!(v.value["unit"], "scalar");
        assert_eq!(v.value["value"], expected);
        assert_eq!(v.value["lineage"]["inputs"]["factors"]["digest"], digest_typed(&f));
    }
    assert_ne!(null.value["estimator"], transport.value["estimator"]);
    assert_eq!(transport.value["lineage"]["formula"], "scaled_value");
    assert_eq!(transport.value["lineage"]["inputs"]["gap"]["digest"], digest_typed(&gap));
    let wrong_condition = factors("physical:case-B", -0.5);
    let wrong_factors = factors("physical:case-A", 9.0);
    for (other, code) in [(&wrong_condition, "cross_subject"), (&wrong_factors, "cross_source")] {
        let r = call(&c, "math.gate_transport", &[("factors", other), ("gap", &gap)]);
        assert_eq!(r.issues[0].code, code);
        assert!(r.output.is_none());
    }
    for (key, bad) in [("quantity", json!("other")), ("estimator", json!("mean_abs_gap")),
                       ("unit", json!("ratio")), ("shape", json!([1])), ("value", json!([-2.0]))] {
        let original = std::mem::replace(&mut gap.value[key], bad);
        assert!(call(&c, "math.gate_transport", &[("factors", &f), ("gap", &gap)]).output.is_none(), "{key}");
        gap.value[key] = original;
    }
}

#[test]
fn user_formula_preserves_matrix_axes_and_reduces_to_an_actual_vector() {
    let row = unary("custom.rows", "test_rows", &["row", "token"], &["row"]);
    let vector = unary("custom.vector", "test_double", &["token"], &["token"]);
    let matrix = unary("custom.matrix", "test_double", &["row", "token"], &["row", "token"]);
    let p = pack("formula test_rows<u>(x: u[row,token]) -> u[row] = sum(x, token)\nformula test_double(x: scalar) -> scalar = x + x", vec![row, vector, matrix]);
    let mut c = Catalog::new();
    register(&mut c, &p).unwrap();
    let m = raw(json!([[1, 3, 5], [2, 4, 6]]));
    let v = ready(call(&c, "custom.rows", &[("object", &m)]));
    assert_eq!(v.value["value"], json!([9.0, 12.0]));
    assert_eq!(v.value["axes"], json!(["row"]));
    assert_eq!(v.value["shape"], json!([2]));
    assert_eq!(ready(call(&c, "custom.matrix", &[("object", &m)])).value["value"], json!([[2.0,6.0,10.0],[4.0,8.0,12.0]]));
    assert_eq!(ready(call(&c, "custom.vector", &[("object", &raw(json!([2, -3])))])).value["value"], json!([4.0, -6.0]));
    for bad in [json!([[1], [2, 3]]), json!([1, 2]), json!([[1, null]])] {
        assert!(call(&c, "custom.rows", &[("object", &raw(bad))]).output.is_none());
    }
}

#[test]
fn canonical_slice_carries_its_shape_and_physical_context() {
    let mut method = unary("custom.slice", "test_double", &["token"], &["token"]);
    method.args[0].pointer = "/upstream/value/1".into();
    method.ports.get_mut("object").unwrap().context_pointers.insert("frame".into(), "/frame".into());
    let mut c = Catalog::new();
    register(&mut c, &pack("formula test_double(x: scalar) -> scalar = x + x", vec![method])).unwrap();
    let mut object = raw(Value::Null);
    object.value["frame"] = json!("dev");
    object.value["upstream"] = json!({
        "subject": object.value["physical"]["case"], "context": {"frame": "dev"},
        "quantity": "amplitude", "estimator": "direct", "unit": "scalar", "rank": 2,
        "axes": ["row", "token"], "shape": [2, 3], "value": [[1, 3, 5], [2, 4, 6]]
    });
    let invoke = |obj: &TypedValue| call(&c, "custom.slice", &[("object", obj)]);
    let output = ready(invoke(&object));
    assert_eq!(output.value["value"], json!([4.0, 8.0, 12.0]));
    assert_eq!(output.value["shape"], json!([3]));
    assert_eq!(output.value["context"], json!({"frame": "dev"}));
    for (field, bad) in [("shape", json!([3, 3])), ("context", json!({"frame": "sealed"})),
                         ("subject", json!({"model": "different", "input": "i"}))] {
        let original = std::mem::replace(&mut object.value["upstream"][field], bad);
        assert_eq!(invoke(&object).issues[0].code, "invalid_operand", "{field}");
        object.value["upstream"][field] = original;
    }
}

#[test]
fn independent_identity_addresses_and_explicit_physical_context_are_required() {
    let mut p = pack("", vec![unary("custom.product", "scaled_value", &[], &[])]);
    let m = &mut p.methods[0];
    let mut second = m.ports["object"].clone();
    m.ports.get_mut("object").unwrap().context_pointers.insert("condition".into(), "/frame".into());
    second.subject_pointer = "/record/model_input".into();
    second.context_pointers.insert("condition".into(), "/record/frame".into());
    m.ports.insert("other".into(), second);
    let mut factor = m.args[0].clone(); factor.port = "other".into(); factor.role = "scale".into();
    m.args.push(factor);
    let mut c = Catalog::new(); register(&mut c, &p).unwrap();
    let mut a = raw(json!(3)); a.value["frame"] = json!("dev");
    let mut b = raw(json!(4)); b.value["record"] = json!({"model_input": a.value["physical"]["case"], "frame":"dev"});
    let invoke = |b: &TypedValue| call(&c, "custom.product", &[("object", &a), ("other", b)]);
    assert_eq!(ready(invoke(&b)).value["value"], 12.0);
    b.value["record"]["frame"] = json!("sealed"); assert_eq!(invoke(&b).issues[0].code, "cross_context");
    b.value["record"]["frame"] = Value::Null; assert_eq!(invoke(&b).status, ResultStatus::NeedsInput);
    b.value["record"]["frame"] = json!("dev"); b.value["record"]["model_input"] = json!({"model":"m","input":"other"});
    assert_eq!(invoke(&b).issues[0].code, "cross_subject");
}

#[test]
fn preflight_is_atomic_and_never_replaces_siblings_or_approved_compositions() {
    let mut c = Catalog::new(); register_bundled(&mut c).unwrap();
    let before = c.manifest();
    assert!(register_bundled(&mut c).is_err());
    let base = bundled_manifest().unwrap().methods.remove(0);
    let mut fresh = base.clone(); fresh.id = "math.extra".into();
    for fault in ["duplicate", "unit", "rank", "pointer", "formula", "schema", "semantic"] {
        let mut bad = fresh.clone(); bad.id = "math.bad".into();
        match fault {
            "duplicate" => bad.id = fresh.id.clone(),
            "unit" => bad.args[0].unit = "count".into(),
            "rank" => { bad.output.rank = 1; bad.output.axes = vec!["t".into()]; }
            "pointer" => bad.args[0].pointer = "/a~3".into(),
            "formula" => bad.formula = "declare_only_nonformula".into(),
            "schema" => bad.output.schema = "unversioned_output".into(),
            _ => { bad.formula = "sub".into(); let mut other = bad.args[0].clone(); other.estimator = "unrelated".into(); bad.args.push(other); }
        }
        assert!(register(&mut c, &pack("", vec![fresh.clone(), bad])).is_err(), "{fault}");
        assert_eq!(c.manifest(), before, "{fault}");
    }
    register(&mut c, &pack("", vec![fresh.clone()])).unwrap();
    let public = "approved.another";
    let public_port = &c.operation(&fresh.id).unwrap().inputs[0];
    let def: CompositionDefinition = serde_json::from_value(json!({"schema":SCHEMA_COMPONENT_DEFINITION,
        "id":public,"version":"1","inputs":[public_port],"steps":[{"id":"n","operation":fresh.id,
        "inputs":{"factors":{"kind":"named","name":"factors","schema":FACTORS}}}],"outputs":["n"],
        "typed_output":{"step":"n","schema":TARGET}})).unwrap();
    c.register_composition(def).unwrap();
    fresh.id = public.into(); assert!(register(&mut c, &pack("", vec![fresh])).is_err());
    let f = factors("P", 2.0);
    assert_eq!(ready(call(&c, public, &[("factors", &f)])).value["value"], 0.0);
    assert_eq!(ready(call(&c, "math.gate_difference", &[("factors", &f)])).value["value"], 0.5);
}

#[test]
fn survey_partitions_the_library_and_does_not_certify_estimator_equivalence() {
    let args = unary("unused", "unused", &[], &[]).args;
    let a = args[0].signature_input();
    let lib = Library::from_sources(&["formula twice(x: scalar) -> scalar = x+x\nformula zero(x: scalar) -> scalar = x-x\nformula other(x: count) -> count = x"]).unwrap();
    let report = compatible_signatures(&lib, std::slice::from_ref(&a), None);
    assert_eq!(report.compatible.iter().map(|c| c.formula.as_str()).collect::<Vec<_>>(), ["twice", "zero"]);
    assert_eq!(report.excluded[0].formula, "other"); assert!(report.excluded[0].reason.contains("unit"));
    assert!(report.interpretation.contains("not estimator equivalence"));
    let limited = compatible_signatures(&lib, &[a], Some(1));
    assert_eq!((limited.checked, limited.total), (1, 3)); assert_eq!(limited.deferred, ["twice", "zero"]);
}

#[test]
fn shared_cache_key_changes_with_a_helper_body_and_with_the_method() {
    let m = unary("custom.cell", "entry_value", &[], &[]);
    let p = pack("formula entry_value(x: scalar) -> scalar = helper_value(x)\nformula helper_value(x: scalar) -> scalar = x + x", vec![m]);
    let plan: SharedPlan = serde_json::from_value(json!({"schema":crate::SCHEMA_SHARED_PLAN,"id":"version",
        "globals":{"o":raw(json!(2))},"nodes":[{"id":"n","operation":"custom.cell","inputs":{"object":"global:o"},
        "output_schema":SCHEMA_MATH_METHOD_VALUE,"semantic_key":"same"}],"roots":["n"]})).unwrap();
    let run = |p: &MathMethodManifest| {
        let mut c = Catalog::new(); register(&mut c, p).unwrap();
        let r = crate::run_shared_plan(&c, None, &plan, &plan.roots, None).unwrap();
        assert!(r.complete);
        let step = &r.steps["n"];
        (step.key.clone().unwrap(), step.output.as_ref().unwrap().value.clone())
    };
    let (k1, a) = run(&p); assert_eq!(a["value"], 4.0);
    let mut p2 = p.clone(); p2.formula_sources[0] = p2.formula_sources[0].replace("x + x", "x - x");
    let (k2, b) = run(&p2); assert_eq!(b["value"], 0.0); assert_ne!(k1, k2);
    assert_ne!(a["lineage"]["library_digest"], b["lineage"]["library_digest"]);
    assert_eq!(a["lineage"]["method_digest"], b["lineage"]["method_digest"]);
    let mut p3 = p; p3.methods[0].output.estimator = "new_defined_convention".into();
    let (k3, d) = run(&p3); assert_ne!(k3, k1);
    assert_ne!(a["lineage"]["method_digest"], d["lineage"]["method_digest"]);
    assert_eq!(a["lineage"]["library_digest"], d["lineage"]["library_digest"]);
}
