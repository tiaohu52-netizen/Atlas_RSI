use super::*;
use atlas_recursion::rsi::cooperative_edit::{
    decide, direction, SCHEMA_DECISION_REQUEST, SCHEMA_DIRECTION, SCHEMA_DIRECTION_REQUEST,
};
use serde_json::{json, Map};

fn sha(v: &Value) -> String {
    digest::canonical(v, false)
}
fn seal(report: &mut Value) {
    report["provenance"]["study_digest"] = json!(sha(&report["study"]));
    let address = digest::canonical(report, true);
    report["report_digest"] = json!(address);
    report["proposal"] = if report["selected"].is_null() {
        Value::Null
    } else {
        json!(address)
    };
}

fn observation(loss: f64) -> Value {
    json!({"loss":loss,"log_accepted_mass":-loss,"path_log_probabilities":[-loss]})
}
fn readings(phase: &str, losses: [f64; 2]) -> Value {
    json!({format!("{phase}-goal"):observation(losses[0]),format!("{phase}-retain"):observation(losses[1])})
}

// Analytical fixture. Prefixes and receipts are local synthetic witnesses; every scientific
// result is produced by the same public operation interface used by the model worker.
fn fixture() -> Value {
    let mut cases = vec![];
    for (i, split) in ["fit", "validation", "audit"].into_iter().enumerate() {
        for (j, role) in ["goal", "retain"].into_iter().enumerate() {
            cases.push(json!({"id":format!("{split}-{role}"),"group":role,"weight":1.0,"role":role,"split":split,
                "input_ids":[2*i+j],"position":0,"accepted":[[7]]}));
        }
    }
    let policy = json!({"min_gain":0.01,"max_global_regression":0.1,"max_group_regression":0.1,
                      "max_case_regression":0.1,"numeric_tolerance":1e-8});
    let mut regions = vec![];
    let mut dirs = Map::new();
    let mut edits = Map::new();
    for id in ["a", "b"] {
        let region =
            json!({"id":id,"parameter":format!("layer.{id}.weight"),"rows":[0,1],"cols":[0,2]});
        let req = json!({"schema":SCHEMA_DIRECTION_REQUEST,"region":id,"gradient":[[0.0,2.0]],"preserve_rows":[[1.0,0.0]],"rank":1,"relative_cutoff":1e-7});
        let out =
            serde_json::to_value(direction(&serde_json::from_value(req.clone()).unwrap()).unwrap())
                .unwrap();
        let hash = |schema: &str, value: &Value| {
            atlas_capability::cooperation::digest(&atlas_assembly_contract::TypedValue {
                schema: schema.into(),
                value: value.clone(),
            })
            .unwrap()
        };
        let before = sha(&json!([id, "parent"]));
        let mut edit = region.clone();
        for (k, v) in [
            ("dtype", json!("torch.float32")),
            ("before_digest", json!(before)),
            ("op", json!("low_rank")),
            ("after_digest", json!(sha(&json!([id, "edited"])))),
            ("numel", json!(2)),
        ] {
            edit[k] = v;
        }
        edits.insert(id.into(), edit);
        dirs.insert(id.into(),json!({"region":region,"dtype":"torch.float32","before_digest":before,
            "operation":"recursion.edit_direction","request":req,"result":out,
            "producer_provenance":{"invocation_guard":atlas_core::worker_protocol_format("pure_contracts"),"callback_operation":"recursion.edit_direction",
                "callback_input_digest":hash(SCHEMA_DIRECTION_REQUEST,&req),"callback_output_digest":hash(SCHEMA_DIRECTION,&out)},
            "protection_sources":[{"cases":["fit-retain"],"position":0,"invocation":1}]}));
        regions.push(region);
    }
    let study = json!({"schema":SCHEMA_COOPERATIVE_EDIT_STUDY,"id":"test","source":"declared synthetic panels",
        "cases":cases,"regions":regions,"search":{"rank":1,"scales":[1.0],"relative_cutoff":1e-7,"max_order":2},
        "policy":policy,"budget":{"max_forwards":15,"max_backwards":2,"max_elements":4,"max_candidates":3}});
    let mut programs = Map::new();
    let mut val_arms = vec![];
    let mut val_readings = json!({"base":readings("validation",[2.,2.])});
    for (id, regions, losses) in [
        ("A", vec!["a"], [1.8, 2.]),
        ("B", vec!["b"], [1.9, 2.]),
        ("AB", vec!["a", "b"], [1.3, 2.04]),
    ] {
        let marks: Vec<_> = regions.iter().map(|&name| &edits[name]).collect();
        programs.insert(
            id.into(),
            json!({"regions":regions,"scale":1.0,"edits":marks}),
        );
        val_arms.push(json!({"id":id,"regions":regions,"scale":1.0,"losses":losses}));
        val_readings[id] = readings("validation", losses);
    }
    let make_request = |phase: &str, arms: Vec<Value>| {
        let desc:Vec<_>=cases.iter().filter(|c|c["split"]==phase).map(|c|
            json!({"id":c["id"],"split":c["split"],"role":c["role"],"group":c["group"],"weight":c["weight"]})).collect();
        json!({"schema":SCHEMA_DECISION_REQUEST,"phase":phase,"cases":desc,"baseline":[2.0,2.0],"candidates":arms,"policy":policy})
    };
    let val = make_request("validation", val_arms);
    let audit = make_request(
        "audit",
        vec![json!({"id":"AB","regions":["a","b"],"scale":1.0,"losses":[1.5,2.0]})],
    );
    let solve = |req: &Value| {
        serde_json::to_value(decide(&serde_json::from_value(req.clone()).unwrap()).unwrap())
            .unwrap()
    };
    let mut report = json!({"schema":SCHEMA_COOPERATIVE_EDIT_REPORT,"study_id":"test","study":study,"status":"eligible","selected":"AB",
        "origin_revision":0,"lineage":null,"original_validation":null,"intersection_selection":null,
        "directions":dirs,"candidates":programs,"validation":solve(&val),"audit":solve(&audit),
        "measurements":{"validation":val,"audit":audit,"original_validation":null,"intersection_selection":null},
        "observations":{"fit":{"base":readings("fit",[2.,2.])},"validation":val_readings,
            "audit":{"base":readings("audit",[2.,2.]),"AB":readings("audit",[1.5,2.])}},
        "counters":{"forwards":15,"backwards":1,"shared_prefixes":0,"candidates":3,"editable_elements":4},
        "provenance":{"model":"synthetic","session":"s","position":0,"revision":0,"source":study["source"],"references":null,
            "weight_digest_kind":"adapter_fingerprint","base_model_digest":null,"weight_chain":null,
            "generation_prefix":sha(&json!([17])),"planned_forwards_upper_bound":15}});
    seal(&mut report);
    report
}

#[test]
fn complete_fit_grid_validation_and_frozen_audit_replay() {
    let mut report = fixture();
    assert_eq!(report["validation"]["interactions"][0]["joint"], "AB");
    replay(&report).unwrap();
    // Earliest generation keeps the full original panel and can replay its selection independently.
    report["lineage"] = json!("ring");
    report["study"]["lineage"] = json!("ring");
    report["study"]["origin_revision"] = json!(0);
    report["original_validation"] = report["validation"].clone();
    report["measurements"]["original_validation"] = report["measurements"]["validation"].clone();
    report["observations"]["original_validation"] =
        json!({"base":report["observations"]["validation"]["base"]});
    seal(&mut report);
    replay(&report).unwrap();
    report["observations"]["original_validation"]["base"]["validation-goal"] = json!({"loss":2.});
    seal(&mut report);
    assert!(replay(&report).is_err());
}

#[test]
fn canonical_json_matches_python_unicode_and_boundary_float_oracle() {
    let v:Value=serde_json::from_str(r#"{"中文":["\n",-0.0,1e-7,1e-4,1e15,1e16,5e-324,1.7976931348623157e308,9007199254740993,"é"]}"#).unwrap();
    assert_eq!(
        sha(&v),
        "sha256:e6777410b9f0cffcb157bd00e3f356c196aaf82f41a000bc2369cf527b3c7acb"
    );
}

#[test]
fn resealed_trajectory_factors_and_controls_are_scientifically_checked() {
    for (path, forged) in [
        (
            "/observations/fit/base/fit-retain/log_accepted_mass",
            json!(-0.7),
        ),
        (
            "/observations/validation/A/validation-goal/path_log_probabilities/0",
            json!(-0.5),
        ),
        (
            "/validation/interactions/0/reading/interaction/0",
            json!(88.),
        ),
        ("/directions/a/result/terms/0/coefficient", json!(90.)),
        (
            "/directions/a/producer_provenance/callback_operation",
            json!("another.op"),
        ),
        (
            "/directions/a/protection_sources/0/cases/0",
            json!("audit-retain"),
        ),
        (
            "/candidates/AB/edits/0/after_digest",
            json!(sha(&json!("different-intervention"))),
        ),
        ("/study/cases/2/input_ids/0", json!(0)),
        ("/study/search/scales", json!([1.0, 2.0])),
        ("/counters/forwards", json!(5)),
        ("/audit/selected", json!("B")),
    ] {
        let mut report = fixture();
        *report.pointer_mut(path).expect(path) = forged;
        seal(&mut report);
        assert!(replay(&report).is_err(), "forgery survived at {path}");
    }
}

#[test]
fn rehashing_a_forged_builtin_factor_fails_canonical_recalculation() {
    let mut report = fixture();
    let row = &mut report["directions"]["a"];
    row["result"]["terms"][0]["coefficient"] = json!(-5.);
    row["producer_provenance"]["callback_output_digest"] = json!(
        atlas_capability::cooperation::digest(&atlas_assembly_contract::TypedValue {
            schema: SCHEMA_DIRECTION.into(),
            value: row["result"].clone()
        })
        .unwrap()
    );
    seal(&mut report);
    assert!(replay(&report)
        .unwrap_err()
        .contains("canonical projected direction"));
}

#[test]
fn extension_uses_its_guarded_factors_and_reports_their_empirical_anchor_response() {
    let mut report = fixture();
    let provider = "research.pure_direction";
    report["study"]["search"]["direction_operation"] = json!(provider);
    for row in report["directions"].as_object_mut().unwrap().values_mut() {
        row["operation"] = json!(provider);
        row["producer_provenance"]["callback_operation"] = json!(provider);
    }
    seal(&mut report);
    replay(&report).unwrap();
    let row = &mut report["directions"]["a"];
    row["result"]["terms"][0]["v"] = json!([1.0, 0.0]);
    row["producer_provenance"]["callback_output_digest"] = json!(
        atlas_capability::cooperation::digest(&atlas_assembly_contract::TypedValue {
            schema: SCHEMA_DIRECTION.into(),
            value: row["result"].clone()
        })
        .unwrap()
    );
    seal(&mut report);
    assert!(replay(&report)
        .unwrap_err()
        .contains("retained-input response"));
}

#[test]
fn audit_rejection_does_not_fall_back_to_a_validation_runner_up() {
    let mut report = fixture();
    let input = &mut report["measurements"]["audit"];
    input["candidates"][0]["losses"] = json!([1.5, 3.0]);
    let rejected = decide(&serde_json::from_value(input.clone()).unwrap()).unwrap();
    assert!(rejected.selected.is_none());
    report["audit"] = serde_json::to_value(rejected).unwrap();
    report["observations"]["audit"]["AB"] = readings("audit", [1.5, 3.0]);
    report["status"] = json!("rejected");
    report["selected"] = Value::Null;
    seal(&mut report);
    replay(&report).unwrap();
    report["status"] = json!("eligible");
    report["selected"] = json!("A");
    seal(&mut report);
    assert!(replay(&report).is_err());
}

#[test]
fn a_hidden_audit_arm_invalidates_a_report_even_when_all_published_scores_match() {
    let mut report = fixture();
    report["observations"]["audit"]["A"] = readings("audit", [2., 2.]);
    seal(&mut report);
    assert!(replay(&report)
        .unwrap_err()
        .contains("audit: observed arms"));
}
