use super::*;
use atlas_core::cooperative_edit::SCHEMA_COOPERATIVE_EDIT_STUDY;

fn case(id: &str, split: &str, role: &str, first: u64) -> Value {
    json!({"id":id,"split":split,"role":role,"group":role,"weight":1.0,"input_ids":[first,5],
        "position":0,"accepted":[[7,8]]})
}

fn inputs() -> (CycleRequest, Vec<CooperativeStudy>) {
    let studies=(0..2).map(|round|serde_json::from_value(json!({
        "schema":SCHEMA_COOPERATIVE_EDIT_STUDY,"id":"s","source":"fixture",
        "regions":[{"id":"r","parameter":"layer.weight","rows":[0,2],"cols":[0,3]}],
        "cases":[case("f","fit","goal",1),case("g","validation","goal",2),case("r","validation","retain",3),
            case("a","audit","goal",10+2*round),case("b","audit","retain",11+2*round)],
        "search":{"max_order":1,"rank":1,"relative_cutoff":0.001,"scales":[0.1]},
        "policy":{"min_gain":0.1,"max_global_regression":0.1,"max_group_regression":0.1,
            "max_case_regression":0.1,"numeric_tolerance":1e-6},
        "budget":{"max_forwards":10,"max_backwards":2,"max_elements":6,"max_candidates":1}
    })).unwrap()).collect();
    (
        CycleRequest {
            schema: CYCLE_SCHEMA.into(),
            id: "campaign".into(),
            goal: "improve".into(),
            session: "s".into(),
            expected_revision: 3,
            expected_position: 5,
            rounds: vec![],
            max_forwards: 20,
            max_backwards: 4,
            save_patches: false,
            store: None,
        },
        studies,
    )
}

#[test]
fn bounded_rounds_use_ordinary_conditional_writes_at_the_parent_boundary() {
    let (r, s) = inputs();
    let (program, state) = compile(&r, s).unwrap();
    assert_eq!(program.steps.len(), 4);
    assert_eq!(state.origin_revision, 3);
    let Action::Live {
        request,
        after,
        if_eligible,
    } = &program.steps[0].action
    else {
        panic!()
    };
    assert!(!if_eligible && after.is_none());
    assert_eq!(request["study"]["lineage"], "campaign");
    assert_eq!(request["expected_position"], 5);
    let Action::Live { request, after, .. } = &program.steps[2].action else {
        panic!()
    };
    assert_eq!(after.as_deref(), Some("adopt-1"));
    assert_eq!(request["study"]["origin_revision"], 3);
    let Action::Live { if_eligible, .. } = &program.steps[3].action else {
        panic!()
    };
    assert!(*if_eligible);
}

#[test]
fn rejects_round_budget_overlap_and_validation_panel_changes_before_any_write() {
    let (mut req, studies) = inputs();
    req.max_forwards = 19;
    assert!(compile(&req, studies.clone()).is_err());
    req.max_forwards = 20;
    let mut bad = studies.clone();
    bad[1].cases[3].input_ids = bad[0].cases[3].input_ids.clone();
    assert!(compile(&req, bad).is_err());
    let mut bad = studies.clone();
    bad[1].cases[0].input_ids = bad[0].cases[4].input_ids.clone();
    assert!(compile(&req, bad).is_err());
    let mut bad = studies;
    bad[1].cases[2].weight = 2.0;
    assert!(compile(&req, bad).is_err());
}
