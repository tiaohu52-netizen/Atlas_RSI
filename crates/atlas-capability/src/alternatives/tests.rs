use super::*;
use crate::artifacts::ArtifactRef;
use std::collections::BTreeMap;

fn port(role: &str, schema: &str) -> crate::OperationPort {
    crate::OperationPort {
        role: role.into(),
        schema: schema.into(),
        required: true,
        value: None,
    }
}

fn op(id: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: "test".into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| port(role, schema))
            .collect(),
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

fn value(name: &str, schema: &str) -> NamedValue {
    NamedValue {
        name: name.into(),
        schema: schema.into(),
    }
}

fn targets(items: &[&str]) -> Vec<String> {
    items.iter().map(|item| (*item).into()).collect()
}

#[test]
fn two_upstream_routes_to_the_same_terminal_are_enumerated() {
    let ops = vec![
        op("upstream.from_left", &[("left", "s.left")], "s.upstream"),
        op("upstream.from_right", &[("right", "s.right")], "s.upstream"),
        op(
            "terminal.consume",
            &[("upstream", "s.upstream")],
            "s.terminal",
        ),
    ];
    let result = enumerate(
        &ops,
        &[
            value("left_value", "s.left"),
            value("right_value", "s.right"),
        ],
        &targets(&["s.terminal"]),
        &[],
        8,
        4,
    )
    .unwrap();

    assert_eq!(result.routes.len(), 2, "{result:?}");
    assert_eq!(result.targets[0].route_count, 2);
    assert_ne!(result.routes[0].id, result.routes[1].id);
    assert!(result
        .routes
        .iter()
        .all(|route| route.target == "s.terminal"));
    assert!(result.routes.iter().all(|route| route.plan.id == route.id));
    assert!(result
        .routes
        .iter()
        .all(|route| plan_violations(&route.plan).is_empty()));
}

#[test]
fn failed_target_does_not_remove_a_route_for_another_target() {
    let ops = vec![op("make.good", &[("x", "s.input")], "s.good")];
    let result = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.missing", "s.good"]),
        &[],
        8,
        2,
    )
    .unwrap();

    assert_eq!(result.targets[0].target, "s.missing");
    assert_eq!(result.targets[0].route_count, 0);
    assert!(!result.targets[0].gaps.is_empty());
    assert_eq!(result.targets[1].route_count, 1);
    assert_eq!(result.routes.len(), 1);
    assert_eq!(result.routes[0].target, "s.good");
}

#[test]
fn missing_required_input_is_preserved_as_a_target_gap() {
    let ops = vec![op(
        "needs.parameter",
        &[("parameter", "s.parameter")],
        "s.result",
    )];
    let result = enumerate(&ops, &[], &targets(&["s.result"]), &[], 2, 1).unwrap();

    assert!(result.routes.is_empty());
    assert_eq!(result.targets[0].gaps[0].kind, GapKind::IncompletePlan);
    assert!(result.targets[0].gaps[0]
        .missing
        .contains(&"s.result".into()));
    let diagnostics = format!("{:?}", result.targets[0].gaps[0].diagnostics);
    assert!(diagnostics.contains("s.parameter"), "{diagnostics}");
}

#[test]
fn ambiguous_same_schema_values_do_not_create_a_route() {
    let ops = vec![op("pick.unnamed", &[("operand", "s.number")], "s.result")];
    let result = enumerate(
        &ops,
        &[value("first", "s.number"), value("second", "s.number")],
        &targets(&["s.result"]),
        &[],
        2,
        1,
    )
    .unwrap();

    assert!(result.routes.is_empty());
    let diagnostics = format!("{:?}", result.targets[0].gaps[0].diagnostics);
    assert!(diagnostics.contains("ambiguous"), "{diagnostics}");
    assert!(diagnostics.contains("first, second"), "{diagnostics}");
}

#[test]
fn max_solves_is_shared_and_reports_every_unsearched_branch() {
    let ops = vec![
        op("make.a", &[("x", "s.input")], "s.a"),
        op("make.b", &[("x", "s.input")], "s.b"),
    ];
    let result = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.a", "s.b"]),
        &[],
        1,
        2,
    )
    .unwrap();

    assert_eq!(result.solves, 1);
    assert_eq!(
        result
            .targets
            .iter()
            .map(|target| target.solves)
            .sum::<usize>(),
        1
    );
    assert_eq!(result.routes.len(), 1);
    assert!(result.truncated);
    assert_eq!(result.targets[1].unsearched, vec![Vec::<String>::new()]);
    assert!(result.targets[1].gaps.is_empty());
    let fair = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.a", "s.b"]),
        &[],
        2,
        2,
    )
    .unwrap();
    assert_eq!(fair.routes.len(), 2, "first tries precede either retry");
    assert!(fair.targets.iter().all(|t| t.solves == 1));
}

#[test]
fn max_routes_is_per_target_and_zero_budget_is_explicit() {
    let ops = vec![
        op("make.a1", &[("x", "s.input")], "s.a"),
        op("make.a2", &[("x", "s.other")], "s.a"),
        op("make.b", &[("x", "s.input")], "s.b"),
    ];
    let result = enumerate(
        &ops,
        &[value("input", "s.input"), value("other", "s.other")],
        &targets(&["s.a", "s.b"]),
        &[],
        8,
        1,
    )
    .unwrap();

    assert_eq!(result.targets[0].route_count, 1);
    assert_eq!(result.targets[1].route_count, 1);
    assert_eq!(result.routes.len(), 2);

    let zero = enumerate(&ops, &[], &targets(&["s.a"]), &[], 0, 1).unwrap();
    assert_eq!(zero.solves, 0);
    assert!(zero.routes.is_empty());
    assert!(zero.truncated);
    assert_eq!(zero.targets[0].unsearched, vec![Vec::<String>::new()]);
}

#[test]
fn hard_exclusion_stays_fixed_and_renamed_inputs_change_route_identity() {
    let ops = vec![
        op("make.first", &[("x", "s.input")], "s.result"),
        op("make.second", &[("x", "s.input")], "s.result"),
        op("unused.producer", &[("x", "s.input")], "s.unused"),
    ];
    let first = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.result"]),
        &[],
        6,
        1,
    )
    .unwrap();
    let renamed = enumerate(
        &ops,
        &[value("renamed_seed", "s.input")],
        &targets(&["s.result"]),
        &[],
        6,
        1,
    )
    .unwrap();
    assert_ne!(first.routes[0].id, renamed.routes[0].id);
    let unchanged = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.result"]),
        &["unused.producer".into()],
        1,
        4,
    )
    .unwrap();
    assert_eq!(first.routes[0].id, unchanged.routes[0].id);

    let excluded = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.result"]),
        &["make.first".into()],
        4,
        4,
    )
    .unwrap();
    assert_eq!(excluded.excluded, vec!["make.first"]);
    assert_eq!(excluded.routes.len(), 1);
    assert_eq!(excluded.routes[0].plan.nodes[0].operation, "make.second");
}

#[test]
fn ungrounded_zero_input_root_is_a_gap_not_a_new_collaboration() {
    let ops = vec![op("invent.root", &[], "s.result")];
    let result = enumerate(&ops, &[], &targets(&["s.result"]), &[], 3, 1).unwrap();

    assert!(result.routes.is_empty());
    assert_eq!(result.targets[0].gaps[0].kind, GapKind::UngroundedRoot);
}

#[test]
fn cycles_are_not_routes_and_repeated_same_dag_is_not_a_new_route() {
    let cyclic = vec![
        op("cycle.x", &[("y", "s.y")], "s.x"),
        op("cycle.y", &[("x", "s.x")], "s.y"),
    ];
    let cycle_result = enumerate(
        &cyclic,
        &[value("seed", "s.seed")],
        &targets(&["s.x"]),
        &[],
        8,
        4,
    )
    .unwrap();
    assert!(cycle_result.routes.is_empty());

    // Excluding either node of the first route yields the *same* direct DAG.
    let ops = vec![
        op("make.middle", &[("x", "s.input")], "s.middle"),
        op("a.terminal", &[("middle", "s.middle")], "s.terminal"),
        op("b.direct", &[("x", "s.input")], "s.terminal"),
    ];
    let result = enumerate(
        &ops,
        &[value("seed", "s.input")],
        &targets(&["s.terminal"]),
        &[],
        8,
        4,
    )
    .unwrap();
    assert_eq!(result.solves, 5);
    assert!(!result.truncated);
    assert_eq!(result.routes.len(), 2);
    assert_eq!(result.targets[0].route_count, 2);
    assert_eq!(result.cost.route_nodes, 3);
    assert_eq!(result.cost.route_edges, 3);
    assert_eq!(result.cost.operation_specs_submitted, 9);
    assert_eq!(result.routes[0].plan.nodes.len(), 2);
    assert_eq!(result.routes[1].plan.nodes[0].operation, "b.direct");
}

#[test]
fn topology_renumbering_does_not_split_a_route_and_target_schema_does() {
    let input = [value("seed", "s.input")];
    // Opposite port visitation order swaps the local ids of the two prerequisites.
    let mut ops = vec![
        op("left", &[("x", "s.input")], "s.left"),
        op("right", &[("x", "s.input")], "s.right"),
        op("join", &[("l", "s.left"), ("r", "s.right")], "s.out/1"),
    ];
    let a = enumerate(&ops, &input, &targets(&["s.out/1"]), &[], 1, 1).unwrap();
    ops[2].inputs.reverse();
    let b = enumerate(&ops, &input, &targets(&["s.out/1"]), &[], 1, 1).unwrap();
    assert_ne!(a.routes[0].plan.nodes, b.routes[0].plan.nodes);
    assert_eq!(a.routes[0].id, b.routes[0].id);
    // Same operation ids, bindings and shape across surfaces; different target.
    ops[2].output_schema = "s.out-1".into();
    let c = enumerate(&ops, &input, &targets(&["s.out-1"]), &[], 1, 1).unwrap();
    assert_ne!(a.routes[0].id, c.routes[0].id);
}

#[test]
fn target_already_held_is_reported_not_counted_as_a_new_route() {
    let ops = vec![op("make.target", &[("x", "s.input")], "s.target")];
    let result = enumerate(
        &ops,
        &[value("held_target", "s.target"), value("seed", "s.input")],
        &targets(&["s.target"]),
        &[],
        4,
        2,
    )
    .unwrap();

    assert!(result.routes.is_empty());
    assert_eq!(result.solves, 0);
    assert_eq!(result.targets[0].already_held, vec!["held_target"]);
    assert!(result.targets[0].gaps.is_empty());
}

fn artifact(schema: &str) -> ArtifactRef {
    ArtifactRef {
        schema: schema.into(),
        kind: "fixture".into(),
        level: "L2".into(),
        precision: None,
        digest: format!("sha256:{}", "a".repeat(64)),
        id: "run-1".into(),
    }
}

#[test]
fn held_input_reference_counts_as_already_held_and_claims_no_route() {
    let ops = vec![op("make.target", &[("x", "s.input")], "s.target")];
    let held = BTreeMap::from([("held_ref".to_string(), artifact("s.target"))]);
    let result = enumerate_with_held(
        &ops,
        &[value("seed", "s.input")],
        &held,
        &targets(&["s.target"]),
        &[],
        4,
        2,
    )
    .unwrap();

    assert!(result.routes.is_empty(), "{result:?}");
    assert_eq!(result.solves, 0);
    assert_eq!(result.targets[0].already_held, vec!["held_ref"]);
    assert!(result.targets[0].gaps.is_empty());
}
