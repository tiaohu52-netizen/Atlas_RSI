use super::*;
use crate::plan::OperationPort;

fn op(id: &str, component: &str, inputs: &[(&str, &str)], output: &str) -> OperationSpec {
    OperationSpec {
        id: id.into(),
        component: component.into(),
        inputs: inputs
            .iter()
            .map(|(role, schema)| OperationPort {
                role: role.to_string(),
                schema: schema.to_string(),
                required: true,
                value: None,
            })
            .collect(),
        constraints: Vec::new(),
        output_schema: output.into(),
        read_only: true,
        deterministic: true,
    }
}

#[test]
fn counts_links_external_inputs_and_terminal_outputs() {
    let ops = vec![
        op("a", "left", &[("x", "s.x")], "s.y"),
        op("b", "right", &[("y", "s.y")], "s.z"),
    ];
    let report = audit(&ops);
    assert_eq!(report.operations, 2);
    assert_eq!(report.schemas, 3);
    assert_eq!(report.direct_links, 1);
    assert_eq!(report.operations_with_consumed_output, 1);
    assert_eq!(report.operations_with_produced_input, 1);
    assert_eq!(report.components_with_cross_links, 2);
    assert_eq!(report.producerless_inputs, vec!["s.x"]);
    assert_eq!(report.unconsumed_outputs, vec!["s.z"]);
}

#[test]
fn reports_optional_ports_and_constraints() {
    let mut report_op = op(
        "report",
        "right",
        &[("role", "s.role"), ("extra", "s.extra")],
        "s.report",
    );
    report_op.inputs[1].required = false;
    report_op.constraints = vec![OperationConstraint {
        kind: "at_least_one".into(),
        ports: vec!["role".into(), "extra".into()],
    }];
    let facts = audit(&[report_op]);
    assert_eq!(facts.operations_with_optional_ports, 1);
    assert_eq!(facts.operations_with_constraints, 1);
    assert_eq!(facts.policy_operations.len(), 1);
    assert_eq!(facts.policy_operations[0].operation, "report");
    assert_eq!(facts.policy_operations[0].optional_ports, vec!["extra"]);
    assert_eq!(
        facts.policy_operations[0].constraints[0].kind,
        "at_least_one"
    );
}
