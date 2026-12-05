//! 统一入口的输入端口校验：必填、schema、端口声明与跨端口约束。

use super::*;

pub(super) fn validate_inputs(
    operation: &Operation,
    inputs: &BTreeMap<String, crate::TypedValue>,
) -> Result<(), crate::OperationResult> {
    for port in &operation.inputs {
        if port.required && !inputs.contains_key(&port.name) {
            return Err(crate::adapters::adapter::failure(
                operation,
                ResultStatus::NeedsInput,
                "needs_input",
                &port.name,
                format!("missing required `{}`", port.name),
                "bind a typed input or preserve the missing result",
            ));
        }
        if let Some(input) = inputs.get(&port.name) {
            if input.schema != port.schema {
                return Err(crate::adapters::adapter::failure(
                    operation,
                    ResultStatus::Error,
                    "schema_mismatch",
                    &port.name,
                    format!("expected {}, got {}", port.schema, input.schema),
                    "use the declared schema or an explicit, validated adapter/transport",
                ));
            }
        }
    }
    for name in inputs.keys() {
        if !operation.inputs.iter().any(|port| &port.name == name) {
            return Err(crate::adapters::adapter::failure(
                operation,
                ResultStatus::Error,
                "unknown_input",
                name,
                "input is not declared by this operation",
                "remove the binding or update the operation contract",
            ));
        }
    }
    // T2-15：跨端口约束在统一入口重查（与规划器同一实现），
    // exactly_one 类操作不得被双绑定或空绑定放行到组件内部。
    let bound: std::collections::BTreeSet<String> = inputs.keys().cloned().collect();
    if !atlas_assembly_contract::port_constraints_hold(&operation.constraints, &bound) {
        let detail = operation
            .constraints
            .iter()
            .filter(|constraint| {
                !atlas_assembly_contract::port_kind_holds(
                    &constraint.kind,
                    &constraint.ports,
                    &bound,
                )
            })
            .map(|constraint| format!("{}({})", constraint.kind, constraint.ports.join(",")))
            .collect::<Vec<_>>()
            .join("; ");
        return Err(crate::adapters::adapter::failure(
            operation,
            ResultStatus::Error,
            "constraint_violated",
            "inputs",
            format!("cross-port constraint violated: {detail}"),
            "bind exactly the roles the declared constraints require",
        ));
    }
    Ok(())
}
