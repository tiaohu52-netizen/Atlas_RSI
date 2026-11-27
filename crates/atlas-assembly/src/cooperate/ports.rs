//! The catalog projection and preflight used by both the CLI and cooperation.

use crate::{Availability, Catalog, Operation, SharedNode, SharedPlan, TypedValue};
use atlas_capability::{
    CapabilityPlan, OperationConstraint, OperationPort, OperationSpec, SCHEMA_CAPABILITY_PLAN,
};
use std::collections::{BTreeMap, BTreeSet};

fn validate_constraints(op: &Operation) -> Result<(), String> {
    for constraint in &op.constraints {
        if !atlas_capability::known_constraint_kind(&constraint.kind) {
            return Err(format!(
                "operation `{}` 声明了未知跨端口约束 `{}`", op.id, constraint.kind
            ));
        }
        for role in &constraint.ports {
            if !op.inputs.iter().any(|port| port.name == *role) {
                return Err(format!(
                    "operation `{}` 的约束 `{}` 引用了未声明端口 `{role}`", op.id, constraint.kind
                ));
            }
        }
    }
    Ok(())
}

/// Project the full catalog, not just executable operations, onto planner ports.
pub fn operation_specs(catalog: &Catalog) -> Result<Vec<OperationSpec>, String> {
    catalog.operations().into_iter().map(operation_spec).collect()
}

pub(super) fn operation_spec(op: Operation) -> Result<OperationSpec, String> {
    validate_constraints(&op)?;
    Ok(OperationSpec {
        id: op.id,
        component: op.component,
        inputs: op.inputs.into_iter().map(|port| OperationPort {
            role: port.name,
            schema: port.schema,
            required: port.required,
            value: None,
        }).collect(),
        constraints: op.constraints.into_iter().map(|c| OperationConstraint {
            kind: c.kind,
            ports: c.ports,
        }).collect(),
        output_schema: op.output.schema,
        read_only: op.read_only,
        deterministic: op.deterministic,
    })
}

/// Check every edge and producer declaration against the catalog that will execute it.
/// In particular, agreeing *within* a plan on a forged output schema is not enough.
pub fn validate_plan_ports(plans: &[CapabilityPlan], catalog: &Catalog) -> Result<(), String> {
    for plan in plans {
        let inputs: BTreeMap<_, _> = plan.inputs.iter()
            .map(|i| (i.name.as_str(), i.schema.as_str())).collect();
        let nodes: BTreeMap<_, _> = plan.nodes.iter()
            .map(|n| (n.id.as_str(), n.output_schema.as_str())).collect();
        for node in &plan.nodes {
            let context = format!("plan `{}` node `{}`（{}）", plan.id, node.id, node.operation);
            let op = catalog.operation(&node.operation)
                .ok_or_else(|| format!("{context} 的 operation 不在 Catalog；不执行"))?;
            if !op.read_only {
                return Err(format!("{context} 不是只读 operation；不执行"));
            }
            if !op.deterministic {
                return Err(format!("{context} 不是确定性 operation；不执行"));
            }
            if op.availability != Availability::Ready {
                let reason = op.missing.as_deref().unwrap_or("enable the component feature or backend");
                return Err(format!("{context} 当前不可用：{reason}；不执行"));
            }
            if op.output.schema != node.output_schema {
                return Err(format!(
                    "{context} 声明输出 {}，当前 operation 输出 {}；不执行",
                    node.output_schema, op.output.schema
                ));
            }
            for port in &op.inputs {
                if port.required && !node.inputs.contains_key(&port.name) {
                    return Err(format!("{context} 缺 required 端口 `{}: {}`；不执行", port.name, port.schema));
                }
            }
            for (role, source) in &node.inputs {
                let port = op.inputs.iter().find(|p| p.name == *role)
                    .ok_or_else(|| format!("{context} 有未声明端口 `{role}`；不执行"))?;
                let actual = source.strip_prefix("input:").and_then(|id| inputs.get(id))
                    .or_else(|| source.strip_prefix("cell:").and_then(|id| nodes.get(id)))
                    .ok_or_else(|| format!("{context} 端口 `{role}` 的源 `{source}` 无法解析；不执行"))?;
                if *actual != port.schema {
                    return Err(format!("{context} 端口 `{role}` 期望 {}，实际 {actual}；不执行", port.schema));
                }
            }
            validate_constraints(op).map_err(|reason| format!("{context}：{reason}；不执行"))?;
            let bound: BTreeSet<String> = node.inputs.keys().cloned().collect();
            for c in &op.constraints {
                if !atlas_capability::kind_holds(&c.kind, &c.ports, &bound) {
                    return Err(format!(
                        "{context} 违反跨端口约束 `{}`（{}）；不执行", c.kind, c.ports.join("、")
                    ));
                }
            }
        }
    }
    Ok(())
}

/// Lower a complete, structurally valid producer plan to executable, typed cells.
/// Already-held inputs have no producer and must not become a synthetic evaluation.
pub fn shared_plan_from(
    plan: &CapabilityPlan,
    globals: &BTreeMap<String, TypedValue>,
) -> Result<SharedPlan, String> {
    if plan.schema != SCHEMA_CAPABILITY_PLAN {
        return Err(format!("plan schema 必须是 {SCHEMA_CAPABILITY_PLAN}，得到 {}", plan.schema));
    }
    if !plan.complete {
        return Err(format!("capability plan 不完整，缺：{}", plan.missing.join("、")));
    }
    let errors = atlas_capability::plan_violations(plan);
    if !errors.is_empty() {
        return Err(format!("capability plan 不合约：{}", errors.join("；")));
    }
    let mut bound_globals = BTreeMap::new();
    for input in &plan.inputs {
        let value = globals.get(&input.name)
            .ok_or_else(|| format!("plan `{}` 缺少输入 `{}`（{}）", plan.id, input.name, input.schema))?;
        if value.schema != input.schema {
            return Err(format!("输入 `{}` 期望 {}，实际 {}", input.name, input.schema, value.schema));
        }
        bound_globals.insert(input.name.clone(), value.clone());
    }
    let nodes = plan.nodes.iter().map(|node| SharedNode {
        id: node.id.clone(),
        operation: node.operation.clone(),
        kind: crate::shared_plan::NODE_KIND_CATALOG.into(),
        effect: "read".into(),
        inputs: node.inputs.iter().map(|(role, source)| {
            let source = match source.strip_prefix("input:") {
                Some(name) => format!("global:{name}"),
                None => source.clone(), // plan_violations already checked cell:<earlier node>.
            };
            (role.clone(), source)
        }).collect(),
        semantic_key: node.semantic_key.clone(),
        semantic: None,
        output_schema: node.output_schema.clone(),
    }).collect();
    let roots = plan.roots.iter().map(|root| {
        root.strip_prefix("cell:").map(str::to_owned)
            .ok_or_else(|| format!("root `{root}` 已经是输入值，没有可执行的 producer"))
    }).collect::<Result<_, _>>()?;
    Ok(SharedPlan {
        schema: crate::shared_plan::SCHEMA_SHARED_PLAN.into(),
        id: plan.id.clone(),
        globals: bound_globals,
        nodes,
        derivations: Vec::new(),
        roots,
    })
}
