//! Static validation of composition bindings against the installed catalog.
//!
//! Registration-time checks mirror the execution-time resolver: every binding
//! must name a declared port, declare the port's schema, and resolve to a
//! global input or a step in the same DAG. Step order is not an input here;
//! the composer deliberately supports consumers before producers, so only
//! unresolvable references and cycles are rejected.

use crate::{Catalog, CompositionDefinition, InputValue, Operation, Port};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn validate(definition: &CompositionDefinition, catalog: &Catalog) -> Vec<String> {
    let mut errors = Vec::new();
    let operations: BTreeMap<&str, Operation> = definition
        .steps
        .iter()
        .filter_map(|step| {
            catalog
                .operation(&step.operation)
                .cloned()
                .map(|operation| (step.id.as_str(), operation))
        })
        .collect();
    let globals: BTreeMap<&str, &Port> = definition
        .inputs
        .iter()
        .map(|port| (port.name.as_str(), port))
        .collect();
    let step_ids: BTreeSet<&str> = definition
        .steps
        .iter()
        .map(|step| step.id.as_str())
        .collect();

    let mut edges: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for step in &definition.steps {
        if let Some(operation) = operations.get(step.id.as_str()) {
            for (name, binding) in &step.inputs {
                match operation.inputs.iter().find(|port| port.name == *name) {
                    Some(port) => {
                        let declared = binding.declared_schema();
                        if declared != port.schema {
                            errors.push(format!(
                                "step `{}` 的输入 `{}` 声明 schema {}，operation `{}` 端口要求 {}",
                                step.id, name, declared, step.operation, port.schema
                            ));
                        }
                    }
                    None => errors.push(format!(
                        "step `{}` 的输入 `{}` 不在 operation `{}` 的端口声明中",
                        step.id, name, step.operation
                    )),
                }
            }
            for port in &operation.inputs {
                if port.required && !step.inputs.contains_key(&port.name) {
                    errors.push(format!(
                        "step `{}` 缺少 operation `{}` 的必需输入 `{}`",
                        step.id, step.operation, port.name
                    ));
                }
            }
        }

        let mut dependencies = BTreeSet::new();
        for binding in step.inputs.values() {
            check_binding(
                &step.id,
                binding,
                &globals,
                &step_ids,
                &operations,
                &mut dependencies,
                &mut errors,
            );
        }
        edges.insert(step.id.as_str(), dependencies);
    }

    if let Some(cycle) = find_cycle(&edges) {
        errors.push(format!("组合包含循环依赖：{}", cycle.join(" -> ")));
    }
    if let Some(typed) = &definition.typed_output {
        match operations.get(typed.step.as_str()) {
            Some(operation) if operation.output.schema != typed.schema => errors.push(format!(
                "typed_output 声明 step `{}` 输出 {}，但该 operation 实际输出 {}",
                typed.step, typed.schema, operation.output.schema
            )),
            Some(_) => {}
            None if step_ids.contains(typed.step.as_str()) => errors.push(format!(
                "typed_output step `{}` 的 operation 不在当前 catalog，类型化输出无法核对",
                typed.step
            )),
            None => errors.push(format!(
                "typed_output step `{}` 不是组合里已声明的 step",
                typed.step
            )),
        }
    }
    errors
}

fn check_binding<'a>(
    step_id: &str,
    binding: &InputValue,
    globals: &BTreeMap<&str, &Port>,
    step_ids: &BTreeSet<&'a str>,
    operations: &BTreeMap<&str, Operation>,
    dependencies: &mut BTreeSet<&'a str>,
    errors: &mut Vec<String>,
) {
    match binding {
        InputValue::Named { name, schema } => {
            if let Some(port) = globals.get(name.as_str()) {
                if port.schema != *schema {
                    errors.push(format!(
                        "step `{step_id}` 的输入引用全局 `{name}` 声明 schema {schema}，全局端口声明 {}",
                        port.schema
                    ));
                }
            } else if let Some(step) = step_ids.get(name.as_str()) {
                dependencies.insert(*step);
                if let Some(source) = operations.get(name.as_str()) {
                    if source.output.schema != *schema {
                        errors.push(format!(
                            "step `{step_id}` 的输入引用 step `{name}` 输出 schema {}，但声明为 {schema}",
                            source.output.schema
                        ));
                    }
                }
            } else {
                errors.push(format!(
                    "step `{step_id}` 的输入引用了未声明的名字 `{name}`：既不是全局输入，也不是组合内 step"
                ));
            }
        }
        InputValue::Step {
            step,
            pointer,
            schema,
        } => {
            let Some(source_step) = step_ids.get(step.as_str()) else {
                errors.push(format!(
                    "step `{step_id}` 的输入引用了未声明的 step `{step}`"
                ));
                return;
            };
            dependencies.insert(*source_step);
            if pointer.is_empty() {
                if let Some(source) = operations.get(step.as_str()) {
                    if source.output.schema != *schema {
                        errors.push(format!(
                            "step `{step_id}` 的输入引用 step `{step}` 整体输出 schema {}，但声明为 {schema}",
                            source.output.schema
                        ));
                    }
                }
            }
        }
        InputValue::Extract {
            source,
            pointer,
            schema,
        } => {
            check_binding(
                step_id,
                source,
                globals,
                step_ids,
                operations,
                dependencies,
                errors,
            );
            if pointer.is_empty() && source.declared_schema() != *schema {
                errors.push(format!(
                    "step `{step_id}` 的空指针 Extract 声明 schema {schema}，来源声明 {}",
                    source.declared_schema()
                ));
            }
        }
        InputValue::Inline { .. } | InputValue::Artifact { .. } | InputValue::Missing { .. } => {}
    }
}

fn find_cycle<'a>(edges: &'a BTreeMap<&'a str, BTreeSet<&'a str>>) -> Option<Vec<String>> {
    let mut done = BTreeSet::new();
    for node in edges.keys() {
        let mut stack = Vec::new();
        if let Some(cycle) = walk(node, edges, &mut stack, &mut done) {
            return Some(cycle);
        }
    }
    None
}

fn walk<'a>(
    node: &'a str,
    edges: &'a BTreeMap<&'a str, BTreeSet<&'a str>>,
    stack: &mut Vec<&'a str>,
    done: &mut BTreeSet<&'a str>,
) -> Option<Vec<String>> {
    if let Some(position) = stack.iter().position(|item| *item == node) {
        let mut cycle: Vec<String> = stack[position..]
            .iter()
            .map(|item| (*item).to_string())
            .collect();
        cycle.push(node.to_string());
        return Some(cycle);
    }
    if done.contains(node) {
        return None;
    }
    stack.push(node);
    if let Some(dependencies) = edges.get(node) {
        for dependency in dependencies {
            if let Some(cycle) = walk(dependency, edges, stack, done) {
                return Some(cycle);
            }
        }
    }
    stack.pop();
    done.insert(node);
    None
}
