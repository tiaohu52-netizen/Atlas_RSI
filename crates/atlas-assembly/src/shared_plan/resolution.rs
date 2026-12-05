//! 节点输入装配与拓扑序：按 global/cell 规则解析来源，只装配不执行。

use super::*;

/// 一个节点输入解析结果：要么装配完成，要么具名阻塞。
pub(super) enum InputResolution {
    /// 全部输入已按既有规则解析。
    Resolved {
        /// 角色 -> 类型化值。
        values: BTreeMap<String, TypedValue>,
        /// 角色 -> 参与缓存键的来源标记。
        source_keys: BTreeMap<String, String>,
    },
    /// 无法装配输入，携带具名原因。
    Blocked(String),
}

/// 按既有 `global:<name>` / `cell:<id>` 规则装配一个节点的输入。
///
/// 与运行器原有内联逻辑逐字一致：缺 global、依赖未就绪、global override
/// schema 不符都返回 `Blocked`；依赖缺输出或键、摘要失败返回 `Err`，整轮失败。
/// 该函数只装配输入，不执行任何操作。
pub(super) fn resolve_inputs(
    node: &SharedNode,
    plan: &SharedPlan,
    overrides: &BTreeMap<String, TypedValue>,
    steps: &BTreeMap<String, SharedStepResult>,
    key_by_node: &BTreeMap<String, String>,
) -> Result<InputResolution, String> {
    let mut inputs = BTreeMap::new();
    let mut source_keys = BTreeMap::new();
    for (role, source) in &node.inputs {
        if let Some(name) = source.strip_prefix("global:") {
            match plan.globals.get(name) {
                Some(declared) => match overrides.get(name) {
                    Some(value) if value.schema != declared.schema => {
                        return Ok(InputResolution::Blocked(format!(
                            "global `{name}` override schema {} does not match declared {}",
                            value.schema, declared.schema
                        )));
                    }
                    Some(value) => {
                        source_keys.insert(
                            role.clone(),
                            format!("global:{name}:{}", digest_json(value)?),
                        );
                        inputs.insert(role.clone(), value.clone());
                    }
                    None => {
                        source_keys.insert(
                            role.clone(),
                            format!("global:{name}:{}", digest_json(declared)?),
                        );
                        inputs.insert(role.clone(), declared.clone());
                    }
                },
                None => return Ok(InputResolution::Blocked(format!("missing global `{name}`"))),
            }
        } else if let Some(dep) = source.strip_prefix("cell:") {
            match steps.get(dep) {
                Some(result) if matches!(result.status.as_str(), "ready" | "cached") => {
                    let value = result
                        .output
                        .clone()
                        .ok_or_else(|| format!("ready dependency `{dep}` lacks output"))?;
                    let dep_key = key_by_node
                        .get(dep)
                        .cloned()
                        .ok_or_else(|| format!("dependency `{dep}` lacks cache key"))?;
                    source_keys.insert(role.clone(), format!("cell:{dep}:{dep_key}"));
                    inputs.insert(role.clone(), value);
                }
                other => {
                    return Ok(InputResolution::Blocked(format!(
                        "dependency `{dep}` is {}",
                        other
                            .map(|result| result.status.as_str())
                            .unwrap_or("absent")
                    )))
                }
            }
        }
    }
    Ok(InputResolution::Resolved {
        values: inputs,
        source_keys,
    })
}

fn cell_deps(node: &SharedNode) -> Result<Vec<String>, String> {
    let mut deps = BTreeSet::new();
    for source in node.inputs.values() {
        if let Some(id) = source.strip_prefix("cell:") {
            if id.is_empty() {
                return Err(format!("node {} has an empty cell reference", node.id));
            }
            deps.insert(id.to_string());
        } else if !source.starts_with("global:") {
            return Err(format!(
                "node {} input `{}` must be global:<name> or cell:<id>",
                node.id, source
            ));
        }
    }
    Ok(deps.into_iter().collect())
}

pub(super) fn ordering(plan: &SharedPlan, roots: &[String]) -> Result<Vec<String>, String> {
    let nodes: BTreeMap<&str, &SharedNode> = plan
        .nodes
        .iter()
        .map(|node| (node.id.as_str(), node))
        .collect();
    if nodes.len() != plan.nodes.len() {
        return Err("duplicate node id".into());
    }
    let mut done = BTreeSet::new();
    let mut temp = BTreeSet::new();
    let mut order = Vec::new();
    fn visit(
        id: &str,
        nodes: &BTreeMap<&str, &SharedNode>,
        done: &mut BTreeSet<String>,
        temp: &mut BTreeSet<String>,
        order: &mut Vec<String>,
    ) -> Result<(), String> {
        if done.contains(id) {
            return Ok(());
        }
        let node = nodes
            .get(id)
            .ok_or_else(|| format!("unknown node `{id}`"))?;
        if !temp.insert(id.to_string()) {
            return Err(format!("cycle at node `{id}`"));
        }
        for dep in cell_deps(node)? {
            visit(&dep, nodes, done, temp, order)?;
        }
        temp.remove(id);
        done.insert(id.to_string());
        order.push(id.to_string());
        Ok(())
    }
    for root in roots {
        visit(root, &nodes, &mut done, &mut temp, &mut order)?;
    }
    Ok(order)
}

