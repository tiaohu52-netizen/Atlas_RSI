//! 两契约的跨字段校验。
//!
//! JSON Schema 只保证字段形状；这里检查：
//! - id 唯一、非空；
//! - 每条引用都落到真实输入 / 节点 / 端口（grounding）；
//! - 节点图无环（DAG）；
//! - 输出单位与端口单位一致；
//! - 结果的状态与逐输出状态自洽，且测量身份逐字段回显计算包。
//!
//! 算子名**不做封闭校验**：词表开放，未知 op 是合法的算术，只是内部求值器
//! 不接（[`crate::evaluate`] 记 `needs_backend`）。把未知 op 判成违规，等于
//! 用 Atlas 当下的实现边界裁剪模型的表达能力。

use std::collections::{BTreeMap, BTreeSet};

use serde_json::Value;

use crate::contract::{Computation, ComputationOutput, NodePort};
use crate::SCHEMA_COMPUTATION;

mod result;

pub(crate) use result::{compare_port_identity, identity_violations};

impl Computation {
    /// 校验整包是否自洽；返回全部违规（空 = 通过）。
    ///
    /// = 结构校验（[`Self::contract_violations`]）+ 图级规则
    /// （[`Self::graph_violations`]：闭包、动作语义、边单位）。
    pub fn violations(&self) -> Vec<String> {
        let mut out = self.contract_violations();
        out.extend(
            self.graph_violations()
                .into_iter()
                .map(|item| item.to_string()),
        );
        out
    }

    /// 仅契约结构校验：id、引用 ground、DAG 无环、输出单位等于端口单位、
    /// 输出重复登记。图级规则不在这里，避免 `atlas check` 重复报告。
    pub fn contract_violations(&self) -> Vec<String> {
        let mut out = Vec::new();
        if let Err(message) = self.formula_library() {
            out.push(message);
        }
        if self.schema != SCHEMA_COMPUTATION {
            out.push(format!(
                "schema 必须是 `{SCHEMA_COMPUTATION}`，收到 `{}`；请写对版本或升级 Atlas",
                self.schema
            ));
        }
        check_id("id", &self.id, &mut out);

        // L0 对象：M / D / A / T / C。facet 开放；只查身份是否唯一、能否被引用。
        let mut object_ids = BTreeSet::new();
        for (index, object) in self.objects.iter().enumerate() {
            let at = format!("objects[{index}]");
            check_id(&format!("{at}.id"), &object.id, &mut out);
            if !object_ids.insert(object.id.as_str()) {
                out.push(format!("{at}.id `{}` 重复；对象 id 必须唯一", object.id));
            }
            if object
                .provenance
                .digest
                .as_deref()
                .is_some_and(|digest| digest.trim().is_empty())
            {
                out.push(format!(
                    "{at}.provenance.digest 是空字符串；删掉或给出真实指纹"
                ));
            }
            for key in object.identity.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.identity 含空 facet 名；请给出真实 facet"));
                }
            }
            for key in object.meta.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.meta 含空键名；请给出真实键"));
                }
            }
        }

        let mut input_ids = BTreeSet::new();
        for (index, input) in self.inputs.iter().enumerate() {
            let at = format!("inputs[{index}]");
            check_id(&format!("{at}.id"), &input.id, &mut out);
            if !input_ids.insert(input.id.as_str()) {
                out.push(format!("{at}.id `{}` 重复；输入 id 必须唯一", input.id));
            }
            if input.role.trim().is_empty() {
                out.push(format!(
                    "{at}.role 为空；请说明这份输入是什么（开放词表，未知角色也接受）"
                ));
            }
            for (field, value) in [
                ("uri", &input.uri),
                ("format", &input.format),
                ("fingerprint", &input.fingerprint),
            ] {
                if value
                    .as_deref()
                    .map(|text| text.trim().is_empty())
                    .unwrap_or(false)
                {
                    out.push(format!("{at}.{field} 是空字符串；删掉该字段或给出真实值"));
                }
            }
            if input.uri.is_none()
                && input.value.is_none()
                && input.object.is_none()
                && input.tensor.is_none()
                && !crate::slice_address::declares_payload(input)
            {
                out.push(format!(
                    "{at} 既没有 uri / value 也没有 object / tensor；输入必须能 ground 到真实数据、内联值、L0 对象、张量地址，或一份说明了载荷去向（value / digest / store）的切片声明（`meta.slice`）"
                ));
            }
            if let Some(tensor) = &input.tensor {
                out.extend(tensor.violations(&format!("{at}.tensor")));
            }
            if let Some(object) = &input.object {
                if object.trim().is_empty() {
                    out.push(format!(
                        "{at}.object 是空字符串；删掉该字段或给出 objects[].id"
                    ));
                } else if !object_ids.contains(object.as_str()) {
                    out.push(format!(
                        "{at}.object `{object}` 不存在；输入引用必须 ground 到 objects"
                    ));
                }
            }
            if input.value.is_some() && input.unit.is_none() {
                out.push(format!(
                    "{at} 有内联 value 但没有 unit；带值的输入必须说明单位"
                ));
            }
            if let Some(value) = &input.value {
                if !is_numeric_value(value) {
                    out.push(format!(
                        "{at}.value 含非数值；内联输入只接受数字或同构数字数组"
                    ));
                }
            }
            for key in input.meta.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.meta 含空键名；请给出真实键"));
                }
            }
        }

        let node_index: BTreeMap<&str, usize> = self
            .nodes
            .iter()
            .enumerate()
            .map(|(index, node)| (node.id.as_str(), index))
            .collect();
        let mut node_ids = BTreeSet::new();
        for (index, node) in self.nodes.iter().enumerate() {
            let at = format!("nodes[{index}]");
            check_id(&format!("{at}.id"), &node.id, &mut out);
            if !node_ids.insert(node.id.as_str()) {
                out.push(format!("{at}.id `{}` 重复；节点 id 必须唯一", node.id));
            }
            if node.op.trim().is_empty() {
                out.push(format!("{at}.op 为空；请给出算子名（开放词表）"));
            }
            check_ports(&at, node, &mut out);
            for (arg_index, arg) in node.args.iter().enumerate() {
                let arg_at = format!("{at}.args[{arg_index}]");
                if arg.port.trim().is_empty() {
                    out.push(format!("{arg_at}.port 为空；请给出操作数角色名"));
                }
                match (
                    arg.input.as_deref(),
                    arg.node.as_deref(),
                    arg.object.as_deref(),
                ) {
                    (Some(id), None, None) => {
                        if id.trim().is_empty() {
                            out.push(format!(
                                "{arg_at}.input 是空字符串；给出输入 id 或改用 node / object"
                            ));
                        } else if !input_ids.contains(id) {
                            out.push(format!(
                                "{arg_at}.input `{id}` 不存在；引用必须 ground 到 inputs"
                            ));
                        }
                        if !arg.output.trim().is_empty() {
                            out.push(format!(
                                "{arg_at}.output `{}` 不能用于 input 引用；输入没有输出端口",
                                arg.output
                            ));
                        }
                    }
                    (None, Some(id), None) => {
                        if id.trim().is_empty() {
                            out.push(format!(
                                "{arg_at}.node 是空字符串；给出节点 id 或改用 input / object"
                            ));
                        } else if id == node.id {
                            out.push(format!("{arg_at}.node 引用了自己；算术图不能自环"));
                        } else if let Some(target) = node_index.get(id) {
                            let target = &self.nodes[*target];
                            if resolve_port(target, &arg.output).is_none() {
                                out.push(format!(
                                    "{arg_at}.node `{id}` 上没有端口 `{}`；可用端口：{}",
                                    display_port(&arg.output),
                                    port_names(target)
                                ));
                            }
                        } else {
                            out.push(format!(
                                "{arg_at}.node `{id}` 不存在；引用必须 ground 到 nodes"
                            ));
                        }
                    }
                    (None, None, Some(id)) => {
                        if id.trim().is_empty() {
                            out.push(format!(
                                "{arg_at}.object 是空字符串；给出对象 id 或改用 input / node"
                            ));
                        } else if !object_ids.contains(id) {
                            out.push(format!(
                                "{arg_at}.object `{id}` 不存在；对象引用必须 ground 到 objects"
                            ));
                        }
                        if !arg.output.trim().is_empty() {
                            out.push(format!(
                                "{arg_at}.output `{}` 不能用于 object 引用；对象没有输出端口",
                                arg.output
                            ));
                        }
                    }
                    (None, None, None) => out.push(format!(
                        "{arg_at} 既没有 input / node 也没有 object；操作数必须 ground"
                    )),
                    (input, node, object) => out.push(format!(
                        "{arg_at} 同时引用了多个来源（input={} / node={} / object={}）；一次操作数只能引用一个来源",
                        input.unwrap_or("-"),
                        node.unwrap_or("-"),
                        object.unwrap_or("-")
                    )),
                }
                for key in arg.meta.keys() {
                    if key.trim().is_empty() {
                        out.push(format!("{arg_at}.meta 含空键名；请给出真实键"));
                    }
                }
            }
            for key in node.params.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.params 含空键名；请给出真实参数名"));
                }
            }
            for key in node.meta.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.meta 含空键名；请给出真实键"));
                }
            }
        }
        if self.nodes.is_empty() {
            out.push("nodes 为空；一盘算术至少要有一个节点".to_string());
        } else if let Some(cycle) = cycle_nodes(&self.nodes, &node_index) {
            out.push(format!(
                "节点引用成环（涉及：{}）；算术必须是 DAG，请断开环",
                cycle.join(" / ")
            ));
        }

        let mut output_ids = BTreeSet::new();
        let mut consumed = BTreeSet::new();
        for (index, output) in self.outputs.iter().enumerate() {
            let at = format!("outputs[{index}]");
            check_id(&format!("{at}.id"), &output.id, &mut out);
            if !output_ids.insert(output.id.as_str()) {
                out.push(format!("{at}.id `{}` 重复；输出 id 必须唯一", output.id));
            }
            if output.quantity.trim().is_empty() {
                out.push(format!(
                    "{at}.quantity 为空；测量身份必须带量名（开放词表）"
                ));
            }
            // 空 pathway 是合法值（= 模型级 / 与通路无关）；空 estimator 不是。
            if output
                .estimator
                .as_deref()
                .is_some_and(|estimator| estimator.trim().is_empty())
            {
                out.push(format!(
                    "{at}.estimator 是空字符串；删掉该字段（取端口口径）或给出真实估计器"
                ));
            }
            for (field, reference) in [
                ("model", &output.model),
                ("corpus", &output.corpus),
                ("condition", &output.condition),
                ("variable", &output.variable),
                ("task", &output.task),
            ] {
                if let Some(id) = reference {
                    if id.trim().is_empty() {
                        out.push(format!("{at}.{field} 是空字符串；删掉该字段或给出对象 id"));
                    } else if !object_ids.contains(id.as_str()) && !input_ids.contains(id.as_str())
                    {
                        out.push(format!(
                            "{at}.{field} `{id}` 不存在；测量身份的引用必须 ground 到 objects 或 inputs"
                        ));
                    }
                }
            }
            if output
                .frame
                .as_deref()
                .is_some_and(|frame| frame.trim().is_empty())
            {
                out.push(format!("{at}.frame 是空字符串；删掉该字段或给出帧 id"));
            }
            // 参照 / 不确定性的单位核对用**解析后**的单位：输出可以省略单位，
            // 由端口补齐；这里比较的是最终身份，不是声明字段。
            let resolved_unit = output.unit.clone().or_else(|| {
                node_index
                    .get(output.node.as_str())
                    .map(|target| &self.nodes[*target])
                    .and_then(|node| resolve_port(node, &output.port))
                    .map(|port| port.identity.unit.clone())
            });
            if let (Some(reference), Some(unit)) = (&output.reference, &resolved_unit) {
                out.extend(reference.violations(unit, &format!("{at}.reference")));
            }
            if let (Some(uncertainty), Some(unit)) = (&output.uncertainty, &resolved_unit) {
                out.extend(uncertainty.violations(unit, &format!("{at}.uncertainty")));
            }
            match node_index.get(output.node.as_str()) {
                None => out.push(format!(
                    "{at}.node `{}` 不存在；输出必须引用已声明节点",
                    output.node
                )),
                Some(target) => {
                    let node = &self.nodes[*target];
                    match resolve_port(node, &output.port) {
                        None => out.push(format!(
                            "{at} 引用节点 `{}` 的端口 `{}`，但该端口不存在；可用端口：{}",
                            output.node,
                            display_port(&output.port),
                            port_names(node)
                        )),
                        Some(port) => {
                            if let Some(unit) = &output.unit {
                                if *unit != port.identity.unit {
                                    out.push(format!(
                                        "{at}.unit `{}` 与被取端口 `{}` 的单位 `{}` 不一致；输出单位必须如实",
                                        unit.as_str(),
                                        port.name,
                                        port.identity.unit.as_str()
                                    ));
                                }
                            }
                            compare_port_identity(&at, &port.identity, output, &mut out);
                            let key = format!("{}::{}", node.id, port.name);
                            if !consumed.insert(key) {
                                out.push(format!(
                                    "{at} 与前面的输出重复登记节点 `{}` 端口 `{}`；同一端口只登记一次",
                                    node.id, port.name
                                ));
                            }
                        }
                    }
                }
            }
            for key in output.meta.keys() {
                if key.trim().is_empty() {
                    out.push(format!("{at}.meta 含空键名；请给出真实键"));
                }
            }
        }
        if self.outputs.is_empty() {
            out.push("outputs 为空；一盘算术至少要登记一个测量输出".to_string());
        }

        out
    }

    /// 解析一个输出实际指向的端口（校验通过时必然存在）。
    pub fn output_port(&self, output: &ComputationOutput) -> Option<&NodePort> {
        let node = self.nodes.iter().find(|node| node.id == output.node)?;
        resolve_port(node, &output.port)
    }
            }

fn check_ports(at: &str, node: &crate::contract::ComputationNode, out: &mut Vec<String>) {
    if node.outputs.is_empty() {
        out.push(format!("{at}.outputs 为空；节点至少声明一个输出端口"));
        return;
    }
    let mut names = BTreeSet::new();
    for (index, port) in node.outputs.iter().enumerate() {
        let port_at = format!("{at}.outputs[{index}]");
        if port.name.trim().is_empty() {
            out.push(format!("{port_at}.name 为空；端口必须有名字"));
        } else if !names.insert(port.name.as_str()) {
            out.push(format!(
                "{port_at}.name `{}` 重复；同一节点的端口名必须唯一",
                port.name
            ));
        }
        out.extend(port.identity.violations(&port_at));
        if port.identity.unit.as_str().trim().is_empty() {
            out.push(format!("{port_at}.unit 是空字符串；端口必须声明单位"));
        }
        for key in port.meta.keys() {
            if key.trim().is_empty() {
                out.push(format!("{port_at}.meta 含空键名；请给出真实键"));
            }
        }
    }
}

/// 解析节点端口：`port` 为空时取唯一输出。
pub(crate) fn resolve_port<'a>(
    node: &'a crate::contract::ComputationNode,
    port: &str,
) -> Option<&'a NodePort> {
    if port.trim().is_empty() {
        return (node.outputs.len() == 1)
            .then(|| node.outputs.first())
            .flatten();
    }
    node.outputs.iter().find(|item| item.name == port)
}

pub(crate) fn port_names(node: &crate::contract::ComputationNode) -> String {
    node.outputs
        .iter()
        .map(|port| port.name.as_str())
        .collect::<Vec<_>>()
        .join(" / ")
}

fn display_port(port: &str) -> &str {
    if port.trim().is_empty() {
        "<唯一输出>"
    } else {
        port
    }
}

/// 拓扑检查：返回参与环的节点 id；无环返回 `None`。
fn cycle_nodes(
    nodes: &[crate::contract::ComputationNode],
    index: &BTreeMap<&str, usize>,
) -> Option<Vec<String>> {
    let mut done = vec![false; nodes.len()];
    loop {
        let mut progressed = false;
        for (position, node) in nodes.iter().enumerate() {
            if done[position] {
                continue;
            }
            let ready = node.args.iter().all(|arg| match arg.node.as_deref() {
                Some(id) if !id.trim().is_empty() => index
                    .get(id)
                    .map(|target| done[*target] || *target == position)
                    .unwrap_or(true),
                _ => true,
            });
            if ready {
                done[position] = true;
                progressed = true;
            }
        }
        if done.iter().all(|flag| *flag) {
            return None;
        }
        if !progressed {
            let remaining = nodes
                .iter()
                .zip(done.iter())
                .filter(|(_, finished)| !**finished)
                .map(|(node, _)| node.id.clone())
                .collect::<Vec<_>>();
            return Some(remaining);
        }
    }
}

fn check_id(field: &str, value: &str, out: &mut Vec<String>) {
    if value.trim().is_empty() {
        out.push(format!("{field} 为空；id 必须非空"));
    } else if value.chars().any(char::is_control) {
        out.push(format!("{field} 含控制字符；id 必须是稳定可打印名字"));
    }
}

pub(crate) fn is_numeric_value(value: &Value) -> bool {
    match value {
        Value::Number(_) => true,
        Value::Array(items) => !items.is_empty() && items.iter().all(is_numeric_value),
        _ => false,
    }
}

#[cfg(test)]
#[path = "validate_tests.rs"]
mod tests;
