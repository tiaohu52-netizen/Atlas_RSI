//! Structural consistency for registered composition definitions.

use atlas_assembly_contract::CompositionDefinition;
use atlas_assembly_contract::CapabilityGraph;
use serde_json::Value;

use crate::report::{violation, Violation};

pub(crate) const ID_COMPONENT_DEFINITION: &str = "assembly.composition_definition_consistent";
pub(crate) const TH_COMPONENT_DEFINITION: &str =
    "schema/id/version 非空；输入与 step id 唯一；至少 1 个 output 且均指向已声明 step；locked_operations 版本非空";
pub(crate) const FIX_COMPONENT_DEFINITION: &str =
    "重新运行 atlas component define 生成规范化定义，并修正重复或悬空引用";

pub(crate) const ID_CAPABILITY_GRAPH: &str = "assembly.capability_graph_consistent";
pub(crate) const TH_CAPABILITY_GRAPH: &str =
    "schema 正确；node id 唯一；edge 端点存在；每条 edge 恰好 1 个非空 relation 且不重复";
pub(crate) const FIX_CAPABILITY_GRAPH: &str =
    "重新运行 atlas capability graph 生成图谱，并修正重复节点或悬空边";

pub(crate) fn check_capability_graph(value: &Value) -> Vec<Violation> {
    let graph: CapabilityGraph = match serde_json::from_value(value.clone()) {
        Ok(graph) => graph,
        Err(error) => {
            return vec![violation(
                ID_CAPABILITY_GRAPH,
                TH_CAPABILITY_GRAPH,
                FIX_CAPABILITY_GRAPH,
                &format!("无法按 atlas.capability_graph/1 解析：{error}"),
            )]
        }
    };
    graph
        .validate()
        .into_iter()
        .map(|message| {
            violation(
                ID_CAPABILITY_GRAPH,
                TH_CAPABILITY_GRAPH,
                FIX_CAPABILITY_GRAPH,
                &message,
            )
        })
        .collect()
}

pub(crate) fn check_component_definition(value: &Value) -> Vec<Violation> {
    let definition: CompositionDefinition = match serde_json::from_value(value.clone()) {
        Ok(definition) => definition,
        Err(error) => {
            return vec![violation(
                ID_COMPONENT_DEFINITION,
                TH_COMPONENT_DEFINITION,
                FIX_COMPONENT_DEFINITION,
                &format!("无法按 atlas.component_definition/1 解析：{error}"),
            )]
        }
    };
    match definition.validate() {
        Ok(()) => Vec::new(),
        Err(errors) => errors
            .into_iter()
            .map(|message| {
                violation(
                    ID_COMPONENT_DEFINITION,
                    TH_COMPONENT_DEFINITION,
                    FIX_COMPONENT_DEFINITION,
                    &message,
                )
            })
            .collect(),
    }
}
