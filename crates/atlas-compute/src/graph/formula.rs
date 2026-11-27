//! 在已知操作数身份时，把**算子声明的签名**与图上的边对齐。
//!
//! 这里没有按算子名的规则，只有「实参槽位怎么填」与「类型代数怎么核对」两件事：
//!
//! * [`effective_args`]：前若干形参按位置接节点的操作数（单位与秩来自它们引用的边），
//!   多出来的形参**按名**从 `node.params` 取（口径参数走 IR，见设计 §2.1 / §3.2 PY-6）；
//!   `@source=` 的常量源以端口声明的单位为其单位。
//! * [`atlas_formula::Library::check_op_call`]：同一条类型代数（单位看身份、秩看下限、
//!   返回单位由声明或公式体实例化）既服务图规则，也服务求值与求解的调用点。
//!
//! 说不清楚的边（单位未知、口径参数缺失）**不核对**：未知不是不相等，
//! 这类边由求值端如实记 `missing` / `needs_backend`。

use std::collections::BTreeMap;

use atlas_formula::{Library, OpDecl, ShapedArg};

use super::{json_rank, source_unit};
use crate::contract::{ComputationInput, ComputationNode, NodeArg, NodePort};

/// 一个操作数在类型上能提供什么：单位（可能未知）与秩（可能未知）。
enum Operand {
    /// 单位与秩都说得出（引用一份带内联值的输入，或上游端口）。
    Known(ShapedArg),
    /// 单位说得出、秩说不出来（张量地址、结构读数）：沿用形参声明的秩。
    UnitOnly(atlas_core::Unit),
    /// 什么也说不出来（对象坐标、只有 uri 的输入、未知 op 的端口）。
    Silent,
}

/// 按声明把实参槽位填满：操作数按位置，其余形参按名从 `node.params` 取。
///
/// 返回 `None` 表示这一条边**无法核对**（单位说不出、口径参数缺失、params 值不是数字），
/// 调用点据此跳过而不是猜一个类型——未知不是不相等。
pub(super) fn effective_args(
    node: &ComputationNode,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    library: &Library,
    decl: &OpDecl,
    port: &NodePort,
) -> Option<Vec<ShapedArg>> {
    let params = &decl.signature.params;
    let mut out = Vec::with_capacity(params.len().max(node.args.len()));
    // 实参归位：端口名排满整条签名时按名走，其余形状保持声明顺序（与求值同一份规则，
    // 见 `op_meta::operand_order`）；变长折叠算子可以给得比签名元数多，逐对核对由调用点做。
    let ports: Vec<&str> = node.args.iter().map(|arg| arg.port.as_str()).collect();
    let names: Vec<&str> = decl.param_names.iter().map(|name| name.as_str()).collect();
    let ordered_args: Vec<&crate::contract::NodeArg> =
        match crate::op_meta::operand_order(&ports, &names) {
            Some(source) => source.iter().map(|index| &node.args[*index]).collect(),
            None => node.args.iter().collect(),
        };
    for (index, arg) in ordered_args.into_iter().enumerate() {
        let declared = params.get(index).map(|param| param.rank);
        match operand_type(arg, nodes, inputs, library) {
            Operand::Known(shape) => out.push(shape),
            Operand::UnitOnly(unit) => out.push(ShapedArg {
                unit,
                rank: declared.unwrap_or(atlas_formula::Rank::Scalar),
            }),
            Operand::Silent => return None,
        }
    }
    // 变长折叠算子（`@fold=`，二元签名 + 任意条边）：调用点逐对核对，没有要按名补的形参。
    if decl.fold_formula.is_some() {
        return Some(out);
    }
    // 剩下的形参按名从 `node.params` 取（同一份绑定计划：`op_meta::binding_plan`）。
    let plan = crate::op_meta::binding_plan(
        &decl
            .param_names
            .iter()
            .map(|name| name.as_str())
            .collect::<Vec<_>>(),
        node.args.len(),
    );
    for slot in plan {
        let crate::op_meta::Slot::Param(name) = slot else { continue };
        let index = decl
            .param_names
            .iter()
            .position(|candidate| *candidate == name)?;
        let param = decl.signature.params.get(index)?;
        let raw = node.params.get(name.as_str())?;
        // 单位来自声明：具名单位就是要求；说不出具名单位时，写进 params 的字面量
        // 以它所喂的那个量的单位计（端口声明）——`@source=` 常量源与仿射偏移都是这一条。
        let unit = match &param.base {
            atlas_formula::Base::Named(unit) => unit.clone(),
            _ => port.identity.unit.clone(),
        };
        out.push(ShapedArg {
            unit,
            rank: json_rank(raw).unwrap_or(param.rank),
        });
    }
    Some(out)
}

/// 一条边的实际类型（单位 + 秩）。
fn operand_type(
    arg: &NodeArg,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    library: &Library,
) -> Operand {
    let Some(unit) = source_unit(arg, nodes, inputs) else {
        return Operand::Silent;
    };
    match source_rank(arg, nodes, inputs, library) {
        Some(rank) => Operand::Known(ShapedArg { unit, rank }),
        None => Operand::UnitOnly(unit),
    }
}

/// 操作数的秩：内联值的 JSON 形状，或上游声明的返回秩；说不出来返回 `None`。
fn source_rank(
    arg: &NodeArg,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    library: &Library,
) -> Option<atlas_formula::Rank> {
    if let Some(input) = arg.input.as_deref() {
        return inputs
            .get(input)?
            .value
            .as_ref()
            .and_then(json_rank);
    }
    let source = nodes.get(arg.node.as_deref()?)?;
    // 常量源：秩来自它 params 里那份值。
    if let Some(name) = library
        .op_decl(&source.op)
        .and_then(|decl| decl.source_param.clone())
    {
        if let Some(rank) = source.params.get(name.as_str()).and_then(json_rank) {
            return Some(rank);
        }
    }
    let formula = library.op_decl(&source.op)?.formula.as_deref()?;
    library.get(formula).map(|compiled| compiled.signature.ret.rank)
}
