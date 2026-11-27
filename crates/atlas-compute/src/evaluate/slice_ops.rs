//! 切片寻址算子（`parameter.*` / `vector.*`）的求值。
//!
//! 数学一条都不在这里（DESIGN_COMPILER_20261029）：本模块只做三件事——
//!
//! 1. 把节点操作数解释成一份**切片声明**（[`crate::slice_address::declare`]）；
//! 2. 载荷在内联值里就搬成数组喂公式；不在就产出**点名缺什么**的延迟状态
//!    （`needs_backend`：store 取回 / digest 核对 / dtype 解码 / 反量化；
//!    `missing`：包里根本没声明载荷或没声明单位）；
//! 3. 单位与形状核对交给 [`super::run_formula`]：返回单位由公式在这一组实参下的
//!    **类型实例化**给出，不是逐算子的 Rust 白名单。
//!
//! 表里每个算子消费哪条公式，见 `crates/atlas-formula/formulas/slice.atlas` 里的
//! `declare` 记录（经 [`crate::op_meta::slice_operator`] 读出）——Rust 里没有算子名单。

use atlas_core::Unit;
use serde_json::Value;

use super::{error, missing, needs_backend, Env, Failure};
use crate::contract::{ComputationNode, NodeArg, NodePort};
use crate::slice_address::{self, Gap, SliceFamily, SliceOperand};

/// 求值一个切片寻址节点；成功返回 (值, 单位)。
pub(crate) fn evaluate(
    node: &ComputationNode,
    env: &Env<'_>,
    port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    let meta = crate::op_meta::slice_operator(&node.op, env.formulas).ok_or_else(|| {
        error(format!(
            "`{}` 不在切片算子声明里（这是 Atlas 的 bug）",
            node.op
        ))
    })?;
    if node.args.len() != meta.arity {
        return Err(error(format!(
            "`{}` 需要 {} 个切片操作数（算子表），收到 {}",
            node.op,
            meta.arity,
            node.args.len()
        )));
    }
    let mut operands = Vec::with_capacity(node.args.len());
    for (index, arg) in node.args.iter().enumerate() {
        operands.push(slice_of(node, env, meta.family, arg, index)?);
    }

    // 载荷：全部操作数都拿到内联数字才算得出值；否则按最具体的缺口报延迟状态。
    let mut decoded = Vec::with_capacity(operands.len());
    for operand in &operands {
        match operand.values_or_gap(&node.op) {
            Ok(values) => decoded.push(values.to_vec()),
            Err((Gap::Missing, reason)) => return Err(missing(reason)),
            Err((Gap::NeedsBackend, reason)) => return Err(needs_backend(reason)),
        }
    }

    let mut args = Vec::with_capacity(operands.len());
    for (operand, values) in operands.iter().zip(decoded) {
        // 单位是类型，必须由宿主输入声明；Atlas 不补默认值，也不从 dtype 猜口径。
        let unit = operand.unit.clone().ok_or_else(|| {
            missing(format!(
                "`{}` 的输入 `{}` 没有声明单位（`inputs[].unit`）：切片载荷的单位是这次算术的\
                 输入类型，缺失时无法实例化公式签名。补齐方式：给该输入声明单位\
                 （例如参数切片声明 `param_norm`，激活切片声明它自己的读数单位）。",
                node.op, operand.locator
            ))
        })?;
        let value = shaped_value(&node.op, operand, &values)?;
        args.push((value, unit));
    }
    super::ops::run_formula(node, env, port, &meta.formula, &args)
}

/// 把一个操作数读成切片声明。
fn slice_of(
    node: &ComputationNode,
    env: &Env<'_>,
    family: SliceFamily,
    arg: &NodeArg,
    index: usize,
) -> Result<SliceOperand, Failure> {
    let Some(input_id) = arg.input.as_deref() else {
        return Err(error(format!(
            "`{}` 的第 {index} 个操作数必须引用一份输入：切片寻址算子消费的是\
             {} 声明（或指向它的 `tensor` 地址），节点输出一份读数不是切片声明",
            node.op,
            family.contract()
        )));
    };
    let input = env.inputs.get(input_id).ok_or_else(|| {
        error(format!(
            "`{}` 的操作数引用的输入 `{input_id}` 不存在（校验应已拦住）",
            node.op
        ))
    })?;
    slice_address::declare(input, family)
        .map_err(|reason| error(format!("`{}` 的第 {index} 个操作数：{reason}", node.op)))
}

/// 把解出的扁平数字按声明形状还原成嵌套数组；没声明形状就是一维数组。
///
/// 形状还原是为了让公式的输出形状与输入一致（`parameter.diff` 是同构差），
/// 不是为了重解释数值：公式层仍然按元素求值。
fn shaped_value(op: &str, operand: &SliceOperand, values: &[f64]) -> Result<Value, Failure> {
    let Some(shape) = operand.shape.as_ref().filter(|shape| !shape.is_empty()) else {
        return serde_json::to_value(values)
            .map_err(|err| error(format!("`{op}` 的载荷无法写成数组：{err}")));
    };
    let dims: Vec<usize> = shape.iter().map(|dim| *dim as usize).collect();
    crate::slice::rebuild(&dims, values).ok_or_else(|| {
        error(format!(
            "`{op}` 的输入 `{}` 载荷不能还原成声明形状 {}（元素数不符或含非有限数）",
            operand.locator,
            shape
                .iter()
                .map(u64::to_string)
                .collect::<Vec<_>>()
                .join("×")
        ))
    })
}
