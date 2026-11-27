//! 操作数解析与逐元素数值运算。
//!
//! 一条操作数有三类来源（input / node / object），这里只解析**值**：
//! - input 的内联 value（引用文件不加载；切片声明的载荷地址可由 Atlas 自己取）；
//! - 上游节点的输出端口；
//! - object 不是值，误用时报错并指路 `atlas.object.facet`。
//!
//! 单位不在这里换算：不同单位没有隐式换算，调用方决定相等性。

use atlas_core::Unit;
use serde_json::Value;

use super::{error, missing, needs_backend, Env, Failure};
use crate::contract::ComputationNode;
use crate::identity::ValueIdentity;

/// 解析全部操作数（不要求数值）。
pub(super) fn value_operands(
    node: &ComputationNode,
    env: &Env<'_>,
) -> Result<Vec<(Value, Unit)>, Failure> {
    if node.args.is_empty() {
        return Err(error(format!("`{}` 至少需要一个操作数", node.op)));
    }
    node.args
        .iter()
        .map(|arg| resolve_value(arg, env))
        .collect()
}

/// 解析一条操作数；input / node / object 恰好一个。
pub(super) fn resolve_value(
    arg: &crate::contract::NodeArg,
    env: &Env<'_>,
) -> Result<(Value, Unit), Failure> {
    if let Some(input_id) = arg.input.as_deref() {
        let input = env.inputs.get(input_id).ok_or_else(|| {
            error(format!(
                "操作数引用的输入 `{input_id}` 不存在（校验应已拦住）"
            ))
        })?;
        let Some(value) = input.value.clone() else {
            // 切片 / 张量寻址载荷**先试真读**：内联 value、或 `store` + `digest`
            // 内容寻址（含 `tensor` 字段指向的 atlas-store 根——capture 落进 store
            // 的载荷从这里回来，R11 补上 `formula_eval_on_captured_tensor`）。
            // 校验层已经承认这种声明能 ground 输入，求值层必须真的能读，否则就是
            // 「声明说能取、求值说只有 uri」的两套话。
            if let Some(load) = crate::slice_address::payload_of(input)
                .map_err(|reason| error(format!("输入 `{input_id}` 的切片声明读不动：{reason}")))?
            {
                return match load {
                    crate::slice_address::SliceLoad::Inline(value) => {
                        let unit = input.unit.clone().ok_or_else(|| {
                            error(format!("输入 `{input_id}` 有切片载荷但没有单位（校验应已拦住）"))
                        })?;
                        Ok((value, unit))
                    }
                    crate::slice_address::SliceLoad::Deferred(gap, reason) => {
                        Err(match gap {
                            crate::slice_address::Gap::Missing => missing(reason),
                            crate::slice_address::Gap::NeedsBackend => needs_backend(reason),
                        })
                    }
                };
            }
            if let Some(tensor) = &input.tensor {
                return Err(needs_backend(format!(
                    "输入 `{input_id}` 是张量地址（{}#{}，dtype={}，frame={}）；\
                     Atlas 读容器的 header / index，但不解码容器内的张量 payload——\
                     取回字节是后端的边，请由外部执行器读该地址后求值；\
                     若载荷已按 atlas-store 布局落盘，请在 tensor.meta 声明 \
                     `store_layout: true`（source 即 store 根），求值器就能按 digest 真读",
                    tensor.source, tensor.key, tensor.dtype, tensor.frame
                )));
            }
            if input.object.is_some() {
                return Err(needs_backend(format!(
                    "输入 `{input_id}` 只引用对象、没有数值；结构事实请用 `atlas.object.facet` / \
                     `atlas.length`，Atlas 不把对象猜成数字"
                )));
            }
            return Err(needs_backend(format!(
                "输入 `{input_id}` 只有 uri，Atlas 内建求值器不会加载它；请由外部执行器提供数值"
            )));
        };
        let unit = input.unit.clone().ok_or_else(|| {
            error(format!(
                "输入 `{input_id}` 有内联值但没有单位（校验应已拦住）"
            ))
        })?;
        return Ok((value, unit));
    }
    if let Some(node_id) = arg.node.as_deref() {
        let (value, unit) = env
            .values
            .get(&(node_id.to_string(), arg.output.clone()))
            .or_else(|| {
                // output 为空时取该节点唯一端口；调用方已校验只有一个端口。
                env.values
                    .iter()
                    .find(|((id, _), _)| id == node_id)
                    .map(|(_, pair)| pair)
            })
            .ok_or_else(|| error(format!("节点 `{node_id}` 没有可用输出（依赖检查应已拦住）")))?;
        return Ok((value.clone(), unit.clone()));
    }
    Err(error(format!(
        "操作数 `{}` 引用的是 L0 对象；对象是坐标不是数值，请先用 `atlas.object.facet` 读取 facet",
        arg.object.as_deref().unwrap_or("?")
    )))
}

/// 恰好两个操作数。
pub(super) fn two_operands(operands: &[(Value, Unit)], op: &str) -> Result<(), Failure> {
    if operands.len() != 2 {
        return Err(error(format!(
            "`{op}` 需要恰好两个操作数，收到 {} 个",
            operands.len()
        )));
    }
    Ok(())
}

/// 端口单位必须是指定单位。
pub(super) fn require_unit(
    identity: &ValueIdentity,
    want: &Unit,
    op: &str,
    port: &str,
) -> Result<(), Failure> {
    if identity.unit == *want {
        Ok(())
    } else {
        Err(error(format!(
            "`{op}` 的输出单位必须是 `{}`，端口 `{port}` 声明的是 `{}`",
            want.as_str(),
            identity.unit.as_str()
        )))
    }
}

/// 是否数字或同构数字数组。
pub(super) fn numeric(value: &Value) -> bool {
    crate::value::numeric(value)
}
