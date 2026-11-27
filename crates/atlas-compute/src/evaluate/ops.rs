//! 内建算子的求值分派：**没有一条按算子名的算术分支**。
//!
//! 分派只看 IR 声明（[`atlas_formula::OpDecl`]），顺序是：
//!
//! 1. `@family=parameter|vector` → 切片寻址：操作数解析成切片**声明**，算术仍然交回
//!    [`run_formula`]（同一份算术，见 [`super::slice_ops`]）；
//! 2. `@kernel=<内核名>` → 结构内核：读语料文件、读 L0 对象声明、数数组/集合的形状事实。
//!    这些算子**触达产物本体**，实现必须在宿主里，但内核名由声明点名，返回单位由声明的
//!    签名核对（设计 §2.2：结构原语只保留为签名引用，单位规则不在 Rust 里散写）；
//! 3. 其余算子的数学只在 `formulas/*.atlas` 的公式体里（`@formula=` 或命名约定给出），
//!    由 [`run_formula`] 通用求值——加、减、仿射、比值、常量源都在这里，没有 Rust 算式。
//!
//! 形参多于操作数时，缺的那几个**按名**从 `node.params` 取（[`bind_parameters`]）：
//! 口径参数（仿射系数、log 钳位下限、softmax epsilon、scale）因此必须写进 IR 文档，
//! 不藏在实现里（设计 §2.1 / §3.2 PY-6）。取不到就是 `missing`，绝不补默认值。
//!
//! 点语义只有这一份实现；区间求解器在全部操作数收成点时复用 [`evaluate_node`]，
//! 避免两套算术出现分歧。

use std::collections::BTreeSet;

use atlas_core::Unit;
use serde_json::{json, Value};

use super::object_ops;
use super::operands::{
    numeric, require_unit, two_operands, value_operands,
};
use super::{error, missing, needs_backend, Env, Failure};
use crate::contract::{ComputationNode, NodePort};
use crate::slice::{flatten, rebuild};

/// 求值一个节点；成功返回 (值, 单位)。
pub(crate) fn evaluate_node(
    node: &ComputationNode,
    env: &Env<'_>,
) -> Result<(Value, Unit), Failure> {
    let port = single_port(node)?;
    // 1. 切片寻址算子：名单来自声明的 `@family=`。
    if crate::op_meta::is_slice_operator(&node.op, env.formulas) {
        return super::slice_ops::evaluate(node, env, port);
    }
    let declaration = env.formulas.op_decl(&node.op);
    // 2. 结构内核：内核名来自声明的 `@kernel=`。
    if let Some(kernel) = declaration.and_then(|decl| decl.kernel.as_deref()) {
        return structural(node, env, port, kernel);
    }
    // 3. 公式体：数学只在数据里。
    if let Some(formula) = declaration.and_then(|decl| decl.formula.clone()) {
        return formula_op(node, env, port, &formula);
    }
    Err(needs_backend(format!(
        "Atlas 内部求值器没有实现 op `{}`；它既没有 IR 声明，也没有公式体。整包算术已保留，\
         可由外部执行器接这一段",
        node.op
    )))
}

// —— 结构内核：声明点名内核，宿主只实现内核本身 ——
//
// 这张表的每个条目是「声明里的内核名 → 实现该内核的函数」：没有算子名单，也没有单位
// 规则——单位规则在声明的签名里，由 [`declared_return_unit`] 读出并核对。
type StructuralKernel =
    fn(&ComputationNode, &Env<'_>, &NodePort) -> Result<(Value, Unit), Failure>;

const STRUCTURAL_KERNELS: &[(&str, StructuralKernel)] = &[
    ("corpus.file", corpus_file),
    ("object.facet", object_facet),
    ("object.has", object_has),
    ("array.length", array_length),
    ("set.overlap", set_overlap),
    ("params.literal", params_literal),
];

/// `@source=<形参名>` 常量源：值从 IR 文档的 `node.params` 读出来，原样交下去。
///
/// 这不是「按算子名的特例」：读的是声明里陈述的那个**来源名字**，任何声明了
/// `@source=` 的算子都走这一条。数字形态保持声明写法（`4` 不会被写成 `4.0`，
/// 也不从 f64 反推）；单位是端口声明的单位——常量以它所喂的量的单位写出。
fn params_literal(
    node: &ComputationNode,
    env: &Env<'_>,
    port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    let name = env
        .formulas
        .op_decl(&node.op)
        .and_then(|decl| decl.source_param.clone())
        .ok_or_else(|| {
            error(format!(
                "算子 `{}` 声明了内核 `params.literal` 却没有 `@source=`：常量必须说清它来自\
                 params 的哪一个键",
                node.op
            ))
        })?;
    if !node.args.is_empty() {
        return Err(error(format!(
            "`{}` 是常量源，不接受操作数；值放在 params.{name}",
            node.op
        )));
    }
    let value = node
        .params
        .get(name.as_str())
        .cloned()
        .ok_or_else(|| missing(format!("`{}` 缺 params.{name}；缺值不补 0", node.op)))?;
    if !numeric(&value) {
        return Err(error(format!(
            "`{}` 的 params.{name} 必须是数字或数字数组",
            node.op
        )));
    }
    Ok((value, port.identity.unit.clone()))
}

/// 对象 facet 读数：内核自己取端口（它要按端口单位核对 facet 信封）。
fn object_facet(
    node: &ComputationNode,
    env: &Env<'_>,
    _port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    object_ops::facet(node, env)
}

/// facet 是否存在（返回 boolean，端口单位由声明核对）。
fn object_has(
    node: &ComputationNode,
    env: &Env<'_>,
    _port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    object_ops::has(node, env)
}

/// 结构内核调用点：先按声明的返回单位核对端口，再交给内核。
fn structural(
    node: &ComputationNode,
    env: &Env<'_>,
    port: &NodePort,
    kernel: &str,
) -> Result<(Value, Unit), Failure> {
    let entry = STRUCTURAL_KERNELS
        .iter()
        .find(|(name, _)| *name == kernel)
        .ok_or_else(|| {
            error(format!(
                "算子 `{}` 声明的结构内核 `{kernel}` 没有实现（这是 Atlas 的 bug：\
                 声明里的内核名必须与宿主内核对齐）",
                node.op
            ))
        })?;
    // 声明说返回 `count` / `boolean` 就是硬约束：端口声明不同就不建值。
    if let Some(want) = declared_return_unit(env.formulas, &node.op) {
        require_unit(&port.identity, &want, &node.op, &port.name)?;
    }
    (entry.1)(node, env, port)
}

/// 声明的返回单位；只有**具名**单位（`count` / `boolean`）才能在这里核对。
///
/// 单位变量（`u`）与单位表达式（`u*v`）要由实参实例化才知道是什么——那是
/// [`run_formula`] 与图规则（`Library::check_op_call`）在做的事，这里不猜。
fn declared_return_unit(library: &atlas_formula::Library, op: &str) -> Option<Unit> {
    let ty = &library.op_decl(op)?.signature.ret;
    match &ty.base {
        atlas_formula::Base::Named(unit) => Some(unit.clone()),
        _ => None,
    }
}

/// 已编译公式的求值：数学定义来自工程库或计算包携带的公式源。
///
/// 本函数只负责把节点操作数解析成 (值, 单位)，算术交给 [`run_formula`]——
/// 切片寻址算子（[`super::slice_ops`]）解析的是切片声明，之后走同一份算术。
fn formula_op(
    node: &ComputationNode,
    env: &Env<'_>,
    port: &NodePort,
    formula_name: &str,
) -> Result<(Value, Unit), Failure> {
    let operands = if node.args.is_empty() {
        Vec::new()
    } else {
        value_operands(node, env)?
    };
    run_formula(node, env, port, formula_name, &operands)
}

/// 把一组已经解析好的实参交给工程公式求值。
///
/// 这里只做四件事：形参多于操作数时按名从 `node.params` 补齐（[`bind_parameters`]）、
/// 按公式签名核对操作数的形状、把值搬成公式的值类型、按公式在这一组实参下实例化出的
/// 返回单位核对端口。变长算术由声明的 `@fold=<二元公式>` 折叠出来。
/// 任何具体算式都不出现在 Rust 里（DESIGN_COMPILER_20261029：数学只在
/// `crates/atlas-formula/formulas/*.atlas`）。
pub(super) fn run_formula(
    node: &ComputationNode,
    env: &Env<'_>,
    port: &NodePort,
    formula_name: &str,
    operands: &[(Value, Unit)],
) -> Result<(Value, Unit), Failure> {
    let library = env.formulas;
    let compiled = library.get(formula_name).ok_or_else(|| {
        error(format!(
            "`{}` 在工程公式库里没有定义 `{formula_name}`；算子必须由公式声明（这是 Atlas 的 bug）",
            node.op
        ))
    })?;
    let declaration = library.op_decl(&node.op);
    // 端口名把整条签名排满时按名归位：书写顺序不再决定谁喂谁（`graph.arg_ports` 已经保证
    // 名字可解析且是排列），`ratio(n, d)` 的两个实参写反不再会静默算成倒数。
    let ports: Vec<&str> = node.args.iter().map(|arg| arg.port.as_str()).collect();
    let names: Vec<&str> = compiled
        .formula
        .params
        .iter()
        .map(|param| param.name.as_str())
        .collect();
    let ordered: Vec<(Value, Unit)> = match crate::op_meta::operand_order(&ports, &names) {
        Some(source) => crate::op_meta::place_by_formal(operands, &source),
        None => operands.to_vec(),
    };
    let operands = ordered.as_slice();
    // 口径参数走 IR：形参多于操作数时按名从 node.params 取，缺就是 missing。
    let operands = bind_parameters(node, port, compiled, operands)?;
    let fold = declaration.and_then(|decl| decl.fold_formula.clone());
    let declared = compiled.signature.params.len();
    if let Some(binary) = &fold {
        if operands.len() > declared && declared != 2 {
            return Err(error(format!(
                "`{}` 声明了折叠 `{binary}`，但那条公式的参数个数是 {declared}（折叠要求二元）",
                node.op
            )));
        }
    } else if operands.len() != declared {
        return Err(error(format!(
            "`{}` 需要 {} 个操作数（公式签名），收到 {}",
            node.op, declared, operands.len()
        )));
    }
    let (values, higher_shape, arg_types) = formula_arguments(node, &operands)?;
    let declared_unit = port.identity.unit.clone();
    let want_unit = if fold.is_some() && operands.len() != declared {
        // 变长折叠：逐对核对类型（同一单位变量必须由同一个实际单位实例化），
        // 返回单位与那条二元公式在这一对实参下的实例化相同。
        let probe = |left: &atlas_formula::ShapedArg, right: &atlas_formula::ShapedArg| {
            let pair = [
                left.clone(),
                right.clone(),
            ];
            library
                .return_unit_ranked(fold.as_deref().unwrap_or(formula_name), &pair)
                .ok_or_else(|| error(format!("`{}` 的折叠公式在编译后消失", node.op)))?
                .map_err(|err| error(format!("公式 `{}` 的类型检查失败：{err}", node.op)))
        };
        match values.len() {
            0 => return Err(error(format!("`{}` 的折叠没有操作数可折", node.op))),
            1 => probe(&arg_types[0], &arg_types[0])?,
            _ => {
                let mut unit = None;
                for index in 1..arg_types.len() {
                    unit = Some(probe(&arg_types[0], &arg_types[index])?);
                }
                unit.expect("折叠的实参个数已核对过")
            }
        }
    } else {
        library
            .return_unit_ranked(formula_name, &arg_types)
            .ok_or_else(|| error(format!("`{}` 在工程公式库里没有定义", node.op)))?
            .map_err(|err| error(format!("公式 `{}` 的类型检查失败：{err}", node.op)))?
    };
    if !atlas_formula::equivalent_units(&port.identity.unit, &want_unit) {
        require_unit(&port.identity, &want_unit, &node.op, &port.name)?;
    }
    let result = if fold.is_some() && operands.len() > 1 {
        // 折叠：`fold(fold(a0, a1), a2)`，算术仍然只在公式体里。
        let binary = fold.as_deref().unwrap_or(formula_name);
        let mut acc = values.into_iter();
        let mut current = acc.next().expect("折叠至少有一个实参");
        for value in acc {
            current = library
                .eval(binary, &[current, value])
                .ok_or_else(|| error(format!("`{}` 的折叠公式在编译后消失", node.op)))?
                .map_err(|err| error(format!("公式 `{}` 求值失败：{err}", node.op)))?;
        }
        current
    } else if fold.is_some() {
        // 单个操作数的折叠就是它自己（`add(x) = x`）；类型已按 [x, x] 核对。
        values.into_iter().next().expect("已核对过折叠的实参个数")
    } else {
        library
            .eval(formula_name, &values)
            .ok_or_else(|| error(format!("`{}` 在工程公式库里没有定义", node.op)))?
            .map_err(|err| error(format!("公式 `{}` 求值失败：{err}", node.op)))?
    };
    materialize(result, higher_shape, &declared_unit, node)
}

/// 公式结果写回节点输出：标量原样，数组按声明的高秩形状还原。
fn materialize(
    result: atlas_formula::Value,
    higher_shape: Option<Vec<usize>>,
    unit: &Unit,
    node: &ComputationNode,
) -> Result<(Value, Unit), Failure> {
    match result {
        atlas_formula::Value::Scalar(value) => Ok((json!(value), unit.clone())),
        atlas_formula::Value::Vector(values) => {
            if let Some(shape) = higher_shape {
                let value = rebuild(&shape, &values)
                    .ok_or_else(|| error(format!("`{}` 的结果不能还原输入形状", node.op)))?;
                Ok((value, unit.clone()))
            } else {
                Ok((json!(values), unit.clone()))
            }
        }
        atlas_formula::Value::Matrix { rows, cols, data } => {
            let value = rebuild(&[rows, cols], &data).ok_or_else(|| {
                error(format!("`{}` 的矩阵结果与声明形状不一致", node.op))
            })?;
            Ok((value, unit.clone()))
        }
        atlas_formula::Value::Tensor(tensor) => {
            let lens: Vec<usize> = tensor.axes.iter().map(|axis| axis.len).collect();
            let value = rebuild(&lens, &tensor.data).ok_or_else(|| {
                error(format!("`{}` 的张量结果与声明维长不一致", node.op))
            })?;
            Ok((value, unit.clone()))
        }
    }
}

/// 把节点实参搬成公式的值类型与类型视图（单位 + 秩）。
fn formula_arguments(
    node: &ComputationNode,
    operands: &[(Value, Unit)],
) -> Result<(Vec<atlas_formula::Value>, Option<Vec<usize>>, Vec<atlas_formula::ShapedArg>), Failure>
{
    let mut values = Vec::with_capacity(operands.len());
    let mut types = Vec::with_capacity(operands.len());
    let mut higher_shape: Option<Vec<usize>> = None;
    for (index, (value, unit)) in operands.iter().enumerate() {
        let (elements, shape) = flatten(value).ok_or_else(|| error(format!(
            "`{}` 的第 {index} 个操作数不是数字或矩形数字数组", node.op)))?;
        // 各操作数只受**自己那一形参**的类型约束（秩 + 命名轴 + 单位）：
        // `nll(logits[pos, vocab], target[pos])`、`cos_matrix(x[row, feat], y[col, feat])`
        // 这类公式的两侧形状本来就不同，按秩 ≤2 时代「所有数组必须同形」的规则会把它们拒掉。
        // 逐元素同形要求由公式求值层负责（形状不符会在那里报错），这里不再重复一张表。
        let arg = match shape.as_slice() {
            [] => atlas_formula::Value::Scalar(elements[0]),
            [_] => atlas_formula::Value::Vector(elements),
            [rows, cols] => atlas_formula::Value::Matrix { rows: *rows, cols: *cols, data: elements },
            // 秩 ≥ 3：按声明的维长构成张量载荷，轴名留给口径（不靠展平表达高秩）。
            _ => {
                if let Some(existing) = &higher_shape {
                    if *existing != shape { return Err(error(format!("`{}` 的高秩操作数形状不同", node.op))); }
                } else { higher_shape = Some(shape.clone()); }
                atlas_formula::Value::Tensor(atlas_formula::Tensor {
                    axes: shape.iter().map(|len| atlas_formula::Axis { name: None, len: *len }).collect(),
                    data: elements,
                })
            },
        };
        types.push(atlas_formula::ShapedArg { unit: unit.clone(), rank: arg.rank() });
        values.push(arg);
    }
    Ok((values, higher_shape, types))
}

/// 形参多于操作数时，按名从 `node.params` 取剩下的形参（设计 §2.1：口径进 IR）。
///
/// * 按**形参名**取：`params.floor` 供给 `entropy(p, floor)` 的 `floor`；
/// * 取不到 → `missing`，不补默认值、不从实现里猜系数；
/// * 单位来自声明：具名单位（`a: scalar`）就是要求；`@source=` 点名的常量源取
///   **端口声明的单位**（常量是「以它所喂的那个量的单位写出来的数」）。
///
/// 数组形参接受 `node.params` 里的矩形数字数组（向量口径参数）。
fn bind_parameters<'a>(
    node: &ComputationNode,
    port: &NodePort,
    compiled: &atlas_formula::Compiled,
    operands: &'a [(Value, Unit)],
) -> Result<Vec<(Value, Unit)>, Failure> {
    // 操作数已经够填满签名（变长折叠会给更多）：没有要按名补的形参。
    if operands.len() >= compiled.signature.params.len() {
        return Ok(operands.to_vec());
    }
    let plan = crate::op_meta::binding_plan(
        &compiled
            .formula
            .params
            .iter()
            .map(|param| param.name.as_str())
            .collect::<Vec<_>>(),
        operands.len(),
    );
    let mut bound: Vec<(Value, Unit)> = Vec::with_capacity(plan.len());
    for (param, slot) in compiled.formula.params.iter().zip(plan) {
        match slot {
            crate::op_meta::Slot::Operand(index) => bound.push(operands[index].clone()),
            crate::op_meta::Slot::Param(name) => {
                let raw = node.params.get(name.as_str()).ok_or_else(|| {
                    missing(format!(
                        "`{}` 的形参 `{}` 没有来源：既没有对应的第 {} 个操作数，节点 params 里\
                         也没有 `{}`；缺参数不补默认值（口径必须写进 IR 文档）",
                        node.op,
                        param.name,
                        index_of(&compiled.formula.params, name.as_str()),
                        name
                    ))
                })?;
                if !numeric(raw) {
                    return Err(error(format!(
                        "`{}` 的 params.{} 必须是数字或矩形数字数组",
                        node.op, param.name
                    )));
                }
                let unit = match &param.ty.base {
                    // 声明点名了单位（`a: scalar`）就是要求。
                    atlas_formula::Base::Named(unit) => unit.clone(),
                    // 单位变量/表达式说不出具名单位：写进 params 的字面量以它所喂的那个量
                    // 的单位计（端口声明）——`@source=` 常量源与仿射偏移 `b: u` 都是这一条。
                    _ => port.identity.unit.clone(),
                };
                bound.push((raw.clone(), unit));
            }
        }
    }
    Ok(bound)
}

/// 形参在签名里的位置（报错用：点名第几个操作数没给）。
fn index_of(params: &[atlas_formula::Param], name: &str) -> usize {
    params
        .iter()
        .position(|param| param.name == name)
        .map_or(1, |index| index + 1)
}

/// 节点唯一输出端口（内部算子只产出一个端口）。
fn single_port(node: &ComputationNode) -> Result<&NodePort, Failure> {
    if node.outputs.len() != 1 {
        return Err(error(format!(
            "内部 op `{}` 只产出一个端口，节点 `{}` 声明了 {} 个；多端口请交给外部执行器",
            node.op,
            node.id,
            node.outputs.len()
        )));
    }
    Ok(&node.outputs[0])
}

/// 把一份输入读成真实语料数量；只支持带 uri 的输入。
fn corpus_file(node: &ComputationNode, env: &Env<'_>, _port: &NodePort) -> Result<(Value, Unit), Failure> {
    if node.args.len() != 1 {
        return Err(error(format!(
            "`{}` 需要恰好一个操作数，收到 {} 个",
            node.op,
            node.args.len()
        )));
    }
    let arg = &node.args[0];
    let Some(input_id) = arg.input.as_deref() else {
        return Err(error(format!(
            "`{}` 的操作数必须引用一份输入（带 uri），不能引用节点或对象",
            node.op
        )));
    };
    let Some(input) = env.inputs.get(input_id) else {
        return Err(error(format!(
            "操作数引用的输入 `{input_id}` 不存在（校验应已拦住）"
        )));
    };
    let Some(uri) = input
        .uri
        .as_deref()
        .map(str::trim)
        .filter(|uri| !uri.is_empty())
    else {
        return Err(error(format!(
            "输入 `{input_id}` 没有 uri；`{}` 按文件读取，不猜内联值",
            node.op
        )));
    };
    super::corpus_handler(node, input, uri)
}

/// 数组 / 字符串的元素数。
fn array_length(
    node: &ComputationNode,
    env: &Env<'_>,
    _port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    // 张量地址的长度来自声明形状：这是结构事实，不需要读载荷。
    if let Some(arg) = node.args.first() {
        if let Some(input) = arg
            .input
            .as_deref()
            .and_then(|id| env.inputs.get(id))
            .filter(|input| input.value.is_none())
        {
            if let Some(tensor) = &input.tensor {
                let count: u64 = tensor.shape.iter().product();
                if count == 0 {
                    return Err(error(format!(
                        "输入 `{}` 的张量形状 {} 含 0 维；没有元素可计数",
                        input.id,
                        tensor
                            .shape
                            .iter()
                            .map(|dim| dim.to_string())
                            .collect::<Vec<_>>()
                            .join("×")
                    )));
                }
                return Ok((json!(count), Unit::Count));
            }
        }
    }
    let operands = value_operands(node, env)?;
    if operands.len() != 1 {
        return Err(error(format!(
            "`{}` 需要恰好一个操作数，收到 {} 个",
            node.op,
            operands.len()
        )));
    }
    let count = match &operands[0].0 {
        Value::Array(items) => items.len() as u64,
        Value::String(text) => text.chars().count() as u64,
        _ => return Err(error(format!("`{}` 只接受数组或字符串；数字没有长度", node.op))),
    };
    Ok((json!(count), Unit::Count))
}

/// 两个同单位数组的共享不同元素数。
fn set_overlap(
    node: &ComputationNode,
    env: &Env<'_>,
    _port: &NodePort,
) -> Result<(Value, Unit), Failure> {
    let operands = value_operands(node, env)?;
    two_operands(&operands, &node.op)?;
    if operands[0].1 != operands[1].1 {
        return Err(error(format!(
            "`{}` 的操作数单位 `{}` 与 `{}` 不一致；集合元素必须同单位",
            node.op,
            operands[0].1.as_str(),
            operands[1].1.as_str()
        )));
    }
    let (left, right) = match (&operands[0].0, &operands[1].0) {
        (Value::Array(left), Value::Array(right)) => (left, right),
        _ => {
            return Err(error(format!(
                "`{}` 需要两个数组操作数；标量没有集合语义",
                node.op
            )))
        }
    };
    let left: BTreeSet<String> = left
        .iter()
        .map(crate::value::canonical_json)
        .collect::<Result<_, _>>()
        .map_err(|reason| {
            error(format!("`{}` 的集合元素无法稳定序列化：{reason}", node.op))
        })?;
    let right: BTreeSet<String> = right
        .iter()
        .map(crate::value::canonical_json)
        .collect::<Result<_, _>>()
        .map_err(|reason| {
            error(format!("`{}` 的集合元素无法稳定序列化：{reason}", node.op))
        })?;
    let count = left.intersection(&right).count() as u64;
    Ok((json!(count), Unit::Count))
}
