//! 算子元数据：**一张签名的读者**，不再是一张表。
//!
//! 之前这里手写两份表（`PRIMITIVES` 结构算子 + `SLICE_OPERATORS` 切片算子），
//! 把同一件事散在四处：求值名单、层级推断、图的「纯算术」名单、操作数身份名单——
//! 加一个算子要改 Rust，漏一处就静默漂移。
//!
//! 现在**没有 Rust 算子表**：每个算子的 family / level / 元数 / 同量 / 可比性都住在
//! `crates/atlas-formula/formulas/*.atlas` 的 `declare` 记录里（设计 §2.2）。本模块只是
//! `atlas_formula::Library` 声明表的一层薄读者：把声明里的字符串（`family` / `level`）
//! 解释成 `atlas-compute` 认识的 `SliceFamily` / `Level`。这是**解读一个已声明的签名**，
//! 不是按算子名的能力闸门——`atlas-compute` 不认识任何具体算子名。

use atlas_formula::Library;

use crate::identity::Level;
use crate::slice_address::SliceFamily;

/// 一个内建结构算子的元数据（从 IR 声明装配，owned）。
#[derive(Debug, Clone)]
pub struct OpMeta {
    /// 算子名。
    pub name: String,
    /// 算术层级。
    pub level: Level,
    /// 操作数是否必须是同一个量。
    pub same_quantity: bool,
}

/// 一个切片寻址算子的元数据（从 IR 声明装配，owned）。
#[derive(Debug, Clone)]
pub struct SliceOpMeta {
    /// 算子名（`parameter.*` / `vector.*`）。
    pub name: String,
    /// 操作数解释成哪个切片契约。
    pub family: SliceFamily,
    /// 承载数学的工程公式名。
    pub formula: String,
    /// 操作数个数（来自被引用的公式签名）。
    pub arity: usize,
    /// 操作数是否必须属于同一个量（来自公式，绝不重复声明）。
    pub same_quantity: bool,
    /// 是否要求操作数切片两两可比。
    pub comparability: bool,
}

/// 把声明里的 family 字符串解释成切片族；不是切片族返回 `None`。
fn parse_family(family: Option<&str>) -> Option<SliceFamily> {
    match family? {
        "parameter" => Some(SliceFamily::Parameter),
        "vector" => Some(SliceFamily::Vector),
        _ => None,
    }
}

/// 把声明里的 level 字符串解释成层级。
fn parse_level(level: &str) -> Level {
    match level {
        "L1" => Level::L1,
        "L2" => Level::L2,
        "L3" => Level::L3,
        _ => Level::Unknown,
    }
}

/// 按名字查切片寻址算子（声明里 family 落在切片族时才是切片算子）。
pub fn slice_operator(op: &str, library: &Library) -> Option<SliceOpMeta> {
    let decl = library.op_decl(op)?;
    let family = parse_family(decl.family.as_deref())?;
    let formula = decl.formula.clone()?;
    Some(SliceOpMeta {
        name: op.to_string(),
        family,
        formula,
        arity: decl.arity,
        same_quantity: decl.same_quantity,
        comparability: decl.comparability,
    })
}

/// 是否是切片寻址算子。
pub fn is_slice_operator(op: &str, library: &Library) -> bool {
    slice_operator(op, library).is_some()
}

/// 这个 op 在 IR 声明表里有没有记录（结构读数 / 切片寻址 / 公式背书的都算）。
///
/// 区间求解用它判断「这个词表是 Atlas 认识的」，而不是再列一份算子名单。
pub fn is_declared(op: &str, library: &Library) -> bool {
    library.op_decl(op).is_some()
}

/// 是否是**触达产物**的结构读数：声明点名了内核（`@kernel=`），因此没有公式体。
/// 它们的区间只能收成点后由内建求值器读出。
pub fn is_structural(op: &str, library: &Library) -> bool {
    library
        .op_decl(op)
        .is_some_and(|decl| decl.kernel.is_some())
}

/// 字面量源算子（声明 `@source=`）：值从节点 params 读，不是按算子名认出来的。
pub fn is_literal_source(op: &str, library: &Library) -> bool {
    library
        .op_decl(op)
        .is_some_and(|decl| decl.source_param.is_some())
}

/// 该算子消费的公式名（数学的唯一来源）。
pub fn slice_formula(op: &str, library: &Library) -> Option<String> {
    slice_operator(op, library).map(|meta| meta.formula)
}

/// 该算子是否需要 frame / transforms / shape 可比性闸。
pub fn slice_comparability(op: &str, library: &Library) -> bool {
    library
        .op_decl(op)
        .is_some_and(|decl| decl.comparability && parse_family(decl.family.as_deref()).is_some())
}

/// 按名字查结构算子：声明-only（无公式体）的算子即结构原语。
pub fn primitive(op: &str, library: &Library) -> Option<OpMeta> {    let decl = library.op_decl(op)?;
    // 有公式体的是数学算子（走公式路径），不是结构原语。
    if !decl.is_declare_only() {
        return None;
    }
    Some(OpMeta {
        name: op.to_string(),
        level: parse_level(&decl.level),
        same_quantity: decl.same_quantity,
    })
}

/// 是否是内建结构算子。
pub fn is_primitive(op: &str, library: &Library) -> bool {
    primitive(op, library).is_some()
}

/// 算子的层级：直接读声明的 `@level` 字符串（结构 / 切片 / 数学都由声明给出）。
pub fn level(op: &str, formulas: &Library) -> Level {
    formulas
        .op_decl(op)
        .map(|decl| parse_level(&decl.level))
        .unwrap_or(Level::Unknown)
}

/// 该算子是否默认要求操作数属于同一个量（读声明，唯一一份，绝不重复）。
pub fn same_quantity(op: &str, formulas: &Library) -> bool {
    formulas
        .op_decl(op)
        .is_some_and(|decl| decl.same_quantity)
}

/// 一个实参槽位：值来自节点的操作数，还是来自 `node.params` 的那个名字。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Slot {
    /// 第 `usize` 个操作数（按位置）。
    Operand(usize),
    /// 形参名（按名从 `node.params[名字]` 取）。
    Param(String),
}

/// 形参 → 实参槽位的**唯一**一份绑定计划（求值、区间、反演与图规则共用）。
///
/// 规则只有两条，且都来自声明而不是算子名：
///
/// 1. 前 `operands` 个形参按位置接节点的操作数；
/// 2. 多出来的形参**按名**从 `node.params` 取——口径参数（仿射系数、log 钳位下限、
///    softmax epsilon、scale……）因此必须写进 IR 文档（设计 §2.1 / §3.2 PY-6）。
///    取不到就是缺（`missing`），绝不补默认值。
pub fn binding_plan<'a>(params: &[&'a str], operands: usize) -> Vec<Slot> {
    params
        .iter()
        .enumerate()
        .map(|(index, name)| {
            if index < operands {
                Slot::Operand(index)
            } else {
                Slot::Param((*name).to_string())
            }
        })
        .collect()
}

/// 端口名给出的实参归位表：返回 `formal 下标 -> 实参下标`（只有实参把整条签名排满时才有意义）。
///
/// [`binding_plan`] 的前提是「前 k 个形参按位置接实参」。当 k == 元数且端口名恰好把形参排满
/// 时，名字能承载比书写顺序更多的信息：按名归位，文档里的操作数顺序就不再决定谁喂谁
/// （`ratio` 的两个实参写反不再会静默算成倒数）。
///
/// 返回 `None` 表示保持位置绑定：一元 op（无顺序歧义）、只给前缀（其余形参按名从
/// `node.params` 补）、以及名字不可解析的形状——最后这一种由图规则 `graph.arg_ports` 判，
/// 这里不猜、也不静默接受。
pub fn operand_order(ports: &[&str], params: &[&str]) -> Option<Vec<usize>> {
    if params.len() < 2 || ports.len() != params.len() {
        return None;
    }
    let mut source: Vec<usize> = Vec::with_capacity(params.len());
    for name in params {
        let position = ports.iter().position(|port| port == name)?;
        source.push(position);
    }
    // 每个实参恰好被用一次：端口名重复时 `position` 会把两个形参指到同一个实参。
    let mut used: Vec<usize> = source.clone();
    used.sort_unstable();
    if used.iter().enumerate().any(|(index, value)| *value != index) {
        return None;
    }
    Some(source)
}

/// 按归位表把实参摆到形参顺序上（`source[formal] = 实参下标`）。
pub fn place_by_formal<T: Clone>(operands: &[T], source: &[usize]) -> Vec<T> {
    source.iter().map(|index| operands[*index].clone()).collect()
}
