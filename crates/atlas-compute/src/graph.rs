//! 算术图的图级规则：闭包、动作语义、边单位。
//!
//! 这三条规则只读图本身，不访问模型、不需要 GPU，可以在产物门离线跑。
//! 它们不替代 [`crate::validate`] 的结构校验（引用 ground、DAG 无环），
//! 而是在结构成立之后追问：
//!
//! 1. **这个值有消费方吗**：节点输出必须被下游节点引用，或被登记成输出（终点）；
//!    两者都没有就是装饰值（`graph.orphan_value`）。
//! 2. **这是算术还是动作**：动作词开头的 op（`train.*` / `apply.*` / `decide.*`）
//!    不是求值，不能混进算术包；它们只能作为 dispatch 的 proposal
//!    （`graph.no_action_semantics`）。
//! 3. **边两端单位相等吗**：对内建算子，操作数单位必须与端口单位一致；
//!    不同单位不做隐式换算（`graph.unit_equality`）。
//! 4. **跨 tokenizer 的 token 级量能直接合并吗**：两个 tokenizer 的
//!    `nat/token` / `bit/token` 只有在归一化节点（输出换成 `nat/char` 等
//!    与 token 无关的单位）之后才可比（`graph.comparability`）。
//! 5. **两个操作数是同一个测量关系吗**：内建同量算子（或节点显式声明
//!    `operand_identity: same_quantity`）要求两侧的 scope / condition / estimator /
//!    task / frame 与条件 facet 一致（`graph.identity_comparability`）。
//! 6. **两个切片在同一坐标系吗**：`parameter.*` / `vector.*` 的相减、距离、夹角、
//!    投影要求两侧 `frame` 相等、`transforms` **按顺序**相等、`shape` 完全相等；
//!    不成立就拒绝建边并给 `incomparable`，缺声明给 `undetermined`，两者都不带值、
//!    都不静默换算（`graph.parameter_frame_comparability` /
//!    `graph.vector_frame_comparability`，见 DESIGN_INTERNAL_SPACE_20261025 §2.4 / §3）。

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::Unit;

use crate::contract::{Computation, ComputationInput, ComputationNode, NodeArg, NodePort};
use crate::identity::Level;

mod formula;
mod frame_comparability;
mod identity;
mod identity_compare;

use identity_compare::operand_identity_violations;

/// 节点输出既没有下游引用、也没有登记为输出。
pub const RULE_ORPHAN: &str = "graph.orphan_value";
/// op 以训练 / 裁定动作词开头。
pub const RULE_NO_ACTION: &str = "graph.no_action_semantics";
/// 边两端单位不相等。
pub const RULE_UNIT: &str = "graph.unit_equality";
/// 级别与算术来源不符。
pub const RULE_LEVEL: &str = "graph.level_discipline";
/// 跨 tokenizer 的 token 级量没有经过归一化节点就建边。
pub const RULE_COMPARABILITY: &str = "graph.comparability";
/// 边两端操作数不是同一个测量关系（显式声明 `operand_identity: same_quantity` 时生效）。
pub const RULE_IDENTITY_COMPARABILITY: &str = "graph.identity_comparability";
/// 两个 `ParameterSlice` 的 frame / 变换链 / 形状不一致却被相减或比较。
pub const RULE_PARAMETER_FRAME: &str = "graph.parameter_frame_comparability";
/// 两个 `VectorSlice` 的 frame / 变换链 / 形状不一致却被相减或比较。
pub const RULE_VECTOR_FRAME: &str = "graph.vector_frame_comparability";
/// 元数 ≥ 2 的算子，`args[].port` 没有命名成声明的形参名、重复、或没占满前缀。
///
/// 为什么这是一条图规则而不是风格问题：[`crate::op_meta::binding_plan`] 把实参按**位置**
/// 接到前 N 个形参上。名字与位置都不核对时，`ratio(n, d)` 写反顺序会静默算成倒数（实测
/// `port: "banana"` 曾通过 `compute check`）。现在二元及以上必须写形参名，并由
/// [`crate::op_meta::operand_order`] 按名归位，书写顺序不再决定谁喂谁；一元 op 保留
/// `contract.rs` 定义的开放角色名（一元不存在顺序歧义，强改名只会把既有文档判死）。
pub const RULE_ARG_PORTS: &str = "graph.arg_ports";

/// op 未声明，或仅声明的内核算子缺少 `@effect`，却声明了级别。
///
/// 动作 / 读数由声明决定，不由算子名里的词根猜：`train.lora` 若未声明会落在这条
/// 规则上；若声明了就必须写 `@effect=read|action`，写 `action` 的由
/// [`RULE_NO_ACTION`] 拦。这样新增算子只需加 `declare`，不需要改 Rust 词表。
pub const RULE_OP_DECLARED: &str = "graph.op_declared";

/// 一条图级违规：规则 id + 可读原因。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphViolation {
    /// 规则 id（`graph.*`）。
    pub rule: &'static str,
    /// 具体原因（带节点 / 端口 / 单位）。
    pub message: String,
    /// 让这条边变得合法需要补什么；空表示没有已知的可逆路径。
    pub unlock: Vec<String>,
}

impl std::fmt::Display for GraphViolation {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "[{}] {}", self.rule, self.message)?;
        if !self.unlock.is_empty() {
            write!(formatter, "（解锁条件：{}）", self.unlock.join("；"))?;
        }
        Ok(())
    }
}

fn violation(rule: &'static str, message: impl Into<String>) -> GraphViolation {
    GraphViolation {
        rule,
        message: message.into(),
        unlock: Vec::new(),
    }
}

/// 与 [`violation`] 相同，但带上「怎么解锁」的提示。
pub(crate) fn violation_unlocked(
    rule: &'static str,
    message: impl Into<String>,
    unlock: Vec<String>,
) -> GraphViolation {
    GraphViolation {
        rule,
        message: message.into(),
        unlock,
    }
}

impl Computation {
    /// 图级违规；返回空表示图闭包、动作语义与边单位都成立。
    pub fn graph_violations(&self) -> Vec<GraphViolation> {
        let owned_formulas = self.formula_library().ok();
        let formulas: &atlas_formula::Library = match &owned_formulas {
            Some(library) => library,
            None => atlas_formula::library(),
        };
        let nodes: BTreeMap<&str, &ComputationNode> = self
            .nodes
            .iter()
            .map(|node| (node.id.as_str(), node))
            .collect();
        let inputs: BTreeMap<&str, &ComputationInput> = self
            .inputs
            .iter()
            .map(|input| (input.id.as_str(), input))
            .collect();
        let objects: BTreeMap<&str, &crate::identity::ComputationObject> = self
            .objects
            .iter()
            .map(|object| (object.id.as_str(), object))
            .collect();
        let terminal = terminal_ports(self);
        let mut out = Vec::new();

        for node in &self.nodes {
            if let Some(decl) = formulas.op_decl(&node.op) {
                if decl.is_action() {
                    out.push(violation_unlocked(
                        RULE_NO_ACTION,
                        format!(
                            "节点 `{}` 的 op `{}` 在声明里标为动作类效果 `{}`；算术包只做求值，\
                             训练 / 裁定动作请作为 `atlas.computation_dispatch/2` 的 proposal \
                             交给外部执行器，由用户裁定",
                            node.id,
                            node.op,
                            decl.effect.as_deref().unwrap_or("action")
                        ),
                        vec![
                            "把该节点移出算术包，写成 dispatch 的 proposal；若声明写错了，\
                             改 @effect=read"
                                .to_string(),
                        ],
                    ));
                }
            }
            out.extend(level_violations(node, formulas));
            for port in &node.outputs {
                if terminal.contains(&(node.id.as_str(), port.name.as_str())) {
                    continue;
                }
                if consumed_by_downstream(node, port, &nodes) {
                    continue;
                }
                out.push(violation(
                    RULE_ORPHAN,
                    format!(
                        "节点 `{}` 的端口 `{}` 既没有下游节点引用，也没有登记为 outputs；\
                         没有消费方的值是装饰，请接上下游或登记为输出",
                        node.id, port.name
                    ),
                ));
            }
            out.extend(unit_violations(node, &nodes, &inputs, formulas));
            out.extend(arg_port_violations(node, formulas));
            out.extend(comparability_violations(node, &nodes, &inputs, &objects));
            out.extend(operand_identity_violations(node, &nodes, &inputs, &objects, formulas));
            out.extend(frame_comparability::violations(node, &inputs, formulas));
        }
        out
    }
            }

impl Computation {
    /// 产物闸的声明完整性：未声明却带级别的节点、仅声明内核缺 `@effect` 的节点。
    ///
    /// **不进入 [`Computation::graph_violations`]**：未声明 op 在执行路径上的合法终态是
    /// `needs_backend`（外部执行器可能提供它），不能因此把整包判死。`atlas check`
    /// 用它做产物门；`compute check|run` 不用。
    pub fn op_declaration_violations(&self) -> Vec<GraphViolation> {
        let owned = self.formula_library().ok();
        let formulas: &atlas_formula::Library = match &owned {
            Some(library) => library,
            None => atlas_formula::library(),
        };
        let mut out = Vec::new();
        for node in &self.nodes {
            match formulas.op_decl(&node.op) {
                None if node.level != Level::Unknown => out.push(violation_unlocked(
                    RULE_OP_DECLARED,
                    format!(
                        "节点 `{}` 的 op `{}` 未在公式 / 声明库中定义，却声明了级别 `{}`；\
                         未定义的算子不能冒充读数，也不能靠名字里的动词判断它是不是动作",
                        node.id,
                        node.op,
                        node.level.as_str()
                    ),
                    vec![
                        "在 formulas/*.atlas（或文档的 meta.formula_sources）里 declare 该 op 的\
                         签名、@level 与 @effect=read|action；或把 level 留空，交给 needs_backend"
                            .to_string(),
                    ],
                )),
                Some(decl)
                    if decl.formula.is_none() && decl.effect.is_none() && node.level != Level::Unknown =>
                {
                    out.push(violation_unlocked(
                        RULE_OP_DECLARED,
                        format!(
                            "节点 `{}` 的 op `{}` 是仅声明的内核算子，但声明缺少 `@effect`；\
                             无法从声明区分读数和动作（公式背书的算子才默认 read）",
                            node.id, node.op
                        ),
                        vec![
                            "在该 declare 上补 @effect=read（读数）或 @effect=action\
                             （动作，只能进 proposal）"
                                .to_string(),
                        ],
                    ))
                }
                _ => {}
            }
        }
        out
    }
}

/// 级别纪律：级别由算术来源决定，不能按需要标注。
///
/// - L2 必须可离线复算：未知 / 后端 op 不能声明 L2；
/// - 纯内建算术不能冒充 L1：它不触及模型或语料；
/// - L3 只消费已存在的值，不直接读 inputs（跨格点 / 跨模型的聚合）。
fn level_violations(
    node: &ComputationNode,
    formulas: &atlas_formula::Library,
) -> Vec<GraphViolation> {
    let pure = is_pure_arithmetic(&node.op, formulas);
    let mut out = Vec::new();
    match node.level {
        Level::L2 if !pure && !is_slice_op(&node.op, formulas) => out.push(violation(
            RULE_LEVEL,
            format!(
                "节点 `{}`（`{}`）声明 L2，但该 op 由外部后端执行；L2 必须是不访问模型、\
                 可离线复算的派生量",
                node.id, node.op
            ),
        )),
        Level::L1 if pure => out.push(violation(
            RULE_LEVEL,
            format!(
                "节点 `{}`（`{}`）声明 L1，但该 op 是 Atlas 内建纯算术；\
                 原始测量必须触及模型 / 语料 / 硬件",
                node.id, node.op
            ),
        )),
        Level::L3 => {
            for arg in &node.args {
                if arg.input.is_some() || arg.object.is_some() {
                    out.push(violation(
                        RULE_LEVEL,
                        format!(
                            "节点 `{}` 声明 L3 却直接引用 inputs / objects；L3 只能消费\
                             已存在的值，原始输入 / 对象请先经过 L1 节点",
                            node.id
                        ),
                    ));
                    break;
                }
            }
        }
        _ => {}
    }
    if is_object_op(&node.op, formulas) && node.level != Level::L1 {
        out.push(violation(
            RULE_LEVEL,
            format!(
                "节点 `{}`（`{}`）读取 L0 对象声明，必须记 L1；\
                 声明读取不是离线派生，也不是跨格点裁定",
                node.id, node.op
            ),
        ));
    }
    if is_slice_op(&node.op, formulas) && node.level != Level::L1 {
        out.push(violation(
            RULE_LEVEL,
            format!(
                "节点 `{}`（`{}`）读取切片声明里的真实载荷，必须记 L1（设计 §2.2：需要访问\
                 真实参数 / 向量值）；载荷没内联时该节点如实记 `needs_backend`，\
                 取回之后仍然是原始读数，不是离线派生",
                node.id, node.op
            ),
        ));
    }
    out
}

/// Atlas 内建的纯算术（L2 候选）。它们不访问模型、语料或硬件。
///
/// 数学原语和计算包中成功编译的公式都是可离线复算的 L2 算术。
fn is_pure_arithmetic(op: &str, formulas: &atlas_formula::Library) -> bool {
    crate::op_meta::level(op, formulas) == Level::L2
}

/// 读取 L0 对象声明的算子：由声明的 `@family=object` 判定（设计 §2.2），
/// 不再按 `atlas.object.` 前缀猜。它们触达真实对象，必须如实记 L1。
fn is_object_op(op: &str, formulas: &atlas_formula::Library) -> bool {
    formulas
        .op_decl(op)
        .is_some_and(|decl| decl.family.as_deref() == Some("object"))
}

/// 切片寻址算子：名单只来自 IR 声明（family 落在切片族），不在这里猜。
fn is_slice_op(op: &str, formulas: &atlas_formula::Library) -> bool {
    crate::op_meta::is_slice_operator(op, formulas)
}

/// 被登记为终点的 (node, port) 集合。端口为空时取唯一端口。
fn terminal_ports(computation: &Computation) -> BTreeSet<(&str, &str)> {
    let mut out = BTreeSet::new();
    for declared in &computation.outputs {
        let Some(node) = computation
            .nodes
            .iter()
            .find(|node| node.id == declared.node)
        else {
            continue;
        };
        let name = if declared.port.trim().is_empty() {
            match node.outputs.as_slice() {
                [only] => only.name.as_str(),
                _ => continue,
            }
        } else {
            declared.port.as_str()
        };
        out.insert((node.id.as_str(), name));
    }
    out
}

/// 该端口是否被别的节点当作操作数引用。
fn consumed_by_downstream(
    node: &ComputationNode,
    port: &NodePort,
    nodes: &BTreeMap<&str, &ComputationNode>,
) -> bool {
    nodes.values().any(|consumer| {
        consumer.id != node.id
            && consumer.args.iter().any(|arg| {
                arg.node.as_deref() == Some(node.id.as_str())
                    && if arg.output.trim().is_empty() {
                        node.outputs.len() == 1
                    } else {
                        arg.output == port.name
                    }
            })
    })
}

/// 内建算子的边单位规则：**算子自己声明的类型代数就是这条规则**（设计 §2.2）。
///
/// 统一的判据，不认算子名：把声明（或它引用的公式体）的参数类型用操作数端口的单位与秩
/// **实例化**，再要求实例化出来的返回单位与输出端口的单位一致。
///
/// * 变长折叠算子（声明带 `@fold=`，如 `atlas.add`）：相邻两条边逐对核对——这就是过去
///   手写的「加减仿射是同量边」，现在从声明读出；
/// * 形参多于操作数：剩下的按名从 `node.params` 取（口径参数进 IR，见 [`formula::effective_args`]）；
/// * `declare`-only（无公式体）的结构原语（`atlas.length` / `atlas.overlap_count` /
///   `atlas.object.has` / 语料读数）：用它声明的参数与返回类型；
/// * 单位或秩说不出来的边**不核对**：未知不是不相等，这类边由求值端如实记
///   `missing` / `needs_backend`；没有声明的 op（外部执行器的词表）同样不猜。
/// 端口名核对：元数 ≥ 2 的算子，每个操作数的 `port` 必须是那条签名声明的形参名，且不重复。
///
/// 为什么只在元数 ≥ 2 时要求：`contract.rs` 把 `port` 定义为**开放词表的角色名**，绑定按位置
/// 发生。一元 op 没有顺序歧义，写 `corpus` 还是 `text` 都不可能被算反——在那里强求形参名
/// 只会把既有文档判死，属于无收益的收紧。二元及以上才存在「名字写对、顺序写反 ⇒ 静默算成
/// 另一个量」（`ratio(n, d)` 变成 `ratio(d, n)` 就是倒数），所以名字必须可解析、必须唯一，
/// 由 [`crate::op_meta::operand_order`] 据此把实参重排到形参顺序，让**顺序不再决定语义**。
/// 折叠算子（`@fold`）实参多于签名，按同一条二元签名循环命名，同样要求可解析。
fn arg_port_violations(
    node: &ComputationNode,
    formulas: &atlas_formula::Library,
) -> Vec<GraphViolation> {
    if node.args.is_empty() {
        return Vec::new();
    }
    let Some(decl) = formulas.op_decl(&node.op) else {
        return Vec::new();
    };
    let arity = decl.param_names.len();
    if arity < 2 {
        return Vec::new();
    }
    // 折叠算子（`@fold`）按相邻成对逐对核对，端口名会重复出现：那里只要求名字可解析。
    let fold = decl.fold_formula.is_some();
    let mut out = Vec::new();
    let mut seen: Vec<&str> = Vec::new();
    for arg in &node.args {
        if !decl.param_names.iter().any(|name| name == &arg.port) {
            out.push(violation_unlocked(
                RULE_ARG_PORTS,
                format!(
                    "节点 `{}`（`{}`）的操作数端口 `{}` 不是那条签名声明的形参名（形参只有 {}）；\
                     这个 op 元数是 {arity}，端口名必须写形参名，否则按位置绑定时名字与实际喂的形参\
                     可能对不上，算出一个看起来没错的量",
                    node.id,
                    node.op,
                    arg.port,
                    decl.param_names
                        .iter()
                        .map(|name| format!("`{name}`"))
                        .collect::<Vec<_>>()
                        .join(" / ")
                ),
                vec![format!("把 `port` 改成 {} 之一", decl.param_names.iter()
                    .map(|name| format!("`{name}`")).collect::<Vec<_>>().join(" / "))],
            ));
            continue;
        }
        if !fold && seen.contains(&arg.port.as_str()) {
            out.push(violation_unlocked(
                RULE_ARG_PORTS,
                format!(
                    "节点 `{}`（`{}`）有两个操作数都声称喂形参 `{}`：一个形参只能接一个实参",
                    node.id, node.op, arg.port
                ),
                vec![format!("把第二个端口的 `port` 改成 `{}` 之外的形参名", arg.port)],
            ));
            continue;
        }
        seen.push(arg.port.as_str());
    }
    // 端口名可解析还不够：绑定计划把「前 k 个形参接实参、其余按名从 params 补」当作前提，
    // 所以实参要么按声明顺序占满前缀，要么把整条签名排满（此时由 `operand_order` 按名归位）。
    if out.is_empty() && !fold && node.args.len() < arity {
        let prefix_ok = node
            .args
            .iter()
            .enumerate()
            .all(|(index, arg)| arg.port == decl.param_names[index]);
        if !prefix_ok {
            out.push(violation_unlocked(
                RULE_ARG_PORTS,
                format!(
                    "节点 `{}`（`{}`）只给了 {} 个操作数却命名成 {:?}：形参 {:?} 的前 {} 位是 {:?}；\
                     没有覆盖到的形参走节点 params 按名补，因此实参必须按声明顺序占满前缀",
                    node.id,
                    node.op,
                    node.args.len(),
                    node.args.iter().map(|arg| arg.port.as_str()).collect::<Vec<_>>(),
                    decl.param_names,
                    node.args.len(),
                    &decl.param_names[..node.args.len()]
                ),
                vec![format!(
                    "把端口改成 {:?}，或把缺的形参写进节点 params",
                    &decl.param_names[..node.args.len()]
                )],
            ));
        }
    }
    out
}

fn unit_violations(
    node: &ComputationNode,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    formulas: &atlas_formula::Library,
) -> Vec<GraphViolation> {
    let Some(decl) = formulas.op_decl(&node.op) else {
        return Vec::new();
    };
    let Some(port) = node.outputs.first() else {
        return Vec::new();
    };
    let Some(types) = formula::effective_args(node, nodes, inputs, formulas, decl, port) else {
        return Vec::new();
    };
    if types.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::new();
    // 逐组实参调用同一条类型代数：折叠算子按相邻边成对核对，其余一次核对全部实参。
    let probes: Vec<Vec<atlas_formula::ShapedArg>> = if decl.fold_formula.is_some() {
        match types.len() {
            1 => vec![vec![types[0].clone(), types[0].clone()]],
            count => (1..count).map(|index| vec![types[0].clone(), types[index].clone()]).collect(),
        }
    } else {
        vec![types]
    };
    let mut derived = Vec::new();
    for probe in probes {
        match formulas.check_op_call(&node.op, &probe) {
            Some(Ok(unit)) => derived.push(unit),
            Some(Err(problems)) => out.extend(problems.into_iter().map(|problem| {
                violation(
                    RULE_UNIT,
                    format!(
                        "节点 `{}`（`{}`）：{}",
                        node.id,
                        node.op,
                        problem_message(problem)
                    ),
                )
            })),
            None => return Vec::new(),
        }
    }
    // 返回单位核对：声明的具名单位不需要实参就能核对（结构原语恒如此）；
    // 单位变量或单位表达式要由这一组实参实例化，实参说不清时跳过。
    let wants: Vec<Unit> = match &decl.signature.ret.base {
        atlas_formula::Base::Named(unit) => vec![unit.clone()],
        _ if out.is_empty() => derived,
        _ => Vec::new(),
    };
    for want in wants {
        if atlas_formula::equivalent_units(&want, &port.identity.unit) {
            continue;
        }
        out.push(violation(
            RULE_UNIT,
            format!(
                "节点 `{}`（`{}`）的输出单位必须是 {}，端口 `{}` 声明的是 `{}`；\
                 不同单位不做隐式换算",
                node.id,
                node.op,
                want.as_str(),
                port.name,
                port.identity.unit.as_str()
            ),
        ));
    }
    out
}

/// 一条类型问题的人话（措辞在调用点，判定只有一份）。
fn problem_message(problem: atlas_formula::check::CallProblem) -> String {
    use atlas_formula::check::CallProblem;
    match problem {
        CallProblem::Unit {
            index,
            actual,
            expected,
            bound_by,
        } => match bound_by {
            Some(other) => format!(
                "第 {index} 个操作数单位 `{}` 与第 {other} 个的 `{}` 不一致；同一个单位变量\
                 必须由同一个实际单位实例化（比值、交集、同量加减没有跨单位的一侧，也不做隐式换算）",
                actual.as_str(),
                expected.as_str()
            ),
            None => format!(
                "第 {index} 个操作数单位 `{}` 与声明要求的 `{}` 不一致；不同单位不做隐式换算",
                actual.as_str(),
                expected.as_str()
            ),
        },
        CallProblem::Rank {
            index,
            declared,
            actual,
        } => format!(
            "第 {index} 个操作数需要{}，实际是{}；不展平、不重塑",
            declared.label(),
            actual.label()
        ),
        CallProblem::Type { message, .. } => message,
    }
}

/// JSON 值的秩（沿第一条数组链数维数）；不是数字也不是矩形数组返回 `None`。
pub(crate) fn json_rank(value: &serde_json::Value) -> Option<atlas_formula::Rank> {
    let mut current = value;
    let mut dimensions = 0;
    while let Some(items) = current.as_array() {
        dimensions += 1;
        match items.first() {
            Some(first) => current = first,
            None => break,
        }
    }
    match dimensions {
        0 if value.is_number() => Some(atlas_formula::Rank::Scalar),
        1 => Some(atlas_formula::Rank::Vector),
        2 => Some(atlas_formula::Rank::Matrix),
        // 秩 ≥ 3 如实报出**实际维数**。以前这一档塌成 `Vector`，等于「载荷到底是几秩」这件事
        // 在类型闸面前没有事实可说：声明 `u[,,]` 的算子（新分发的 `atlas.head_mean` 要 rank-3
        // 载荷）对着真的 rank-3 张量被报成「秩 1 数组」，模板因此进不来。
        // 注意这只改「实际是几秩」这一侧：**声明秩仍然是下限** —— 标量/向量公式对更高秩的载荷
        // 按元素提升、形状保持，那是 `crates/atlas-compute/tests/user_formulas.rs` 钉着的既有
        // 语义（`existing_high_rank_elementwise_formula_keeps_its_shape`），不在这里改。
        3.. => Some(atlas_formula::Rank::Tensor(dimensions)),
        _ => None,
    }
}

/// 操作数的来源单位：输入内联 unit 或上游端口 unit；拿不到返回 `None`。
fn source_unit(
    arg: &NodeArg,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
) -> Option<Unit> {
    if let Some(id) = arg.input.as_deref() {
        return inputs.get(id).and_then(|input| input.unit.clone());
    }
    let node = nodes.get(arg.node.as_deref()?)?;
    let port = if arg.output.trim().is_empty() {
        match node.outputs.as_slice() {
            [only] => only,
            _ => return None,
        }
    } else {
        node.outputs.iter().find(|port| port.name == arg.output)?
    };
    Some(port.identity.unit.clone())
}

/// token 级单位：数值的分母是 token（`token` 因子的净指数为 −1），
/// 只有同一 tokenizer 下的两个值可比。
///
/// 这是**单位代数**上的判定，不是单位名清单：`nat/token`、`bit/token`、`bits/token`、
/// 甚至 `nat/(token^2)` 里 `token` 的净指数都是 −1（最后一个是 −2，故不算），
/// 由 [`token_exponent`] 从代数读出，不再写死 `"nat/token" | "bit/token" | …`。
fn is_token_normalized(unit: &Unit) -> bool {
    token_exponent(unit) == -1
}

/// 单位代数里 `token` 因子的净指数（按 `*` / `/` 与 `^` 逐因子累加，无名单）。
///
/// 分母（`/` 之后的因子，直到下一个 `*`）对指数取负；`^k` 是整数幂。
fn token_exponent(unit: &Unit) -> i32 {
    let label = unit.as_str();
    let mut exponent = 0i32;
    let mut denominator = false;
    let mut chars = label.chars().peekable();
    loop {
        // 读一个因子名（到 `*` / `/` / `^` 为止）。
        let mut name = String::new();
        while let Some(&ch) = chars.peek() {
            if matches!(ch, '*' | '/' | '^') {
                break;
            }
            name.push(ch);
            chars.next();
        }
        // 可选 `^k`（整数幂）。
        let mut power = 1i32;
        if chars.peek() == Some(&'^') {
            chars.next();
            let mut digits = String::new();
            if chars.peek() == Some(&'-') {
                digits.push('-');
                chars.next();
            }
            while let Some(&ch) = chars.peek() {
                if ch.is_ascii_digit() {
                    digits.push(ch);
                    chars.next();
                } else {
                    break;
                }
            }
            power = digits.parse::<i32>().unwrap_or(1);
        }
        if name == "token" {
            exponent += if denominator { -power } else { power };
        }
        match chars.next() {
            Some('*') => denominator = false,
            Some('/') => denominator = true,
            _ => break,
        }
    }
    exponent
}

/// 操作数指向的对象声明的 tokenizer。
///
/// 解析链固定：`ValueIdentity.model` → input / object → facet `tokenizer`。
/// 任何一环没声明都返回 `None`；unknown 不参与拒绝，避免把「不知道」误判成
/// 「不同」。
fn arg_tokenizer(
    arg: &NodeArg,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> Option<String> {
    let model = if let Some(id) = arg.input.as_deref() {
        inputs.get(id).and_then(|input| input.object.as_deref())
    } else {
        let node = nodes.get(arg.node.as_deref()?)?;
        let port = if arg.output.trim().is_empty() {
            match node.outputs.as_slice() {
                [only] => only,
                _ => return None,
            }
        } else {
            node.outputs.iter().find(|port| port.name == arg.output)?
        };
        port.identity.model.as_deref()
    }?;
    if let Some(object) = objects.get(model) {
        return object.tokenizer().map(str::to_string);
    }
    // model 也可以直接写 input id：input.object → object。
    inputs
        .get(model)
        .and_then(|input| input.object.as_deref())
        .and_then(|id| objects.get(id))
        .and_then(|object| object.tokenizer())
        .map(str::to_string)
}

/// 跨 tokenizer 合并规则。
///
/// 只在「消费节点的输出仍是 token 级」时触发：说明这不是归一化节点，
/// 两个不同 tokenizer 的 token 级值被直接算术合并了。输出换成
/// `nat/char` 等与 token 无关的单位时，该节点本身就是归一化，允许。
fn comparability_violations(
    node: &ComputationNode,
    nodes: &BTreeMap<&str, &ComputationNode>,
    inputs: &BTreeMap<&str, &ComputationInput>,
    objects: &BTreeMap<&str, &crate::identity::ComputationObject>,
) -> Vec<GraphViolation> {
    if !node
        .outputs
        .iter()
        .any(|port| is_token_normalized(&port.identity.unit))
    {
        return Vec::new();
    }
    let mut declared: BTreeSet<String> = BTreeSet::new();
    for arg in &node.args {
        let unit = source_unit(arg, nodes, inputs);
        if unit
            .as_ref()
            .map_or(true, |unit| !is_token_normalized(unit))
        {
            continue;
        }
        if let Some(tokenizer) = arg_tokenizer(arg, nodes, inputs, objects) {
            declared.insert(tokenizer);
        }
    }
    if declared.len() < 2 {
        return Vec::new();
    }
    vec![violation(
        RULE_COMPARABILITY,
        format!(
            "节点 `{}` 直接合并了不同 tokenizer 的 token 级值（{}）；\
             跨 tokenizer 的 CE 必须先经过输出为 `nat/char`（或其它与 token 无关单位）\
             的归一化节点，不能隐式换算",
            node.id,
            declared.into_iter().collect::<Vec<_>>().join(" / ")
        ),
    )]
}

#[cfg(test)]
mod tests;
