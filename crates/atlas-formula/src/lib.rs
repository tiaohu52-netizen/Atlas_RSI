//! Atlas 的公式编译器：把 `.atlas` 工程公式解析、检查并求值。
//!
//! 数学表达式由 `.atlas` 公式定义，调用方使用公共的类型检查和求值。
//! 算子的数学定义写成公式（数据），由这里的通用编译器处理；Rust 只保留与数学原语
//! 一一对应的内核。
//!
//! 单位是代数：乘法加指数、除法减指数、开方折半；公式对单位多态
//! （`formula norm(x: u[]) -> u`），调用点用实际单位实例化。限制由类型推出，
//! 不靠逐算子白名单或强制收窄。
//!
//! 单位是**可选的声明数据**：类型位置写 `unknown` 表示「这里不声明单位」
//! （[`UNDECLARED_UNIT`]）。缺声明与无量纲是两个不同的事实——加减 / 比较 / 等式
//! 两侧只有一侧声明了单位时，判定是 `unknown`（未判定），不冒充一致；两侧都缺
//! 则跳过检查并如实记为「未检查」。量纲核对发生在**定义期**：
//! [`Library::from_sources`] 登记每条公式时调用 [`check::check_with_report`]，
//! 不一致就是具名错误（公式 id + 位置 + 两侧量纲），不是等到求值才报。
//! 逐处判定留在 [`Compiled::dimensions`]（[`dimension::Report`]）里可查。
//! 这里只做量纲代数，不做单位制换算、不猜物理常数。
//!
//! 形状（秩）同样是类型的一部分，不是运行时的猜测：`u[]` 是秩 1、`u[,]` 是秩 2，
//! `u[t,d]` / `u[,,]` 起是更高秩的张量，轴名（命名轴）由形状声明绑定，
//! 归约 / 缩并内核在体内按名字引用（`sum(x, d)`）。
//! 逐元素运算要求两侧同秩；`sum` / `size` / `count_zero` 这类全体归约对任何 ≥ 1 的秩
//! 都只有唯一含义，所以声明 `u[]` 的参数也能吃下更高秩的载荷（口径写在 `eval` 模块头）。
//! 任何一侧都不做静默展平或重塑：秩不成立就是编译期或调用点的类型错误，消息点名
//! 公式、操作数与两侧的秩；轴名找不到对应维度是 `axis` 类错误，不按位置猜。
//!
//! 管线：
//!
//! ```text
//! source → lexer → parser(AST) → checker(单位代数 + 多态统一) → evaluator(通用)
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::collections::BTreeMap;
use std::fmt;
use std::sync::OnceLock;

use atlas_core::Unit;

pub mod ad;
pub mod ast;
pub mod cert;
pub mod check;
pub mod dimension;
pub mod eval;
pub mod exact;
pub mod interval;
pub mod lexer;
pub mod normalize;
pub mod parser;
pub mod solve;
mod tensor;
mod value;

pub use value::{Axis, Tensor, Value};

pub use ast::{
    Attr, AttrValue, Base, BinOp, Declare, Expr, Formula, Param, Rank, Sel, Ty, UnitExpr,
    UNDECLARED_UNIT,
};
pub use dimension::{Finding, Report as DimensionReport, Verdict as DimensionVerdict};

/// 判断单位标签的代数表达式是否相同；无量纲语义标签仍各自保留身份。
///
/// 例如 `count*seconds` 等于 `seconds*count`，而 `ratio` 不等于 `share`。
pub fn equivalent_units(left: &Unit, right: &Unit) -> bool {
    UnitExpr::equivalent_labels(left, right)
}

/// 公式错误：可归类的 kind + 字符位置 + 人话。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormulaError {
    /// 错误类别：`syntax` / `unknown_name` / `arity` / `unit` / `value` / `axis`。
    ///
    /// `axis` 是命名轴专用类别：引用了签名里没有绑定的轴名，或轴名在实参的运行时
    /// 形状里找不到对应维度。缺形状不猜、不补匿名维度。
    pub kind: &'static str,
    /// 出错位置（字节偏移；`usize::MAX` 表示没有具体位置）。
    pub pos: usize,
    /// 说明。
    pub message: String,
}

impl FormulaError {
    /// 构造一条错误。
    pub fn new(kind: &'static str, pos: usize, message: impl Into<String>) -> Self {
        Self {
            kind,
            pos,
            message: message.into(),
        }
    }
}

impl fmt::Display for FormulaError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.pos == usize::MAX {
            write!(formatter, "[{}] {}", self.kind, self.message)
        } else {
            write!(
                formatter,
                "[{}] 位置 {}：{}",
                self.kind, self.pos, self.message
            )
        }
    }
}

impl std::error::Error for FormulaError {}

/// 一个实际参数的类型：单位 + 是否数组。
///
/// 这是「只知道是不是数组」的旧视图（秩 ≥ 1）。需要区分 `u[]` 与 `u[,]` 的调用点
/// ——切片寻址算子——用 [`ShapedArg`]，那里秩来自切片声明的 `shape`。
#[derive(Debug, Clone, PartialEq)]
pub struct ArgType {
    /// 单位。
    pub unit: Unit,
    /// 是否数组（秩 ≥ 1）。
    pub array: bool,
}

/// 一个实际参数的完整类型：单位 + 秩。
#[derive(Debug, Clone, PartialEq)]
pub struct ShapedArg {
    /// 单位。
    pub unit: Unit,
    /// 秩（`u` / `u[]` / `u[,]`）。
    pub rank: Rank,
}

impl ShapedArg {
    /// 秩 0 / 秩 ≥ 1 的旧视图：数组按秩 1 处理（它没有说得更细）。
    pub fn from_array_view(arg: &ArgType) -> Self {
        Self {
            unit: arg.unit.clone(),
            rank: if arg.array {
                Rank::Vector
            } else {
                Rank::Scalar
            },
        }
    }
}

/// 已编译公式的签名（变量已在定义期解出来的部分会写成具名单位）。
#[derive(Debug, Clone, PartialEq)]
pub struct Signature {
    /// 参数类型。
    pub params: Vec<Ty>,
    /// 返回类型。
    pub ret: Ty,
    /// 操作数是否必须属于同一个量（图级身份检查的默认值）。
    pub same_quantity: bool,
}

/// 一条编译好的公式。
#[derive(Debug, Clone)]
pub struct Compiled {
    /// 公式定义（名字 / 参数 / 返回类型 / 体内表达式）。
    pub formula: Formula,
    /// 检查后的签名。
    pub signature: Signature,
    /// **定义期量纲判定报告**：登记时逐处等式核对的结果（一致 / 不一致 /
    /// 未判定 / 未检查）。它是编译产物的属性，不需要跑求值就能看见
    /// 「这条公式的量纲核对过没有」。
    pub dimensions: dimension::Report,
}

/// 一个**算子声明**（IR 数据，不是 Rust 数组）。
///
/// 这是设计 §2.2 要的「结构原语表只含签名引用」：`atlas-compute` 不再维护第二张算子表，
/// 所有算子的 family / level / 元数 / 同量 / 可比性都从这条声明读出。`level` 与 `family`
/// 是**来自 IR 数据的字符串**，不是 Rust enum——新增一个 family 永远不需要改 Rust；
/// `atlas-compute` 自己把声明的 family 字符串解释成它认识的 `SliceFamily`
/// （那是在解读一个已声明的签名，不是按算子名的能力闸门）。
#[derive(Debug, Clone)]
pub struct OpDecl {
    /// 算子名（`parameter.norm` / `atlas.add` / `atlas.slice_norm` …）。
    pub op: String,
    /// 承载数学的工程公式名；`None` = 声明-only（结构原语，无公式体）。
    pub formula: Option<String>,
    /// 声明的 family 字符串（`parameter` / `vector` / `object` / `corpus` …）。
    pub family: Option<String>,
    /// 声明的层级字符串（`L1` / `L2` …）；未声明按 `L2`（数学公式恒为 L2）。
    pub level: String,
    /// 声明的作用效果（`@effect=read|action|mutate|write`）。
    ///
    /// 公式背书的算子缺省视为 `read`（纯数学）；仅声明的内核算子必须显式写
    /// `@effect=read` 或动作类值——这样「读数 / 动作」由声明决定，不由算子名里的
    /// 词根猜。缺省为 `None` 时，图规则 `graph.op_declared` 会要求补声明。
    pub effect: Option<String>,
    /// 操作数是否必须属于同一个量（来自公式，绝不重复声明）。
    pub same_quantity: bool,
    /// 是否要求操作数切片两两可比（frame / transforms / shape）。
    pub comparability: bool,
    /// 操作数个数（来自签名）。
    pub arity: usize,
    /// 类型签名。
    pub signature: Signature,
    /// **形参名**（与 `signature.params` 同序）：口径参数按名从 `node.params` 取时要用。
    ///
    /// `Signature` 只带类型（历史原因），名字住在这里——声明记录与公式体的参数名都照原样
    /// 给出，调用点因此不需要知道任何算子名就能把「形参 → 实参槽位」对上。
    pub param_names: Vec<String>,
    /// 是否为「常量源」算子：声明说它从 `params` 读一个常量值（`@source=params.value`）。
    ///
    /// 这是唯一保留的、非按名的特例——它读的是声明里陈述的一个来源，不是算子名分支。
    /// 字面量的单位取**端口声明的单位**（常量是「以它所喂的量的单位写出的数」）。
    pub source_param: Option<String>,
    /// 是否为「归约折叠」算子（如变长 `atlas.add`）：声明说它是某条二元公式的
    /// 左折叠、带单位元（`@fold=<binary formula>`）。折叠让变长算术也来自数据。
    pub fold_formula: Option<String>,
    /// 结构内核名（`@kernel=<name>`）：少数**触达产物**的算子（读语料文件、读 L0 对象
    /// 声明、数组/集合的形状事实）由宿主实现，但**由声明点名**是哪一个——
    /// 于是 Rust 侧的表是「内核名 → 实现」，算子名单与单位规则仍只在 IR 里。
    ///
    /// 有 `kernel` 的算子必然没有公式体（`formula` 为 `None`）：它的数学不是算术。
    pub kernel: Option<String>,
}

impl OpDecl {
    /// 声明-only（无公式体）——结构原语。
    pub fn is_declare_only(&self) -> bool {
        self.formula.is_none()
    }

    /// 声明为动作类效果（`action` / `mutate` / `write`）：只能进 proposal，不能进算术。
    pub fn is_action(&self) -> bool {
        matches!(
            self.effect.as_deref(),
            Some("action" | "mutate" | "write")
        )
    }
}

/// 工程公式库：名字 → 已编译公式，外加算子名 → 声明。
#[derive(Debug, Default)]
pub struct Library {
    formulas: BTreeMap<String, Compiled>,
    /// 算子名 → 声明（`ops()` / `op_decl()` 的唯一来源；替代 Rust 里的算子表）。
    declarations: BTreeMap<String, OpDecl>,
}

impl Library {
    /// 编译一组公式源（每条源文件里可以有多条 `formula` 与 `declare`）。
    pub fn from_sources(sources: &[&str]) -> Result<Self, FormulaError> {
        let mut parsed: Vec<Formula> = Vec::new();
        let mut declares: Vec<Declare> = Vec::new();
        for source in sources {
            for item in parser::parse_items(source)? {
                match item {
                    parser::Item::Formula(formula) => parsed.push(formula),
                    parser::Item::Declare(declaration) => declares.push(declaration),
                }
            }
        }
        let mut formulas = BTreeMap::new();
        for formula in &parsed {
            if eval::BUILTINS.contains(&formula.name.as_str()) {
                return Err(FormulaError::new(
                    "syntax",
                    usize::MAX,
                    format!("公式 `{}` 与数学原语同名；请改名", formula.name),
                ));
            }
            if formulas.contains_key(&formula.name) {
                return Err(FormulaError::new(
                    "syntax",
                    usize::MAX,
                    format!("公式 `{}` 重复定义", formula.name),
                ));
            }
            formulas.insert(
                formula.name.clone(),
                Compiled {
                    formula: formula.clone(),
                    signature: Signature {
                        params: formula
                            .params
                            .iter()
                            .map(|param| param.ty.clone())
                            .collect(),
                        ret: formula.ret.clone(),
                        same_quantity: formula.same_quantity,
                    },
                    dimensions: dimension::Report::unchecked(formula.name.clone(), formula.pos),
                },
            );
        }
        // 被调用者先于调用者检查，推导出的约束才能穿过任意长的依赖链。
        // 没有条件分支的公式递归无法终止，因此在编译期拒绝循环。
        for name in dependency_order(&formulas)? {
            let signatures: BTreeMap<String, Signature> = formulas
                .iter()
                .map(|(name, compiled)| (name.clone(), compiled.signature.clone()))
                .collect();
            let compiled = &formulas[&name];
            // 定义期泛型量纲检查的**唯一登记入口**：量纲不一致在这里就具名拒绝
            // （不是等到求值），同时把逐处判定收进这条公式的报告。
            let (subst, report) = check::check_with_report(&compiled.formula, &signatures)?;
            let signature = check::specialize_signature(&compiled.formula, &subst)?;
            let entry = formulas
                .get_mut(&name)
                .expect("依赖顺序只含已定义公式");
            entry.signature = signature;
            entry.dimensions = report;
        }
        // 从公式与声明记录装配算子声明表（第二张 Rust 算子表到此消失）。
        let declarations = build_declarations(&formulas, &declares)?;
        Ok(Self {
            formulas,
            declarations,
        })
    }

    /// 按名字查公式。
    pub fn get(&self, name: &str) -> Option<&Compiled> {
        self.formulas.get(name)
    }

    /// 全部公式名（字典序）。
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.formulas.keys().map(String::as_str)
    }

    /// 一条公式的**定义期量纲报告**；公式不存在时返回 `None`。
    ///
    /// 报告区分「量纲一致」「未判定（一侧缺声明）」「未检查（两侧都缺声明）」：
    /// 调用方因此不会把跳过读成通过。不一致的公式根本进不了库
    /// （[`Library::from_sources`] 在登记时就返回具名错误）。
    pub fn dimension_report(&self, name: &str) -> Option<&dimension::Report> {
        self.formulas.get(name).map(|compiled| &compiled.dimensions)
    }

    /// 全部公式的定义期量纲报告（字典序，按公式名）。
    pub fn dimension_reports(&self) -> impl Iterator<Item = &dimension::Report> {
        self.formulas.values().map(|compiled| &compiled.dimensions)
    }

    /// 按算子名查声明（`atlas-compute` 读算子元数据的唯一入口）。
    pub fn op_decl(&self, op: &str) -> Option<&OpDecl> {
        self.declarations.get(op)
    }

    /// 全部算子声明（字典序，按算子名）。
    pub fn ops(&self) -> impl Iterator<Item = &OpDecl> {
        self.declarations.values()
    }

    /// 全部**显式声明**的算子名（`declare` 记录与带 `@op` 的公式背书的名字，
    /// 不含仅按 `atlas.<公式名>` 惯例派生的算子）。这些是不走公式命名约定的算子。
    pub fn declared_ops(&self) -> impl Iterator<Item = &str> {
        self.declarations.iter().filter_map(|(op, decl)| {
            let convention = format!("atlas.{}", decl.formula.as_deref()?);
            (op != &convention).then_some(op.as_str())
        })
    }

    /// 求值一条公式；公式不存在时返回 `None`。
    ///
    /// 参数个数由调用方保证与签名一致；不一致返回 `arity` 错误。
    pub fn eval(&self, name: &str, args: &[Value]) -> Option<Result<Value, FormulaError>> {
        let compiled = self.formulas.get(name)?;
        Some(eval::eval_compiled(compiled, args, self))
    }

    /// 用实际操作数实例化一条公式，返回它在这一组参数下的**具名返回单位**。
    ///
    /// 这是类型对调用点的唯一要求：调用方拿它和自己的端口单位比对；
    /// 不一致说明这次调用在类型上就不成立（不是「差不多能用」）。
    ///
    /// `ArgType` 只知道「是不是数组」，所以秩 1 / 秩 2 在它手里不分；
    /// 说得出秩的调用点用 [`Library::return_unit_ranked`]。
    pub fn return_unit(&self, name: &str, args: &[ArgType]) -> Option<Result<Unit, FormulaError>> {
        let shaped: Vec<ShapedArg> = args.iter().map(ShapedArg::from_array_view).collect();
        let compiled = self.formulas.get(name)?;
        Some(check::specialize_return(compiled, &shaped))
    }

    /// 与 [`Library::return_unit`] 同一条类型规则，但实参带着秩（`u[]` / `u[,]`）。
    ///
    /// 秩不够（公式要 `u[,]` 而实参是 `u[]`）在这里就是类型错误，消息点名公式、
    /// 第几个参数与两侧的秩；Atlas 不靠展平或重塑把它糊过去。
    pub fn return_unit_ranked(
        &self,
        name: &str,
        args: &[ShapedArg],
    ) -> Option<Result<Unit, FormulaError>> {
        let compiled = self.formulas.get(name)?;
        Some(check::specialize_return(compiled, args))
    }

    /// 一个**算子声明**在这组实参下的返回单位（`declare`-only 也算，无需公式体）。
    ///
    /// 与 [`Library::return_unit_ranked`] 是同一条类型规则：有公式体时用那条公式**检查后**
    /// 的签名（体内推出来的约束会传上来），只有签名没有体的声明用签名本身。
    /// 算子不存在返回 `None`。
    pub fn return_unit_of_op(&self, op: &str, args: &[ShapedArg]) -> Option<Result<Unit, FormulaError>> {
        let decl = self.declarations.get(op)?;
        match &decl.formula {
            Some(name) => self.return_unit_ranked(name, args),
            None => Some(check::specialize_return_signature(
                &decl.op,
                &decl.signature,
                args,
            )),
        }
    }

    /// 用实际实参核对一个算子声明的**类型代数**，返回实例化的返回单位，或**逐条结构化问题**。
    ///
    /// 这是设计的 §2.2「图的单位规则改读公式签名」的执行入口：调用点不需要知道任何算子名，
    /// 只需要把操作数的端口单位与秩交进来；问题以结构给出（第几个实参、实际单位、要求单位、
    /// 要求来自哪一条边），由调用点措辞成自己那份规则的人话（图规则、求值规则共用同一份判定）。
    /// 算子没有声明时返回 `None`（调用点自己决定「不认识这个 op」）。
    pub fn check_op_call(
        &self,
        op: &str,
        args: &[ShapedArg],
    ) -> Option<Result<Unit, Vec<check::CallProblem>>> {
        let decl = self.declarations.get(op)?;
        let signature = match &decl.formula {
            Some(name) => self.formulas.get(name)?.signature.clone(),
            None => decl.signature.clone(),
        };
        let problems = check::call_problems(op, &signature, args);
        if !problems.is_empty() {
            return Some(Err(problems));
        }
        match self.return_unit_of_op(op, args) {
            Some(Ok(unit)) => Some(Ok(unit)),
            Some(Err(error)) => Some(Err(vec![check::CallProblem::Type {
                index: None,
                message: error.message,
            }])),
            None => Some(Err(vec![check::CallProblem::Type {
                index: None,
                message: format!("算子 `{op}` 的签名在编译后消失"),
            }])),
        }
    }
}

/// 从公式与声明记录装配算子声明表（第二张 Rust 算子表到此消失）。
fn build_declarations(
    formulas: &BTreeMap<String, Compiled>,
    declares: &[Declare],
) -> Result<BTreeMap<String, OpDecl>, FormulaError> {
    let mut out: BTreeMap<String, OpDecl> = BTreeMap::new();
    let insert = |decl: OpDecl,
                  out: &mut BTreeMap<String, OpDecl>|
     -> Result<(), FormulaError> {
        if out.contains_key(&decl.op) {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("算子 `{}` 被重复声明", decl.op),
            ));
        }
        out.insert(decl.op.clone(), decl);
        Ok(())
    };
    // 公式：命名约定 `atlas.<公式名>`，加上任何 `@op=` 显式背书的名字。
    for (name, compiled) in formulas {
        let convention = format!("atlas.{name}");
        let explicit: Vec<String> = compiled
            .formula
            .attrs
            .iter()
            .filter(|attr| attr.name == "op")
            .map(|attr| attr.value.text().to_string())
            .collect();
        let family = attr_first(&compiled.formula.attrs, "family");
        let level = attr_first(&compiled.formula.attrs, "level").unwrap_or_else(|| "L2".to_string());
        let comparability = attr_bool(&compiled.formula.attrs, "comparability");
        let source_param = attr_first(&compiled.formula.attrs, "source");
        let fold_formula = attr_first(&compiled.formula.attrs, "fold");
        let kernel = attr_first(&compiled.formula.attrs, "kernel");
        for op in std::iter::once(convention).chain(explicit) {
            insert(
                OpDecl {
                    op,
                    formula: Some(name.clone()),
                    family: family.clone(),
                    level: level.clone(),
                    effect: attr_first(&compiled.formula.attrs, "effect"),
                    same_quantity: compiled.signature.same_quantity,
                    comparability,
                    arity: compiled.signature.params.len(),
                    signature: compiled.signature.clone(),
                    source_param: source_param.clone(),
                    fold_formula: fold_formula.clone(),
                    kernel: kernel.clone(),
                    param_names: compiled
                        .formula
                        .params
                        .iter()
                        .map(|param| param.name.clone())
                        .collect(),
                },
                &mut out,
            )?;
        }
    }
    // 声明记录：`@op=` 必填；签名与同量来自 `@formula`（若有）否则来自自身。
    for declare in declares {
        let ops: Vec<String> = declare
            .attrs
            .iter()
            .filter(|attr| attr.name == "op")
            .map(|attr| attr.value.text().to_string())
            .collect();
        if ops.is_empty() {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("声明 `{}` 缺少 `@op=`：声明记录必须点名它声明的算子", declare.name),
            ));
        }
        let formula_name = attr_first(&declare.attrs, "formula");
        let (signature, same_quantity, arity) = match &formula_name {
            Some(name) => match formulas.get(name) {
                Some(compiled) => (
                    compiled.signature.clone(),
                    compiled.signature.same_quantity,
                    compiled.signature.params.len(),
                ),
                None => {
                    return Err(FormulaError::new(
                        "syntax",
                        usize::MAX,
                        format!("声明 `{}` 引用了不存在的公式 `{name}`", declare.name),
                    ))
                }
            },
            None => {
                let signature = Signature {
                    params: declare.params.iter().map(|param| param.ty.clone()).collect(),
                    ret: declare.ret.clone(),
                    same_quantity: declare.same_quantity,
                };
                let arity = declare.params.len();
                (signature, declare.same_quantity, arity)
            }
        };
        let family = attr_first(&declare.attrs, "family");
        let level = attr_first(&declare.attrs, "level").unwrap_or_else(|| "L2".to_string());
        let comparability = attr_bool(&declare.attrs, "comparability");
        let source_param = attr_first(&declare.attrs, "source");
        let fold_formula = attr_first(&declare.attrs, "fold");
        let kernel = attr_first(&declare.attrs, "kernel");
        for op in ops {
            insert(
                OpDecl {
                    op,
                    formula: formula_name.clone(),
                    family: family.clone(),
                    level: level.clone(),
                    effect: attr_first(&declare.attrs, "effect"),
                    same_quantity,
                    comparability,
                    arity,
                    signature: signature.clone(),
                    source_param: source_param.clone(),
                    fold_formula: fold_formula.clone(),
                    kernel: kernel.clone(),
                    param_names: declare
                        .params
                        .iter()
                        .map(|param| param.name.clone())
                        .collect(),
                },
                &mut out,
            )?;
        }
    }
    Ok(out)
}

fn attr_first(attrs: &[Attr], key: &str) -> Option<String> {
    attrs
        .iter()
        .find(|attr| attr.name == key)
        .map(|attr| attr.value.text().to_string())
}

fn attr_bool(attrs: &[Attr], key: &str) -> bool {
    attrs
        .iter()
        .find(|attr| attr.name == key)
        .is_some_and(|attr| attr.value.bool_value())
}

fn dependency_order(formulas: &BTreeMap<String, Compiled>) -> Result<Vec<String>, FormulaError> {
    fn calls(expr: &Expr, names: &mut Vec<String>) {        match expr {
            Expr::Number(..) | Expr::Var(_) => {}
            Expr::Neg(inner) => calls(inner, names),
            Expr::Binary(_, left, right) => {
                calls(left, names);
                calls(right, names);
            }
            Expr::Call(name, args) => {
                names.push(name.clone());
                for arg in args {
                    calls(arg, names);
                }
            }
            Expr::Let(_, value, body) => {
                calls(value, names);
                calls(body, names);
            }
            Expr::Index(inner, sels) => {
                calls(inner, names);
                for sel in sels {
                    match sel {
                        crate::Sel::At(expr) => calls(expr, names),
                        crate::Sel::Range(low, high) => {
                            for bound in low.iter().chain(high.iter()) {
                                calls(bound, names);
                            }
                        }
                    }
                }
            }
        }
    }
    fn visit(
        name: &str,
        formulas: &BTreeMap<String, Compiled>,
        state: &mut BTreeMap<String, u8>,
        order: &mut Vec<String>,
    ) -> Result<(), FormulaError> {
        match state.get(name).copied() {
            Some(2) => return Ok(()),
            Some(1) => {
                return Err(FormulaError::new(
                    "syntax",
                    usize::MAX,
                    format!("公式调用形成循环，涉及 `{name}`"),
                ))
            }
            _ => {}
        }
        state.insert(name.to_string(), 1);
        let mut dependencies = Vec::new();
        calls(&formulas[name].formula.body, &mut dependencies);
        for dependency in dependencies {
            if formulas.contains_key(&dependency) {
                visit(&dependency, formulas, state, order)?;
            }
        }
        state.insert(name.to_string(), 2);
        order.push(name.to_string());
        Ok(())
    }

    let mut state = BTreeMap::new();
    let mut order = Vec::with_capacity(formulas.len());
    for name in formulas.keys() {
        visit(name, formulas, &mut state, &mut order)?;
    }
    Ok(order)
}

/// All .atlas sources in the crate's formula directory, embedded in deterministic path order.
pub fn shipped_sources() -> &'static [&'static str] {
    include!(concat!(env!("OUT_DIR"), "/shipped_formulas.rs"))
}

/// 逐文件的随二进制分发源：`formulas/…` 相对路径与内容；证书生成按批次组织用这份。
pub fn shipped_files() -> &'static [(&'static str, &'static str)] {
    include!(concat!(env!("OUT_DIR"), "/shipped_files.rs"))
}

/// 编译进二进制的工程公式库。
///
/// 公式源随二进制分发：新增一个量 = 新增一条 `.atlas` 公式，不改 Rust 分支。
pub fn library() -> &'static Library {
    static LIBRARY: OnceLock<Library> = OnceLock::new();
    LIBRARY.get_or_init(|| {
        Library::from_sources(shipped_sources())
            .expect("工程公式库必须能编译；改了公式后先跑 atlas-formula 的测试")
    })
}

/// 引擎内核数学原语名（`eval::BUILTINS` 的公开投影）。
///
/// 这些原语**不在公式声明记录里**（它们是引擎自带的数学内核，调用按名字直接成立），
/// 因此 [`library()`] 的 `ops()` 看不见它们。发现式工具要枚举「公式库里可调用的一切」
/// 就必须同时看到公式算子与内核原语——这是内核集合的数据投影，不是新的算子白名单：
/// 集合本身住在引擎里，新增原语只改 `eval.rs`，这里零维护。
pub fn builtin_primitives() -> &'static [&'static str] {
    eval::BUILTINS
}

#[cfg(test)]
mod tests;
