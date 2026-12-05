//! 静态检查：单位代数 + 多态统一 + 秩（形状）+ 命名轴。
//!
//! 单位不是平铺枚举：乘法加指数、除法减指数、开方折半。公式可以对单位多态
//! （`formula norm(x: u[]) -> u`），调用点用实际操作数的单位实例化；
//! **限制从类型里推出来**，不需要在 Rust 里为每个算子写白名单，也不需要
//! `as<unit>` 这类强制收窄。
//!
//! 秩与单位一样是类型的一部分：`u` 秩 0、`u[]` 秩 1、`u[,]` 秩 2、`u[a,b,c]` 秩 3。
//! 三条规则：
//!
//! * **体内与返回类型看相等**：逐元素运算的两侧、以及声明的返回秩，必须是同一个秩。
//! * **调用点看下限**（[`Rank::accepts`]）：`sum` / `mean` / `median` / `size` /
//!   `count_zero` / `dot` 这些全体归约对任何 ≥ 1 的秩都只有唯一含义，所以声明 `u[]`
//!   的参数能接住更高秩的载荷（`slice_norm` 因此照样给出 Frobenius 范数）。
//! * **命名轴看名字**：轴名住在 [`Ty::axes`] 里，由形状声明绑定；归约 / 缩并内核的
//!   轴实参必须是绑定的轴名，逐元素运算两侧的同名轴槽位必须一致。
//!   跨秩的按名字广播只在**逐元素除**上发生，且只在小侧轴全部命名、名字唯一且
//!   大侧有同名轴时成立——匿名轴不靠位置猜测，缺名字就是缺类型信息。
//!
//! 两个方向都不做展平、不做重塑：秩不成立就是类型错误，消息点名公式、哪个参数、
//! 需要哪一秩、实参是哪一秩。`log` / `exp` / `sin` / `cos` / `softmax` / `log_softmax`
//! 的输入**必须无量纲**：这条约束由类型检查拒绝（kind `unit`），不靠约定（设计 §2.1）。
//!
//! **定义期审计**：单位是可选的声明数据。写 `unknown` 表示「这里不声明单位」，
//! 它与无量纲是两个不同的事实。每一处量纲等式的判定（一致 / 不一致 / 未判定 / 未检查）
//! 都收集在 [`Subst`] 里，由 [`check_with_report`] 汇总成 [`crate::dimension::Report`]，
//! 登记路径 [`crate::Library::from_sources`] 真实调用它。缺声明不冒充一致，
//! 两侧都缺则如实记为「未检查」而不是「已一致」。

use std::collections::{BTreeMap, BTreeSet};

use atlas_core::Unit;
use num_rational::BigRational;

use crate::ast::{Base, BinOp, Expr, Formula, Rank, Sel, Ty, UnitExpr};
use crate::dimension::{Finding, Report};
use crate::{Compiled, FormulaError, ShapedArg, Signature};

/// 单位变量的维度约束，以及无法仅由维度区分的具名单位身份。
///
/// 它同时是**定义期量纲审计的收集器**：每一处被核对（或被跳过）的量纲等式都往
/// `findings` 里追加一条判定，登记路径把它汇总成 [`crate::dimension::Report`]。
/// 这样审计与检查共用同一次推导、同一份代数，不存在第二个检查器。
#[derive(Debug, Clone, Default)]
pub struct Subst {
    dimensions: BTreeMap<String, UnitExpr>,
    labels: BTreeMap<String, Unit>,
    findings: Vec<Finding>,
}

impl Subst {
    /// 登记一处量纲判定（检查器内部使用）。
    pub(crate) fn record(&mut self, finding: Finding) {
        self.findings.push(finding);
    }

    /// 本次推导里逐处等式的判定，按检查顺序。
    pub fn findings(&self) -> &[Finding] {
        &self.findings
    }
}

/// 推导用的类型：维度 + 秩 + 命名轴 + 可确定的具名单位。
#[derive(Debug, Clone, PartialEq)]
pub struct Inferred {
    /// 维度表达式。
    pub dim: UnitExpr,
    /// 秩（标量 / `u[]` / `u[,]` / 张量）。
    pub rank: Rank,
    /// 可确定的具名单位；维度相同不代表语义标签相同。
    pub unit: Option<Unit>,
    /// 命名轴（长度 = `rank.arity()`；空串 = 匿名轴，永不参与名字查找）。
    pub axes: Vec<String>,
}

impl Inferred {
    /// 人话表示（`count[t]`、`nat/token`、缺声明 `unknown`）。
    pub fn label(&self) -> String {
        // 缺单位声明优先：量纲没声明时，不借一个继承来的具名标签冒充说得出单位。
        let dim = if self.dim.is_unknown() {
            self.dim.label()
        } else {
            self.unit
                .as_ref()
                .map_or_else(|| self.dim.label(), |unit| unit.as_str().to_string())
        };
        let suffix = if self.rank.arity() == 0 {
            String::new()
        } else if self.axes.iter().all(|name| name.is_empty()) {
            self.rank.suffix()
        } else {
            format!("[{}]", self.axes.join(","))
        };
        format!("{dim}{suffix}")
    }

    /// 是否存在命名（非空）轴。
    pub fn has_named_axes(&self) -> bool {
        self.axes.iter().any(|name| !name.is_empty())
    }

    /// 按名字找到轴槽位；匿名轴不参与查找。
    pub fn axis_position(&self, name: &str) -> Option<usize> {
        self.axes.iter().position(|axis| axis == name)
    }

    /// 去掉一条轴后的类型（长度减一，其余槽位照旧）。
    pub fn without_axis(&self, position: usize) -> Self {
        let axes: Vec<String> = self
            .axes
            .iter()
            .enumerate()
            .filter(|(index, _)| *index != position)
            .map(|(_, name)| name.clone())
            .collect();
        Self {
            dim: self.dim.clone(),
            rank: Rank::from_arity(axes.len()).unwrap_or(Rank::Scalar),
            unit: self.unit.clone(),
            axes,
        }
    }
}

/// 一个调用实参槽位：值（类型 + 是否字面量）或轴名引用。
#[derive(Debug, Clone)]
pub enum Slot {
    /// 值实参。
    Value(Inferred, bool),
    /// 轴名实参：必须是公式形状里绑定的轴名。
    Axis(String),
}

impl Slot {
    /// 值槽位读取；轴名占了值的位置就报错（不猜）。
    fn value(&self, context: &str, name: &str, position: usize) -> Result<&Inferred, FormulaError> {
        match self {
            Self::Value(ty, _) => Ok(ty),
            Self::Axis(axis) => Err(FormulaError::new(
                "axis",
                usize::MAX,
                format!(
                    "公式 `{context}` 的 `{name}` 第 {position} 参数需要值，收到轴名 `{axis}`；\
                     轴名只作为归约 / 缩并的轴实参出现",
                ),
            )),
        }
    }
}

/// 某槽位若是轴名则取出；若是值（不该出现的位置）按 `axis` 类错误拒绝。
fn axis_slot(slots: &[Slot], position: usize) -> Option<String> {
    match slots.get(position) {
        Some(Slot::Axis(axis)) => Some(axis.clone()),
        _ => None,
    }
}

/// 检查槽位是轴名、值或缺省，返回 `Ok(轴名)` / `Ok(None)`；值在轴位是错误。
fn axis_expected(
    slot: Option<&Slot>,
    context: &str,
    name: &str,
    position: usize,
) -> Result<Option<String>, FormulaError> {
    match slot {
        None => Ok(None),
        Some(Slot::Axis(axis)) => Ok(Some(axis.clone())),
        Some(Slot::Value(_, _)) => Err(FormulaError::new(
            "axis",
            usize::MAX,
            format!(
                "公式 `{context}` 的 `{name}` 第 {position} 参数需要签名声明的轴名；\
                 轴名不是值，也不接受数字位置代替（缺名字是缺类型信息，不猜）",
            ),
        )),
    }
}

/// 哪些内核接受轴名实参（检查端与求值端共用同一份表）。
pub(crate) const AXIS_KERNELS: &[&str] = &[
    "sum", "mean", "median", "prod", "max", "min", "count_zero", "count_true", "softmax",
    "log_softmax", "norm", "contract", "gather", "argmax",
];

/// 检查一条公式；返回解出来的单位替换（供签名特化使用）。
///
/// 这是 [`check_with_report`] 的薄包装：判定与审计只有**一份**实现，
/// 不需要审计的调用方走这里，需要的走 [`check_with_report`]。
pub fn check(formula: &Formula, lib: &BTreeMap<String, Signature>) -> Result<Subst, FormulaError> {
    Ok(check_with_report(formula, lib)?.0)
}

/// **定义期泛型量纲检查**：检查一条公式，同时给出逐处等式的量纲判定报告。
///
/// 这是登记路径（[`crate::Library::from_sources`]）调用的入口。它做三件事：
///
/// 1. 量纲代数核对：加减 / 比较 / 等式两侧必须同量纲，乘除按指数相加相减，
///    幂与开方按有理指数变换，超越函数（`log` / `exp` / `sin` / `cos` / `softmax` /
///    `log_softmax`）的参量必须无量纲，返回类型必须与体同量纲。
///    不成立 ⇒ **定义期**具名错误（kind `unit`，消息点名公式 id、两侧量纲，
///    `pos` 是这条定义的起始字节偏移），不是等到求值才报。
/// 2. 缺声明不冒充一致：一侧写 `unknown` ⇒ 该处判为
///    [`crate::dimension::Verdict::Unknown`]，不绑定、不报错；两侧都写 `unknown` ⇒
///    [`crate::dimension::Verdict::Unchecked`]。
/// 3. 既有公式照常通过：全部参数与结果都声明了单位时，判定与从前完全一样
///    （`unknown` 记号不出现在既有公式里，代数与统一规则没有被放宽）。
///
/// 不做单位制换算、不猜物理常数：这里只有量纲代数。
pub fn check_with_report(
    formula: &Formula,
    lib: &BTreeMap<String, Signature>,
) -> Result<(Subst, Report), FormulaError> {
    let mut subst = Subst::default();
    let outcome = check_inner(formula, lib, &mut subst);
    let report = Report {
        formula: formula.name.clone(),
        pos: formula.pos,
        findings: subst.findings().to_vec(),
    };
    match outcome {
        Ok(()) => Ok((subst, report)),
        Err(mut error) => {
            // 检查端的错误原先一律 `pos = usize::MAX`；定义期拒绝必须说得出位置。
            // AST 节点不带 span，粒度是这条定义（哪一处等式由消息里的 site 说明）。
            if error.pos == usize::MAX {
                error.pos = formula.pos;
            }
            Err(error)
        }
    }
}

fn check_inner(
    formula: &Formula,
    lib: &BTreeMap<String, Signature>,
    subst: &mut Subst,
) -> Result<(), FormulaError> {
    if formula
        .params
        .iter()
        .any(|param| param.name.trim().is_empty())
    {
        return Err(FormulaError::new("syntax", usize::MAX, "参数名不能为空"));
    }
    let mut names = BTreeSet::new();
    for param in &formula.params {
        if !names.insert(param.name.as_str()) {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("公式 `{}` 的参数 `{}` 重复声明", formula.name, param.name),
            ));
        }
    }
    // 命名轴的绑定检查：`Ty.axes` 必须与秩一致；同一个 `Ty` 里非空轴名不得重复
    // （parser 已拒绝大部分写法，这里覆盖程序化构造的 `Ty`）。
    let mut bound_axes: BTreeSet<String> = BTreeSet::new();
    for ty in formula
        .params
        .iter()
        .map(|param| &param.ty)
        .chain(std::iter::once(&formula.ret))
    {
        if ty.axes.len() != ty.rank.arity() {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!(
                    "公式 `{}` 的类型 `{}` 轴数（{}）与秩的维数（{}）不一致",
                    formula.name,
                    ty.label(),
                    ty.axes.len(),
                    ty.rank.arity()
                ),
            ));
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for axis in &ty.axes {
            if axis.is_empty() {
                continue;
            }
            if !seen.insert(axis.as_str()) {
                return Err(FormulaError::new(
                    "syntax",
                    usize::MAX,
                    format!(
                        "公式 `{}` 的类型 `{}` 里命名轴 `{axis}` 重复声明",
                        formula.name,
                        ty.label()
                    ),
                ));
            }
            bound_axes.insert(axis.clone());
        }
    }
    let env: BTreeMap<&str, Inferred> = formula
        .params
        .iter()
        .map(|param| (param.name.as_str(), declared_to_inferred(&param.ty)))
        .collect();
    let body = infer(&formula.body, &env, &bound_axes, lib, &formula.name, subst)?;
    let declared = declared_to_inferred(&formula.ret);
    // 返回秩看相等：声明 `u[]` 而体里算出秩 2 不是「更细的形状」，而是偷偷改了返回形状。
    let want = match ascribe_dimensionless_tag(&body, &declared, &formula.ret) {
        Some(stripped) => stripped,
        None => declared,
    };
    unify(
        &body,
        &want,
        subst,
        &format!("公式 `{}` 的返回类型", formula.name),
    )?;
    Ok(())
}

/// 给**无量纲结果**打一个具名标签：`-> nat` / `-> nll` / `-> probability` / `-> count`。
///
/// 为什么必须有这条规则：熵、负对数似然、命中率、`exp(H)` 在单位代数里就是无量纲 ——
/// `log` 只给无量纲结果，`count_true(x)/size(x)` 的 `count` 上下相消。但它们的身份
/// **不是**「随便一个无量纲数」：`nat`、`nll`、`probability`、`scalar` 在比较时互不相等
/// （`equivalent_labels` 保留标签，`graph.unit_equality` 按标签核对输出端口）。
/// 没有这条规则，公式只能声明 `scalar`，于是声明层（`atlas.declaration` 的 observable.unit
/// 写 `nat`/`nll`/`probability`）与产出层（公式声明 `scalar`）成了两套单位，谁也不比对谁。
///
/// 这不是放宽单位检查，四条都仍然成立：
/// ① 体必须真的**无量纲**（`body.dim` 没有任何净因子）；
/// ② 声明必须是**单个具名单位**（`Base::Named`），且该单位本身有量纲
///    （`scalar`/`ratio`/`share`/`cosine` 这些代数里本来就等于 1 的名字走原路，不需要打标签）；
/// ③ 秩与命名轴照旧核对（这里只把 `dim` 放下，`rank`/`axes` 原样带进 unify）；
/// ④ 打完标签之后，这个标签仍是这条公式对外的**返回单位**，参与后续所有单位相等比较 ——
///    给的是名字，不是免检。`nat^2`、`nat/kg` 这类声明是 `Base::Expr`，不走这条路，
///    仍然要求代数真的成立。
fn ascribe_dimensionless_tag(body: &Inferred, declared: &Inferred, ret: &Ty) -> Option<Inferred> {
    if !body.dim.is_dimensionless() {
        return None;
    }
    let unit = match &ret.base {
        Base::Named(unit) => unit,
        _ => return None,
    };
    if UnitExpr::of(unit).is_dimensionless() {
        return None;
    }
    Some(Inferred {
        dim: UnitExpr::one(),
        unit: None,
        rank: declared.rank,
        axes: declared.axes.clone(),
    })
}

/// 把解出来的单位写回签名：变量若已解成具名单位就固定下来。
///
/// 解出的约束落在签名上，被调用点继承；仍然自由的变量保持多态。秩与命名轴不受替换影响。
pub fn specialize_signature(formula: &Formula, subst: &Subst) -> Result<Signature, FormulaError> {
    let params = formula
        .params
        .iter()
        .map(|param| apply_ty(&param.ty, subst, &formula.name))
        .collect::<Result<Vec<_>, _>>()?;
    let ret = apply_ty(&formula.ret, subst, &formula.name)?;
    Ok(Signature {
        params,
        ret,
        same_quantity: formula.same_quantity,
    })
}

fn apply_ty(ty: &Ty, subst: &Subst, context: &str) -> Result<Ty, FormulaError> {
    match &ty.base {
        Base::Named(_) => Ok(ty.clone()),
        Base::Expr(dim) => Ok(Ty {
            base: Base::Expr(normalize(dim, subst)),
            rank: ty.rank,
            axes: ty.axes.clone(),
        }),
        Base::Var(name) => {
            let dim = normalize(&UnitExpr::var(name), subst);
            if dim == UnitExpr::var(name) {
                return Ok(ty.clone());
            }
            if let Some(variable) = bare_var(&dim) {
                return Ok(Ty {
                    base: Base::Var(variable[1..].to_string()),
                    rank: ty.rank,
                    axes: ty.axes.clone(),
                });
            }
            if dim
                .variables()
                .iter()
                .any(|factor| UnitExpr::is_variable_name(factor))
            {
                return Ok(Ty {
                    base: Base::Expr(dim),
                    rank: ty.rank,
                    axes: ty.axes.clone(),
                });
            }
            let unit = dim_to_unit(&dim).ok_or_else(|| {
                FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "公式 `{context}` 的单位表达式 `{}` 在契约里没有名字；无法写进签名",
                        dim.label()
                    ),
                )
            })?;
            Ok(Ty {
                base: Base::Named(unit),
                rank: ty.rank,
                axes: ty.axes.clone(),
            })
        }
    }
}

/// 把已实例化的维度表达式写成规范单位名；未绑定的变量不能作为结果单位。
pub fn dim_to_unit(dim: &UnitExpr) -> Option<Unit> {
    if dim.is_dimensionless() {
        return Some(Unit::from_name("scalar"));
    }
    let names = dim.variables();
    if names.iter().any(|name| UnitExpr::is_variable_name(name)) {
        return None;
    }
    Some(Unit::from_name(&dim.label()))
}

/// 一次调用上**可以结构化表述**的类型问题：判定只有一份，措辞由调用点负责。
#[derive(Debug, Clone, PartialEq)]
pub enum CallProblem {
    /// 第 `index` 个实参的单位与要求不一致。
    ///
    /// `bound_by = Some(other)` 表示要求来自第 `other` 个实参：同一个单位变量必须由
    /// 同一个实际单位实例化；`None` 表示要求直接来自声明的具名单位。
    Unit {
        /// 出问题的实参下标。
        index: usize,
        /// 实际单位。
        actual: Unit,
        /// 要求的单位。
        expected: Unit,
        /// 要求来自第几个实参（`None` = 来自声明本身）。
        bound_by: Option<usize>,
    },
    /// 第 `index` 个实参的秩不满足声明（声明是下限：不做展平，也不做重塑）。
    Rank {
        /// 出问题的实参下标。
        index: usize,
        /// 声明的秩。
        declared: Rank,
        /// 实参的秩。
        actual: Rank,
    },
    /// 类型代数在这组实参下给不出结论（检查器拒绝，消息原样带出）。
    Type {
        /// 涉及的实参下标（说不清是哪一条时为 `None`）。
        index: Option<usize>,
        /// 检查器的说明。
        message: String,
    },
}

/// 逐实参核对一次调用的类型：**单位看身份、秩看下限**。
///
/// 返回空表示这一组实参在类型上成立；返回单位仍由
/// [`crate::Library::return_unit_of_op`]（同一个 [`specialize_return_signature`]）给出。
/// 这里只给**结构**不写句子：图规则（`graph.unit_equality`）、求值调用点与求解器
/// 因此读的是同一份判定，不再各写一套「同单位边」白名单（设计 §2.2）。
///
/// 单位的乘积 / 商（`u*v`、`sqrt(u)`）不在这一步逐条报告：那是代数等式，
/// 由返回单位那一步统一核对，失败落进 [`CallProblem::Type`]。
pub fn call_problems(context: &str, signature: &Signature, args: &[ShapedArg]) -> Vec<CallProblem> {
    let mut problems = Vec::new();
    if args.len() != signature.params.len() {
        problems.push(CallProblem::Type {
            index: None,
            message: format!(
                "`{context}` 需要 {} 个参数，收到 {} 个",
                signature.params.len(),
                args.len()
            ),
        });
        return problems;
    }
    // 与 specialize_return_signature 同一口径：全标量声明 + 有数组实参 = 逐元素提升，
    // 提升时秩按标量核对（单位规则不变）。
    let lifted = signature
        .params
        .iter()
        .all(|param| param.rank == Rank::Scalar)
        && args.iter().any(|arg| arg.rank != Rank::Scalar);
    let mut bound: BTreeMap<&str, (usize, &Unit)> = BTreeMap::new();
    for (index, (param, got)) in signature.params.iter().zip(args).enumerate() {
        match &param.base {
            Base::Named(unit) => {
                // 缺单位声明（`unknown`）不构成约束：调用方给任何单位都成立。
                // 这不是「判为一致」，而是这条声明本来就没有提出单位要求。
                if !UnitExpr::of(unit).is_unknown() && !crate::equivalent_units(unit, &got.unit) {
                    problems.push(CallProblem::Unit {
                        index,
                        actual: got.unit.clone(),
                        expected: unit.clone(),
                        bound_by: None,
                    });
                }
            }
            Base::Var(name) => match bound.get(name.as_str()) {
                Some((other, previous)) => {
                    if !crate::equivalent_units(previous, &got.unit) {
                        problems.push(CallProblem::Unit {
                            index,
                            actual: got.unit.clone(),
                            expected: (*previous).clone(),
                            bound_by: Some(*other),
                        });
                    }
                }
                None => {
                    bound.insert(name.as_str(), (index, &got.unit));
                }
            },
            Base::Expr(_) => {}
        }
        if !lifted && !param.rank.accepts(got.rank) {
            problems.push(CallProblem::Rank {
                index,
                declared: param.rank,
                actual: got.rank,
            });
        }
    }
    problems
}

/// 用实际操作数（单位 + 秩）实例化一条公式，返回具名返回单位。
///
/// 秩在这里就是类型的一部分：公式要 `u[,]` 而实参是 `u[]` 直接是类型错误，
/// 不做展平也不做重塑；反向（`u[]` 参数接更高秩载荷）由 [`Rank::accepts`] 允许，
/// 因为声明的秩是下限。外部实参（[`ShapedArg`]）只说得出单位与秩，命名轴按
/// 公式声明绑定。
pub fn specialize_return(compiled: &Compiled, args: &[ShapedArg]) -> Result<Unit, FormulaError> {
    specialize_return_signature(&compiled.formula.name, &compiled.signature, args)
}

/// [`specialize_return`] 的同一条类型规则，但签名来自**算子声明**：
/// 有公式体时用那条公式检查后的签名，`declare`-only（结构原语）用声明自己的签名。
///
/// 这是设计 §2.2「图的单位规则改读公式签名」的落点——结构原语没有体，
/// 它声明的参数类型与返回类型同样是这条代数规则的输入，不在 Rust 里另写一份规则。
pub fn specialize_return_signature(
    context: &str,
    signature: &Signature,
    args: &[ShapedArg],
) -> Result<Unit, FormulaError> {
    if args.len() != signature.params.len() {
        return Err(FormulaError::new(
            "arity",
            usize::MAX,
            format!(
                "`{context}` 需要 {} 个参数，收到 {} 个",
                signature.params.len(),
                args.len()
            ),
        ));
    }
    let (params, ret) = instantiate(signature);
    let mut subst = Subst::default();
    // 标量公式的数组提升：实参里有非标量时，按元素求解类型（单位不变，秩取实参的秩）。
    let lifted = signature
        .params
        .iter()
        .all(|param| param.rank == Rank::Scalar)
        && args.iter().any(|arg| arg.rank != Rank::Scalar);
    // 维度相同不代表测量单位身份相同：同一个类型变量必须由同一个
    // 实际单位实例化，不能把 ratio、share 等标签静默合并。
    let mut named_bindings: BTreeMap<&str, &Unit> = BTreeMap::new();
    for (index, ((want, declared), got)) in
        params.iter().zip(&signature.params).zip(args).enumerate()
    {
        if let Base::Named(unit) = &declared.base {
            // 缺单位声明不构成约束（与 `call_problems` 同一口径，判定只有一份）。
            if !UnitExpr::of(unit).is_unknown() && !crate::equivalent_units(unit, &got.unit) {
                return Err(FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "`{context}` 的第 {index} 个参数声明单位 `{}`，收到 `{}`；不同单位不隐式换算",
                        unit.as_str(),
                        got.unit.as_str()
                    ),
                ));
            }
        }
        if let Base::Var(name) = &declared.base {
            if let Some(previous) = named_bindings.get(name.as_str()) {
                if !crate::equivalent_units(previous, &got.unit) {
                    return Err(FormulaError::new(
                        "unit",
                        usize::MAX,
                        format!(
                            "`{context}` 的单位变量 `{name}` 同时绑定 `{}` 与 `{}`；不同单位不隐式换算",
                            previous.as_str(),
                            got.unit.as_str()
                        ),
                    ));
                }
            } else {
                named_bindings.insert(name.as_str(), &got.unit);
            }
        }
        let got = Inferred {
            dim: UnitExpr::of(&got.unit),
            rank: if lifted { Rank::Scalar } else { got.rank },
            unit: Some(got.unit.clone()),
            axes: if lifted { Vec::new() } else { vec![String::new(); got.rank.arity()] },
        };
        unify_argument(
            want,
            &got,
            &mut subst,
            &format!("`{context}` 的第 {index} 个参数"),
        )?;
    }
    match &signature.ret.base {
        Base::Named(unit) => Ok(unit.clone()),
        Base::Var(name) if named_bindings.contains_key(name.as_str()) => {
            Ok((*named_bindings[name.as_str()]).clone())
        }
        Base::Var(_) | Base::Expr(_) => {
            let dim = normalize(&ret.dim, &subst);
            dim_to_unit(&dim).ok_or_else(|| {
                FormulaError::new(
                    "unit",
                    usize::MAX,
                    format!(
                        "`{context}` 在这次的实参下返回 `{}`，在契约里没有具名单位",
                        dim.label()
                    ),
                )
            })
        }
    }
}

/// 用实际操作数实例化一条公式，返回具名返回单位**与返回秩**。
///
/// 读数端需要两样东西：元素单位（由类型给出）和这一读数是标量、数组还是张量。
/// 只看实参形状推不出返回秩——归约会降秩（`slice_norm` 吃数组还标量），
/// 轴归约会把秩降掉一条轴，所以返回秩必须由同一条类型规则给出。
pub fn specialize_shape(
    compiled: &Compiled,
    args: &[ShapedArg],
) -> Result<(Unit, Rank), FormulaError> {
    let unit = specialize_return(compiled, args)?;
    Ok((unit, declared_return_rank(compiled, args)))
}

/// 返回秩：声明的返回秩，标量公式按元素提升时取实参的秩。
///
/// 提升是这条语言里唯一让结果形状由实参决定的情形，而且它只发生在
/// **所有**参数都声明为标量时（[`Rank::accepts`] 的下限规则不改变返回秩）。
fn declared_return_rank(compiled: &Compiled, args: &[ShapedArg]) -> Rank {
    let declared = compiled.signature.ret.rank;
    let all_scalar = compiled
        .signature
        .params
        .iter()
        .all(|param| param.rank == Rank::Scalar);
    if !all_scalar {
        return declared;
    }
    match args.iter().map(|arg| arg.rank).max() {
        Some(rank) if rank != Rank::Scalar && declared == Rank::Scalar => rank,
        _ => declared,
    }
}

/// 把声明类型转成推导类型：具名单位取维度，变量保留为变量，秩与命名轴照声明。
pub fn declared_to_inferred(ty: &Ty) -> Inferred {
    let dim = match &ty.base {
        Base::Named(unit) => UnitExpr::of(unit),
        Base::Var(name) => UnitExpr::var(name),
        Base::Expr(dim) => dim.clone(),
    };
    Inferred {
        dim,
        rank: ty.rank,
        unit: match &ty.base {
            Base::Named(unit) => Some(unit.clone()),
            _ => None,
        },
        axes: ty.axes.clone(),
    }
}

mod binary_rules;
mod inference;
mod kernels;
mod unification;

use inference::*;
pub use inference::literal_exact;
/// 实例化签名：把所有单位变量改名为本次调用独有的新变量（秩与命名轴照声明）。
use unification::{bare_var, instantiate, nominal_of, unify_argument};
pub use unification::{normalize, unify};
