//! 张量片段的证书镜像：`TTerm` ↔ Lean `TExpr`，`devalt_mirror` ↔ `devalT`，
//! `infert_mirror` ↔ `inferT`。构造子、拒绝条件、形状数学逐条同构——
//! 镜像偏差的表现是证书编译失败（内核 `decide` 判等不过），没有静默错误。
//! 轴名在翻译期落定：轴槽里的未绑定 `Var` 按轴名解析（与检查 / 求值端同一规则），
//! 翻译后不再有「是值还是轴」的歧义。

use std::collections::{BTreeMap, BTreeSet};

use num_bigint::BigInt;
use num_rational::BigRational;
use num_traits::Signed;

use super::{
    base_unit_expr, lequal, lmul, lnormalize, lnormalize_text, lscale,
    lsubst_normalize, lunit_atom, lunify, lvars, q_text, unsupported, LUExpr, LSubst,
    Untranslatable,
};
use crate::ast::{BinOp, Expr};
use crate::{Compiled, Library};
use num_traits::Zero;

fn rat(n: i64, d: i64) -> BigRational {
    BigRational::new(BigInt::from(n), BigInt::from(d))
}

fn rzero() -> BigRational {
    rat(0, 1)
}

fn rone() -> BigRational {
    rat(1, 1)
}

// ============ TTerm：与 Lean `TExpr` 逐构造子同构 ============

/// 与 Lean `TExpr` 构造子一一对应的张量项表示。
#[derive(Debug, Clone, PartialEq)]
pub enum TTerm {
    /// 字面量（精确有理标量）。
    Lit(BigRational),
    /// 变量。
    Var(String),
    /// 取负。
    Neg(Box<TTerm>),
    /// 加（同秩）。
    Add(Box<TTerm>, Box<TTerm>),
    /// 减（同秩）。
    Sub(Box<TTerm>, Box<TTerm>),
    /// 乘（一侧必须标量）。
    Mul(Box<TTerm>, Box<TTerm>),
    /// 除。
    Dviv(Box<TTerm>, Box<TTerm>),
    /// 逐元素乘（同秩）。
    Elemul(Box<TTerm>, Box<TTerm>),
    /// `<`
    Lt(Box<TTerm>, Box<TTerm>),
    /// `<=`
    Le(Box<TTerm>, Box<TTerm>),
    /// `==`
    Eq(Box<TTerm>, Box<TTerm>),
    /// 平方根。
    SqrtE(Box<TTerm>),
    /// 绝对值。
    AbsE(Box<TTerm>),
    /// 二元标量最小。
    MinS(Box<TTerm>, Box<TTerm>),
    /// 二元标量最大。
    MaxS(Box<TTerm>, Box<TTerm>),
    /// 全体最小归约。
    MinR(Box<TTerm>),
    /// 全体最大归约。
    MaxR(Box<TTerm>),
    /// 按轴最小归约。
    MinRA(Box<TTerm>, String),
    /// 按轴最大归约。
    MaxRA(Box<TTerm>, String),
    /// 三参夹取（边界标量）。
    ClampE(Box<TTerm>, Box<TTerm>, Box<TTerm>),
    /// 自然对数。
    LogE(Box<TTerm>),
    /// log(1+x)。
    Log1pE(Box<TTerm>),
    /// 指数。
    ExpE(Box<TTerm>),
    /// 正弦。
    SinE(Box<TTerm>),
    /// 余弦。
    CosE(Box<TTerm>),
    /// 常数指数幂。
    Powr(Box<TTerm>, BigRational),
    /// 全体求和。
    SumR(Box<TTerm>),
    /// 按轴求和。
    SumRA(Box<TTerm>, String),
    /// 全体均值。
    MeanR(Box<TTerm>),
    /// 按轴均值。
    MeanRA(Box<TTerm>, String),
    /// 全体中位数。
    MedianR(Box<TTerm>),
    /// 按轴中位数。
    MedianRA(Box<TTerm>, String),
    /// 全体积。
    ProdR(Box<TTerm>),
    /// 按轴积。
    ProdRA(Box<TTerm>, String),
    /// 全体零计数。
    CountZero(Box<TTerm>),
    /// 全体非零计数。
    CountTrue(Box<TTerm>),
    /// 按轴零计数。
    CountZeroA(Box<TTerm>, String),
    /// 按轴非零计数。
    CountTrueA(Box<TTerm>, String),
    /// 元素数。
    SizeE(Box<TTerm>),
    /// 点积。
    Dot(Box<TTerm>, Box<TTerm>),
    /// 全体 L2 范数。
    NormR(Box<TTerm>),
    /// 按轴 L2 范数。
    NormRA(Box<TTerm>, String),
    /// 全体 softmax。
    SoftmaxR(Box<TTerm>),
    /// 按轴 softmax。
    SoftmaxRA(Box<TTerm>, String),
    /// 全体 log_softmax。
    LogSoftmaxR(Box<TTerm>),
    /// 按轴 log_softmax。
    LogSoftmaxRA(Box<TTerm>, String),
    /// 命名轴缩并。
    ContractE(Box<TTerm>, Box<TTerm>, String),
    /// 末轴 × 首轴缩并。
    MatmulE(Box<TTerm>, Box<TTerm>),
    /// 按整数位置取值。
    GatherE(Box<TTerm>, Box<TTerm>, String),
    /// 按轴 argmax。
    ArgmaxE(Box<TTerm>, String),
    /// 降序排序。
    SortDesc(Box<TTerm>),
    /// 实对称特征值。
    EigvalshE(Box<TTerm>),
    /// 奇异值。
    SvdvalsE(Box<TTerm>),
    /// 逐行 L2。
    NormRows(Box<TTerm>),
    /// 逐列 L2。
    NormCols(Box<TTerm>),
    /// 沿轴 0 均值。
    MeanAxis0(Box<TTerm>),
    /// 沿轴 0 方差（ddof 是语法事实）。
    VarAxis0(Box<TTerm>, BigRational),
    /// 条件选择。
    WhereE(Box<TTerm>, Box<TTerm>, Box<TTerm>),
    /// 行空间残差（无精确语义；类型支柱专属构造子）。
    RowSpanResidual(Box<TTerm>, Box<TTerm>, Box<TTerm>),
    /// let 绑定（翻译完成后应已全部 β 归约）。
    Letv(String, Box<TTerm>, Box<TTerm>),
}

impl TTerm {
    /// 自由变量集合。
    pub fn free_vars(&self) -> BTreeSet<String> {
        let mut out = BTreeSet::new();
        self.collect_free(&mut BTreeSet::new(), &mut out);
        out
    }

    fn collect_free(&self, bound: &mut BTreeSet<String>, out: &mut BTreeSet<String>) {
        match self {
            TTerm::Lit(_) => {}
            TTerm::Var(name) => {
                if !bound.contains(name) {
                    out.insert(name.clone());
                }
            }
            TTerm::Letv(x, val, body) => {
                val.collect_free(bound, out);
                bound.insert(x.clone());
                body.collect_free(bound, out);
                bound.remove(x);
            }
            other => other.each_child(|child| child.collect_free(bound, out)),
        }
    }

    /// 逐构造子访问直接子项（不含轴名与指数参数）。
    pub fn each_child(&self, mut f: impl FnMut(&TTerm)) {
        match self {
            TTerm::Lit(_) | TTerm::Var(_) => {}
            TTerm::Neg(a) | TTerm::SqrtE(a) | TTerm::AbsE(a) | TTerm::MinR(a)
            | TTerm::MaxR(a) | TTerm::MinRA(a, _) | TTerm::MaxRA(a, _) | TTerm::LogE(a)
            | TTerm::Log1pE(a) | TTerm::ExpE(a) | TTerm::SinE(a) | TTerm::CosE(a)
            | TTerm::Powr(a, _) | TTerm::SumR(a) | TTerm::SumRA(a, _) | TTerm::MeanR(a)
            | TTerm::MeanRA(a, _) | TTerm::MedianR(a) | TTerm::MedianRA(a, _)
            | TTerm::ProdR(a) | TTerm::ProdRA(a, _) | TTerm::CountZero(a)
            | TTerm::CountTrue(a) | TTerm::CountZeroA(a, _) | TTerm::CountTrueA(a, _)
            | TTerm::SizeE(a) | TTerm::NormR(a) | TTerm::NormRA(a, _) | TTerm::SoftmaxR(a)
            | TTerm::SoftmaxRA(a, _) | TTerm::LogSoftmaxR(a) | TTerm::LogSoftmaxRA(a, _)
            | TTerm::ArgmaxE(a, _) | TTerm::SortDesc(a) | TTerm::EigvalshE(a)
            | TTerm::SvdvalsE(a) | TTerm::NormRows(a) | TTerm::NormCols(a)
            | TTerm::MeanAxis0(a) | TTerm::VarAxis0(a, _) => f(a),
            TTerm::Add(a, b) | TTerm::Sub(a, b) | TTerm::Mul(a, b) | TTerm::Dviv(a, b)
            | TTerm::Elemul(a, b) | TTerm::Lt(a, b) | TTerm::Le(a, b) | TTerm::Eq(a, b)
            | TTerm::MinS(a, b) | TTerm::MaxS(a, b) | TTerm::Dot(a, b)
            | TTerm::ContractE(a, b, _) | TTerm::MatmulE(a, b) | TTerm::GatherE(a, b, _) => {
                f(a);
                f(b);
            }
            TTerm::ClampE(a, b, c) | TTerm::WhereE(a, b, c) | TTerm::RowSpanResidual(a, b, c) => {
                f(a);
                f(b);
                f(c);
            }
            TTerm::Letv(_, val, body) => {
                f(val);
                f(body);
            }
        }
    }

    /// 捕获避免替换：`self[x := repl]`，let 绑定遮蔽时 alpha 重命名。
    pub fn subst(&self, x: &str, repl: &TTerm, fresh: &mut usize) -> TTerm {
        match self {
            TTerm::Lit(q) => TTerm::Lit(q.clone()),
            TTerm::Var(name) => {
                if name == x {
                    repl.clone()
                } else {
                    TTerm::Var(name.clone())
                }
            }
            TTerm::Letv(name, val, body) => {
                let val2 = val.subst(x, repl, fresh);
                if name == x {
                    TTerm::Letv(name.clone(), Box::new(val2), body.clone())
                } else if repl.free_vars().contains(name) {
                    *fresh += 1;
                    let renamed = format!("{name}%{fresh}");
                    let renamed_body = body.subst(name, &TTerm::Var(renamed.clone()), fresh);
                    TTerm::Letv(
                        renamed,
                        Box::new(val2),
                        Box::new(renamed_body.subst(x, repl, fresh)),
                    )
                } else {
                    TTerm::Letv(
                        name.clone(),
                        Box::new(val2),
                        Box::new(body.subst(x, repl, fresh)),
                    )
                }
            }
            other => other.map_children(&mut |child| child.subst(x, repl, fresh)),
        }
    }

    /// 结构映射直接子项（`map` 语义，逐构造子保持参数不动）。
    pub fn map_children(&self, f: &mut dyn FnMut(&TTerm) -> TTerm) -> TTerm {
        let mut b = |t: &TTerm| Box::new(f(t));
        match self {
            TTerm::Lit(q) => TTerm::Lit(q.clone()),
            TTerm::Var(name) => TTerm::Var(name.clone()),
            TTerm::Neg(a) => TTerm::Neg(b(a)),
            TTerm::Add(x, y) => TTerm::Add(b(x), b(y)),
            TTerm::Sub(x, y) => TTerm::Sub(b(x), b(y)),
            TTerm::Mul(x, y) => TTerm::Mul(b(x), b(y)),
            TTerm::Dviv(x, y) => TTerm::Dviv(b(x), b(y)),
            TTerm::Elemul(x, y) => TTerm::Elemul(b(x), b(y)),
            TTerm::Lt(x, y) => TTerm::Lt(b(x), b(y)),
            TTerm::Le(x, y) => TTerm::Le(b(x), b(y)),
            TTerm::Eq(x, y) => TTerm::Eq(b(x), b(y)),
            TTerm::SqrtE(a) => TTerm::SqrtE(b(a)),
            TTerm::AbsE(a) => TTerm::AbsE(b(a)),
            TTerm::MinS(x, y) => TTerm::MinS(b(x), b(y)),
            TTerm::MaxS(x, y) => TTerm::MaxS(b(x), b(y)),
            TTerm::MinR(a) => TTerm::MinR(b(a)),
            TTerm::MaxR(a) => TTerm::MaxR(b(a)),
            TTerm::MinRA(a, ax) => TTerm::MinRA(b(a), ax.clone()),
            TTerm::MaxRA(a, ax) => TTerm::MaxRA(b(a), ax.clone()),
            TTerm::ClampE(x, y, z) => TTerm::ClampE(b(x), b(y), b(z)),
            TTerm::LogE(a) => TTerm::LogE(b(a)),
            TTerm::Log1pE(a) => TTerm::Log1pE(b(a)),
            TTerm::ExpE(a) => TTerm::ExpE(b(a)),
            TTerm::SinE(a) => TTerm::SinE(b(a)),
            TTerm::CosE(a) => TTerm::CosE(b(a)),
            TTerm::Powr(a, e) => TTerm::Powr(b(a), e.clone()),
            TTerm::SumR(a) => TTerm::SumR(b(a)),
            TTerm::SumRA(a, ax) => TTerm::SumRA(b(a), ax.clone()),
            TTerm::MeanR(a) => TTerm::MeanR(b(a)),
            TTerm::MeanRA(a, ax) => TTerm::MeanRA(b(a), ax.clone()),
            TTerm::MedianR(a) => TTerm::MedianR(b(a)),
            TTerm::MedianRA(a, ax) => TTerm::MedianRA(b(a), ax.clone()),
            TTerm::ProdR(a) => TTerm::ProdR(b(a)),
            TTerm::ProdRA(a, ax) => TTerm::ProdRA(b(a), ax.clone()),
            TTerm::CountZero(a) => TTerm::CountZero(b(a)),
            TTerm::CountTrue(a) => TTerm::CountTrue(b(a)),
            TTerm::CountZeroA(a, ax) => TTerm::CountZeroA(b(a), ax.clone()),
            TTerm::CountTrueA(a, ax) => TTerm::CountTrueA(b(a), ax.clone()),
            TTerm::SizeE(a) => TTerm::SizeE(b(a)),
            TTerm::Dot(x, y) => TTerm::Dot(b(x), b(y)),
            TTerm::NormR(a) => TTerm::NormR(b(a)),
            TTerm::NormRA(a, ax) => TTerm::NormRA(b(a), ax.clone()),
            TTerm::SoftmaxR(a) => TTerm::SoftmaxR(b(a)),
            TTerm::SoftmaxRA(a, ax) => TTerm::SoftmaxRA(b(a), ax.clone()),
            TTerm::LogSoftmaxR(a) => TTerm::LogSoftmaxR(b(a)),
            TTerm::LogSoftmaxRA(a, ax) => TTerm::LogSoftmaxRA(b(a), ax.clone()),
            TTerm::ContractE(x, y, ax) => TTerm::ContractE(b(x), b(y), ax.clone()),
            TTerm::MatmulE(x, y) => TTerm::MatmulE(b(x), b(y)),
            TTerm::GatherE(x, y, ax) => TTerm::GatherE(b(x), b(y), ax.clone()),
            TTerm::ArgmaxE(a, ax) => TTerm::ArgmaxE(b(a), ax.clone()),
            TTerm::SortDesc(a) => TTerm::SortDesc(b(a)),
            TTerm::EigvalshE(a) => TTerm::EigvalshE(b(a)),
            TTerm::SvdvalsE(a) => TTerm::SvdvalsE(b(a)),
            TTerm::NormRows(a) => TTerm::NormRows(b(a)),
            TTerm::NormCols(a) => TTerm::NormCols(b(a)),
            TTerm::MeanAxis0(a) => TTerm::MeanAxis0(b(a)),
            TTerm::VarAxis0(a, d) => TTerm::VarAxis0(b(a), d.clone()),
            TTerm::WhereE(x, y, z) => TTerm::WhereE(b(x), b(y), b(z)),
            TTerm::RowSpanResidual(x, y, z) => TTerm::RowSpanResidual(b(x), b(y), b(z)),
            TTerm::Letv(x, val, body) => TTerm::Letv(x.clone(), b(val), b(body)),
        }
    }

    /// β 归约：全部 let 替换进身体（值先归约；小项直接替换避免指数膨胀）。
    pub fn beta_reduce(&self) -> TTerm {
        let mut fresh = 0usize;
        self.beta(&mut fresh)
    }

    fn beta(&self, fresh: &mut usize) -> TTerm {
        match self {
            TTerm::Letv(x, val, body) => {
                let v = val.beta(fresh);
                let b = body.beta(fresh);
                b.subst(x, &v, fresh).beta(fresh)
            }
            other => other.map_children(&mut |child| child.beta(fresh)),
        }
    }

    /// 数字字面量树：镜像 `isLiteralT`。
    pub fn is_literal_t(&self) -> bool {
        match self {
            TTerm::Lit(_) => true,
            TTerm::Neg(a) => a.is_literal_t(),
            TTerm::Add(a, b) | TTerm::Sub(a, b) | TTerm::Mul(a, b) | TTerm::Dviv(a, b) => {
                a.is_literal_t() && b.is_literal_t()
            }
            _ => false,
        }
    }
}

// ============ RTVal：与 Lean `TVal` 逐条同构的值镜像 ============

/// 张量值镜像：逐轴长度、逐轴名、行主序扁平精确有理数据。
#[derive(Debug, Clone, PartialEq)]
pub struct RTVal {
    /// 逐轴长度。
    pub lens: Vec<usize>,
    /// 逐轴名（空串 = 匿名轴）。
    pub names: Vec<String>,
    /// 行主序扁平数据。
    pub data: Vec<BigRational>,
}

impl RTVal {
    /// 标量值（秩 0）。
    pub fn scalar(q: BigRational) -> RTVal {
        RTVal {
            lens: Vec::new(),
            names: Vec::new(),
            data: vec![q],
        }
    }
}

fn shape_total(lens: &[usize]) -> usize {
    lens.iter().product()
}

fn strides(lens: &[usize]) -> Vec<usize> {
    (0..lens.len())
        .map(|i| shape_total(&lens[i + 1..]))
        .collect()
}

fn decode(lens: &[usize], mut i: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(lens.len());
    for k in 0..lens.len() {
        let block = shape_total(&lens[k + 1..]);
        if block == 0 {
            out.push(0);
        } else {
            out.push(i / block);
            i %= block;
        }
    }
    out
}

fn encode(lens: &[usize], coords: &[usize]) -> usize {
    strides(lens)
        .iter()
        .zip(coords.iter())
        .map(|(s, c)| s * c)
        .sum()
}

fn post_block(lens: &[usize], p: usize) -> usize {
    shape_total(&lens[(p + 1).min(lens.len())..])
}

fn find_axis(names: &[String], target: &str) -> Option<usize> {
    names.iter().position(|n| n == target)
}

fn zip_exact(
    f: impl Fn(&BigRational, &BigRational) -> Option<BigRational>,
    xs: &[BigRational],
    ys: &[BigRational],
) -> Option<Vec<BigRational>> {
    if xs.len() != ys.len() {
        return None;
    }
    xs.iter()
        .zip(ys.iter())
        .map(|(x, y)| f(x, y))
        .collect()
}

fn map_exact(
    f: impl Fn(&BigRational) -> Option<BigRational>,
    xs: &[BigRational],
) -> Option<Vec<BigRational>> {
    xs.iter().map(f).collect()
}

fn all_named_unique(names: &[String]) -> bool {
    names.iter().all(|n| !n.is_empty())
        && names
            .iter()
            .collect::<BTreeSet<_>>()
            .len()
            == names.len()
}

fn getd(data: &[BigRational], i: usize) -> BigRational {
    data.get(i).cloned().unwrap_or_else(rzero)
}

/// 轴合并：同秩逐槽核对，跨秩大侧定义布局（镜像 `mergeLens`）。
fn merge_lens(l: &RTVal, r: &RTVal) -> Option<(Vec<usize>, Vec<String>)> {
    if l.lens.len() == r.lens.len() {
        let mut lens = Vec::with_capacity(l.lens.len());
        let mut names = Vec::with_capacity(l.lens.len());
        for i in 0..l.lens.len() {
            if l.lens[i] != r.lens[i] {
                return None;
            }
            let ln = &l.names[i];
            let rn = &r.names[i];
            if !ln.is_empty() && !rn.is_empty() && ln != rn {
                return None;
            }
            lens.push(l.lens[i]);
            names.push(if ln.is_empty() { rn.clone() } else { ln.clone() });
        }
        Some((lens, names))
    } else if l.lens.len() > r.lens.len() {
        Some((l.lens.clone(), l.names.clone()))
    } else {
        Some((r.lens.clone(), r.names.clone()))
    }
}

/// 扩充到目标布局：同形通过 / 标量广播 / 全命名轴按名扩充（镜像 `expandTo`）。
fn expand_to(t: &RTVal, tlens: &[usize], tnames: &[String]) -> Option<RTVal> {
    if t.lens == tlens {
        let agree = t
            .names
            .iter()
            .zip(tnames.iter())
            .all(|(a, b)| a.is_empty() || b.is_empty() || a == b);
        if agree {
            return Some(RTVal {
                lens: tlens.to_vec(),
                names: tnames.to_vec(),
                data: t.data.clone(),
            });
        }
        return None;
    }
    if t.lens.is_empty() {
        if t.data.len() == 1 {
            return Some(RTVal {
                lens: tlens.to_vec(),
                names: tnames.to_vec(),
                data: vec![t.data[0].clone(); shape_total(tlens)],
            });
        }
        return None;
    }
    if !all_named_unique(&t.names) {
        return None;
    }
    let slots: Option<Vec<usize>> = t
        .names
        .iter()
        .map(|n| find_axis(tnames, n))
        .collect();
    let slots = slots?;
    if t.lens.len() == tlens.len() {
        return None;
    }
    for (i, slot) in slots.iter().enumerate() {
        if t.lens[i] != tlens.get(*slot).copied().unwrap_or(0) {
            return None;
        }
    }
    let total = shape_total(tlens);
    let mut data = Vec::with_capacity(total);
    for j in 0..total {
        let coords = decode(tlens, j);
        let small_coords: Vec<usize> = slots.iter().map(|p| coords.get(*p).copied().unwrap_or(0)).collect();
        let small_linear = encode(&t.lens, &small_coords);
        data.push(getd(&t.data, small_linear));
    }
    Some(RTVal {
        lens: tlens.to_vec(),
        names: tnames.to_vec(),
        data,
    })
}

/// 逐元素二元（镜像 `elementwise2`）。
fn elementwise2(
    f: impl Fn(&BigRational, &BigRational) -> Option<BigRational>,
    l: &RTVal,
    r: &RTVal,
) -> Option<RTVal> {
    let (tlens, tnames) = merge_lens(l, r)?;
    let a = expand_to(l, &tlens, &tnames)?;
    let b = expand_to(r, &tlens, &tnames)?;
    let data = zip_exact(f, &a.data, &b.data)?;
    Some(RTVal {
        lens: tlens,
        names: tnames,
        data,
    })
}

/// 逐元素一元（镜像 `elementwise1`）。
fn elementwise1(f: impl Fn(&BigRational) -> Option<BigRational>, t: &RTVal) -> Option<RTVal> {
    let data = map_exact(f, &t.data)?;
    Some(RTVal {
        lens: t.lens.clone(),
        names: t.names.clone(),
        data,
    })
}

/// 沿第 p 轴切片折叠（镜像 `reduceAxisT`）。
fn reduce_axis_t(
    t: &RTVal,
    p: usize,
    f: &dyn Fn(&[BigRational]) -> Option<BigRational>,
) -> Option<RTVal> {
    let axis_len = *t.lens.get(p)?;
    let post = post_block(&t.lens, p);
    if post == 0 {
        return None;
    }
    let mut out_lens = t.lens.clone();
    out_lens.remove(p);
    let mut out_names = t.names.clone();
    if p < out_names.len() {
        out_names.remove(p);
    }
    let out_total = shape_total(&out_lens);
    let mut data = Vec::with_capacity(out_total);
    for n in 0..out_total {
        let hi = n / post;
        let lo = n % post;
        let slice: Vec<BigRational> = (0..axis_len)
            .map(|k| getd(&t.data, (hi * axis_len + k) * post + lo))
            .collect();
        data.push(f(&slice)?);
    }
    Some(RTVal {
        lens: out_lens,
        names: out_names,
        data,
    })
}

fn reduce_all_t(
    t: &RTVal,
    f: &dyn Fn(&[BigRational]) -> Option<BigRational>,
) -> Option<RTVal> {
    f(&t.data).map(RTVal::scalar)
}

// ---- 切片折叠函数（镜像 fold*） ----

fn fold_sum(xs: &[BigRational]) -> Option<BigRational> {
    Some(xs.iter().fold(rzero(), |acc, x| acc + x))
}

fn fold_prod(xs: &[BigRational]) -> Option<BigRational> {
    Some(xs.iter().fold(rone(), |acc, x| acc * x))
}

fn fold_mean(xs: &[BigRational]) -> Option<BigRational> {
    if xs.is_empty() {
        return None;
    }
    let total = xs.iter().fold(rzero(), |acc, x| acc + x);
    Some(total / BigRational::from_integer(BigInt::from(xs.len() as i64)))
}

fn fold_min(xs: &[BigRational]) -> Option<BigRational> {
    let mut iter = xs.iter();
    let first = iter.next()?;
    Some(iter.fold(first.clone(), |acc, x| if x < &acc { x.clone() } else { acc }))
}

fn fold_max(xs: &[BigRational]) -> Option<BigRational> {
    let mut iter = xs.iter();
    let first = iter.next()?;
    Some(iter.fold(first.clone(), |acc, x| if x > &acc { x.clone() } else { acc }))
}

fn fold_count_zero(xs: &[BigRational]) -> Option<BigRational> {
    let count = xs.iter().filter(|x| x.is_zero()).count();
    Some(BigRational::from_integer(BigInt::from(count as i64)))
}

fn fold_count_true(xs: &[BigRational]) -> Option<BigRational> {
    let count = xs.iter().filter(|x| !x.is_zero()).count();
    Some(BigRational::from_integer(BigInt::from(count as i64)))
}

fn qsqrt_exact(a: &BigRational) -> Option<BigRational> {
    // 镜像 Q.sqrtExact：分子分母都是完全平方（含符号条件 0 ≤ num）。
    if a < &rzero() {
        return None;
    }
    let num = a.numer();
    let den = a.denom();
    let num_sqrt = num.sqrt();
    if num_sqrt.clone() * num_sqrt.clone() != *num {
        return None;
    }
    let den_sqrt = den.sqrt();
    if den_sqrt.clone() * den_sqrt.clone() != *den {
        return None;
    }
    Some(BigRational::new(num_sqrt, den_sqrt))
}

fn fold_norm(xs: &[BigRational]) -> Option<BigRational> {
    let sumsq = xs.iter().fold(rzero(), |acc, x| acc + x * x);
    qsqrt_exact(&sumsq)
}

fn insert_sorted(x: BigRational, sorted: Vec<BigRational>) -> Vec<BigRational> {
    let mut out = Vec::with_capacity(sorted.len() + 1);
    let mut placed = false;
    for y in sorted {
        if !placed && x <= y {
            out.push(x.clone());
            placed = true;
        }
        out.push(y);
    }
    if !placed {
        out.push(x);
    }
    out
}

fn sort_q(xs: &[BigRational]) -> Vec<BigRational> {
    // 镜像 Lean 的 foldr 插入排序：从右端开始逐个 insertSorted。
    let mut acc: Vec<BigRational> = Vec::new();
    for x in xs.iter().rev() {
        acc = insert_sorted(x.clone(), acc);
    }
    acc
}

fn fold_median(xs: &[BigRational]) -> Option<BigRational> {
    if xs.is_empty() {
        return None;
    }
    let sorted = sort_q(xs);
    let n = sorted.len();
    if n % 2 == 1 {
        Some(sorted[n / 2].clone())
    } else {
        let a = sorted.get(n / 2 - 1)?;
        let b = sorted.get(n / 2)?;
        Some((a + b) / BigRational::from_integer(BigInt::from(2)))
    }
}

fn fold_argmax(xs: &[BigRational]) -> Option<BigRational> {
    let first = xs.first()?;
    let mut best = 0usize;
    let mut best_val = first.clone();
    for (index, x) in xs.iter().enumerate().skip(1) {
        if &best_val < x {
            best = index;
            best_val = x.clone();
        }
    }
    Some(BigRational::from_integer(BigInt::from(best as i64)))
}

/// 沿轴逐切片变换（镜像 `mapAxisT`）。
fn map_axis_t(
    t: &RTVal,
    p: usize,
    f: &dyn Fn(&[BigRational]) -> Option<Vec<BigRational>>,
) -> Option<RTVal> {
    let axis_len = *t.lens.get(p)?;
    let post = post_block(&t.lens, p);
    if post == 0 || axis_len == 0 {
        return None;
    }
    let slice_count = t.data.len() / (axis_len * post);
    let mut buf = vec![rzero(); t.data.len()];
    for s in 0..slice_count {
        let hi = s / post;
        let lo = s % post;
        let slice: Vec<BigRational> = (0..axis_len)
            .map(|k| getd(&t.data, (hi * axis_len + k) * post + lo))
            .collect();
        let out = f(&slice)?;
        if out.len() != axis_len {
            return None;
        }
        for (k, v) in out.into_iter().enumerate() {
            buf[(hi * axis_len + k) * post + lo] = v;
        }
    }
    Some(RTVal {
        lens: t.lens.clone(),
        names: t.names.clone(),
        data: buf,
    })
}

/// softmax 切片（镜像 `softmaxSlice`）。
fn softmax_slice(log_target: bool, vals: &[BigRational]) -> Option<Vec<BigRational>> {
    let x0 = vals.first()?;
    if !vals.iter().skip(1).all(|x| x == x0) {
        return None;
    }
    let n = vals.len();
    let ratio = BigRational::from_integer(BigInt::from(1)) / BigRational::from_integer(BigInt::from(n as i64));
    if log_target {
        if n == 1 {
            Some(vec![rzero(); n])
        } else {
            None
        }
    } else {
        Some(vec![ratio; n])
    }
}

/// 命名轴缩并（镜像 `contractT`）。
fn contract_t(x: &RTVal, y: &RTVal, px: usize, py: usize) -> Option<RTVal> {
    let klen = *x.lens.get(px)?;
    let klen_y = *y.lens.get(py)?;
    if klen != klen_y {
        return None;
    }
    let mut lens_xo = x.lens.clone();
    lens_xo.remove(px);
    let mut lens_yo = y.lens.clone();
    lens_yo.remove(py);
    let mut names_xo = x.names.clone();
    if px < names_xo.len() {
        names_xo.remove(px);
    }
    let mut names_yo = y.names.clone();
    if py < names_yo.len() {
        names_yo.remove(py);
    }
    let post_x = post_block(&x.lens, px);
    let post_y = post_block(&y.lens, py);
    if post_x == 0 || post_y == 0 {
        return None;
    }
    let count_x = shape_total(&lens_xo);
    let count_y = shape_total(&lens_yo);
    let mut data = Vec::with_capacity(count_x * count_y);
    for i in 0..count_x {
        let hi_x = i / post_x;
        let lo_x = i % post_x;
        for j in 0..count_y {
            let hi_y = j / post_y;
            let lo_y = j % post_y;
            let mut acc = rzero();
            for k in 0..klen {
                acc += getd(&x.data, (hi_x * klen + k) * post_x + lo_x)
                    * getd(&y.data, (hi_y * klen + k) * post_y + lo_y);
            }
            data.push(acc);
        }
    }
    let mut out_lens = lens_xo;
    out_lens.extend(lens_yo.iter().copied());
    let mut out_names = names_xo;
    out_names.extend(names_yo.iter().cloned());
    Some(RTVal {
        lens: out_lens,
        names: out_names,
        data,
    })
}

/// gather（镜像 `gatherT`）。
fn gather_t(x: &RTVal, idx: &RTVal, p: usize) -> Option<RTVal> {
    let axis_len = *x.lens.get(p)?;
    let mut rest_lens = x.lens.clone();
    rest_lens.remove(p);
    if idx.lens != rest_lens {
        return None;
    }
    let post = post_block(&x.lens, p);
    if post == 0 {
        return None;
    }
    let mut data = Vec::with_capacity(idx.data.len());
    for (out, raw) in idx.data.iter().enumerate() {
        if raw.denom() != &BigInt::from(1) || raw < &rzero() {
            return None;
        }
        let at_pos: usize = raw.numer().to_string().parse().ok()?;
        if at_pos >= axis_len {
            return None;
        }
        let hi = out / post;
        let lo = out % post;
        data.push(getd(&x.data, (hi * axis_len + at_pos) * post + lo));
    }
    Some(RTVal {
        lens: idx.lens.clone(),
        names: idx.names.clone(),
        data,
    })
}

/// 对角判定（镜像 `isDiagonal`）。
fn is_diagonal(t: &RTVal) -> bool {
    if t.lens.len() != 2 || t.lens[0] != t.lens[1] {
        return false;
    }
    let n = t.lens[1];
    for i in 0..t.data.len() {
        let row = i / n.max(1);
        let col = i % n.max(1);
        if row != col && !getd(&t.data, i).is_zero() {
            return false;
        }
    }
    true
}

fn diagonal_entries(t: &RTVal) -> Vec<BigRational> {
    if t.lens.len() != 2 {
        return Vec::new();
    }
    let n = t.lens[1];
    let entries: Vec<BigRational> = (0..n).map(|k| getd(&t.data, k * n + k)).collect();
    sort_q(&entries)
}

fn qpow_exact(x: &BigRational, e: &BigRational) -> Option<BigRational> {
    // 镜像 Q.powExact：整数指数闭合，非整数指数放弃。
    if e.denom() != &BigInt::from(1) {
        return None;
    }
    let num = e.numer().clone();
    let zero = BigInt::from(0);
    if num >= zero {
        let n: u32 = num.to_string().parse().ok()?;
        Some(pow_nonneg(x, n))
    } else {
        let n: u32 = (-&num).to_string().parse().ok()?;
        let powered = pow_nonneg(x, n);
        if powered.is_zero() {
            None
        } else {
            Some(BigRational::from_integer(BigInt::from(1)) / powered)
        }
    }
}

fn pow_nonneg(x: &BigRational, n: u32) -> BigRational {
    let mut acc = rone();
    for _ in 0..n {
        acc *= x;
    }
    acc
}

// ============ devalT 的 Rust 镜像 ============

type RTEnv = Vec<(String, RTVal)>;

fn renv_lookup<'a>(env: &'a RTEnv, x: &str) -> Option<&'a RTVal> {
    env.iter().find(|(n, _)| n == x).map(|(_, v)| v)
}

/// `devalT` 逐构造子镜像。部分函数：除零、负开方、域外对数、不精确超越、
/// 形状不合、非对角谱输入 —— 全部如实 None，与内核同一口径。
pub fn devalt_mirror(term: &TTerm, env: &RTEnv) -> Option<RTVal> {
    match term {
        TTerm::Lit(q) => Some(RTVal::scalar(q.clone())),
        TTerm::Var(x) => renv_lookup(env, x).cloned(),
        TTerm::Neg(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(|x| Some(-x), &t)
        }
        TTerm::Add(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if x.lens.len() != y.lens.len() {
                return None;
            }
            elementwise2(|u, v| Some(u + v), &x, &y)
        }
        TTerm::Sub(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if x.lens.len() != y.lens.len() {
                return None;
            }
            elementwise2(|u, v| Some(u - v), &x, &y)
        }
        TTerm::Mul(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if !x.lens.is_empty() && !y.lens.is_empty() {
                return None;
            }
            elementwise2(|u, v| Some(u * v), &x, &y)
        }
        TTerm::Dviv(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| {
                    if v.is_zero() {
                        None
                    } else {
                        Some(u / v)
                    }
                },
                &x,
                &y,
            )
        }
        TTerm::Elemul(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if x.lens.len() != y.lens.len() {
                return None;
            }
            elementwise2(|u, v| Some(u * v), &x, &y)
        }
        TTerm::Lt(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| Some(if u < v { rone() } else { rzero() }),
                &x,
                &y,
            )
        }
        TTerm::Le(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| Some(if u <= v { rone() } else { rzero() }),
                &x,
                &y,
            )
        }
        TTerm::Eq(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| Some(if u == v { rone() } else { rzero() }),
                &x,
                &y,
            )
        }
        TTerm::SqrtE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(|x| qsqrt_exact(x), &t)
        }
        TTerm::AbsE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(|x| Some(x.abs()), &t)
        }
        TTerm::MinS(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| Some(if u <= v { u.clone() } else { v.clone() }),
                &x,
                &y,
            )
        }
        TTerm::MaxS(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            elementwise2(
                |u, v| Some(if u <= v { v.clone() } else { u.clone() }),
                &x,
                &y,
            )
        }
        TTerm::MinR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_min)
        }
        TTerm::MaxR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_max)
        }
        TTerm::MinRA(a, axis) => axis_reduce(a, axis, env, &fold_min),
        TTerm::MaxRA(a, axis) => axis_reduce(a, axis, env, &fold_max),
        TTerm::ClampE(v, lo, hi) => {
            let tv = devalt_mirror(v, env)?;
            let tl = devalt_mirror(lo, env)?;
            let th = devalt_mirror(hi, env)?;
            if tl.data.len() != 1 || th.data.len() != 1 {
                return None;
            }
            if !tl.lens.is_empty() || !th.lens.is_empty() {
                return None;
            }
            let l = tl.data[0].clone();
            let h = th.data[0].clone();
            if h < l {
                return None;
            }
            elementwise1(
                |x| {
                    let lower = if x > &l { x.clone() } else { l.clone() };
                    Some(if lower < h { lower } else { h.clone() })
                },
                &tv,
            )
        }
        TTerm::LogE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(
                |x| {
                    if x == &rone() {
                        Some(rzero())
                    } else {
                        None
                    }
                },
                &t,
            )
        }
        TTerm::Log1pE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(
                |x| {
                    if x.is_zero() {
                        Some(rzero())
                    } else {
                        None
                    }
                },
                &t,
            )
        }
        TTerm::ExpE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(
                |x| {
                    if x.is_zero() {
                        Some(rone())
                    } else {
                        None
                    }
                },
                &t,
            )
        }
        TTerm::SinE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(
                |x| {
                    if x.is_zero() {
                        Some(rzero())
                    } else {
                        None
                    }
                },
                &t,
            )
        }
        TTerm::CosE(a) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(
                |x| {
                    if x.is_zero() {
                        Some(rone())
                    } else {
                        None
                    }
                },
                &t,
            )
        }
        TTerm::Powr(a, e) => {
            let t = devalt_mirror(a, env)?;
            elementwise1(|x| qpow_exact(x, e), &t)
        }
        TTerm::SumR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_sum)
        }
        TTerm::SumRA(a, axis) => axis_reduce(a, axis, env, &fold_sum),
        TTerm::MeanR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_mean)
        }
        TTerm::MeanRA(a, axis) => axis_reduce(a, axis, env, &fold_mean),
        TTerm::MedianR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_median)
        }
        TTerm::MedianRA(a, axis) => axis_reduce(a, axis, env, &fold_median),
        TTerm::ProdR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_prod)
        }
        TTerm::ProdRA(a, axis) => axis_reduce(a, axis, env, &fold_prod),
        TTerm::CountZero(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_count_zero)
        }
        TTerm::CountTrue(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_count_true)
        }
        TTerm::CountZeroA(a, axis) => axis_reduce(a, axis, env, &fold_count_zero),
        TTerm::CountTrueA(a, axis) => axis_reduce(a, axis, env, &fold_count_true),
        TTerm::SizeE(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            Some(RTVal::scalar(BigRational::from_integer(BigInt::from(
                t.data.len() as i64,
            ))))
        }
        TTerm::Dot(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if x.lens.is_empty() || y.lens.is_empty() {
                return None;
            }
            if x.lens != y.lens {
                return None;
            }
            let prods = zip_exact(|u, v| Some(u * v), &x.data, &y.data)?;
            Some(RTVal::scalar(prods.iter().fold(rzero(), |acc, p| acc + p)))
        }
        TTerm::NormR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            reduce_all_t(&t, &fold_norm)
        }
        TTerm::NormRA(a, axis) => axis_reduce(a, axis, env, &fold_norm),
        TTerm::SoftmaxR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            let data = softmax_slice(false, &t.data)?;
            Some(RTVal {
                lens: t.lens.clone(),
                names: t.names.clone(),
                data,
            })
        }
        TTerm::SoftmaxRA(a, axis) => {
            let t = devalt_mirror(a, env)?;
            let p = find_axis(&t.names, axis)?;
            map_axis_t(&t, p, &|vals| softmax_slice(false, vals))
        }
        TTerm::LogSoftmaxR(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.is_empty() {
                return None;
            }
            let data = softmax_slice(true, &t.data)?;
            Some(RTVal {
                lens: t.lens.clone(),
                names: t.names.clone(),
                data,
            })
        }
        TTerm::LogSoftmaxRA(a, axis) => {
            let t = devalt_mirror(a, env)?;
            let p = find_axis(&t.names, axis)?;
            map_axis_t(&t, p, &|vals| softmax_slice(true, vals))
        }
        TTerm::ContractE(a, b, axis) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            let px = find_axis(&x.names, axis)?;
            let py = find_axis(&y.names, axis)?;
            contract_t(&x, &y, px, py)
        }
        TTerm::MatmulE(a, b) => {
            let x = devalt_mirror(a, env)?;
            let y = devalt_mirror(b, env)?;
            if x.lens.is_empty() || y.lens.is_empty() {
                return None;
            }
            contract_t(&x, &y, x.lens.len() - 1, 0)
        }
        TTerm::GatherE(xv, idx, axis) => {
            let x = devalt_mirror(xv, env)?;
            let i = devalt_mirror(idx, env)?;
            let p = find_axis(&x.names, axis)?;
            gather_t(&x, &i, p)
        }
        TTerm::ArgmaxE(a, axis) => axis_reduce(a, axis, env, &fold_argmax),
        TTerm::SortDesc(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 1 {
                return None;
            }
            let mut data = sort_q(&t.data);
            data.reverse();
            Some(RTVal {
                lens: t.lens.clone(),
                names: t.names.clone(),
                data,
            })
        }
        TTerm::EigvalshE(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 || !is_diagonal(&t) {
                return None;
            }
            let n = t.lens[0];
            Some(RTVal {
                lens: vec![n],
                names: vec![String::new()],
                data: diagonal_entries(&t),
            })
        }
        TTerm::SvdvalsE(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 || !is_diagonal(&t) {
                return None;
            }
            let n = t.lens[0];
            let mut entries: Vec<BigRational> = diagonal_entries(&t)
                .iter()
                .map(|x| x.abs())
                .collect();
            entries.sort();
            entries.reverse();
            Some(RTVal {
                lens: vec![n],
                names: vec![String::new()],
                data: entries,
            })
        }
        TTerm::NormRows(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 {
                return None;
            }
            reduce_axis_t(&t, 1, &fold_norm)
        }
        TTerm::NormCols(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 {
                return None;
            }
            reduce_axis_t(&t, 0, &fold_norm)
        }
        TTerm::MeanAxis0(a) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 {
                return None;
            }
            reduce_axis_t(&t, 0, &fold_mean)
        }
        TTerm::VarAxis0(a, ddof) => {
            let t = devalt_mirror(a, env)?;
            if t.lens.len() != 2 {
                return None;
            }
            if ddof.denom() != &BigInt::from(1) || ddof < &rzero() {
                return None;
            }
            let ddof_n: usize = ddof.numer().to_string().parse().ok()?;
            reduce_axis_t(&t, 0, &move |vals| {
                let mu = fold_mean(vals)?;
                let ss = vals
                    .iter()
                    .fold(rzero(), |acc, x| acc + (x - &mu) * (x - &mu));
                if vals.len() <= ddof_n {
                    return None;
                }
                Some(ss / BigRational::from_integer(BigInt::from((vals.len() - ddof_n) as i64)))
            })
        }
        TTerm::WhereE(c, tv, fv) => {
            let tc = devalt_mirror(c, env)?;
            let tt = devalt_mirror(tv, env)?;
            let tf = devalt_mirror(fv, env)?;
            let (tlens, tnames) = merge_lens(&tt, &tf)?;
            let ec = expand_to(&tc, &tlens, &tnames)?;
            let et = expand_to(&tt, &tlens, &tnames)?;
            let ef = expand_to(&tf, &tlens, &tnames)?;
            if ec.data.len() != et.data.len() || et.data.len() != ef.data.len() {
                return None;
            }
            let mut data = Vec::with_capacity(ec.data.len());
            for i in 0..ec.data.len() {
                data.push(if !ec.data[i].is_zero() {
                    et.data[i].clone()
                } else {
                    ef.data[i].clone()
                });
            }
            Some(RTVal {
                lens: tlens,
                names: tnames,
                data,
            })
        }
        TTerm::RowSpanResidual(..) => None,
        TTerm::Letv(x, val, body) => {
            let v = devalt_mirror(val, env)?;
            let mut inner = vec![(x.clone(), v)];
            inner.extend(env.iter().cloned());
            devalt_mirror(body, &inner)
        }
    }
}

fn axis_reduce(
    a: &TTerm,
    axis: &str,
    env: &RTEnv,
    f: &dyn Fn(&[BigRational]) -> Option<BigRational>,
) -> Option<RTVal> {
    let t = devalt_mirror(a, env)?;
    let p = find_axis(&t.names, axis)?;
    reduce_axis_t(&t, p, f)
}

// ============ inferT 的 Rust 镜像 ============

/// 推理值镜像：维度 + 秩 + 命名轴 + 名义标签（与 Lean `Tinfer` 逐字段同构）。
#[derive(Debug, Clone, PartialEq)]
pub struct RTinfer {
    /// 维度（Lean `UExpr` 因子表镜像）。
    pub dim: LUExpr,
    /// 秩。
    pub rank: usize,
    /// 命名轴。
    pub axes: Vec<String>,
    /// 名义标签。
    pub tag: Option<String>,
}

fn tinfer_of_literal() -> RTinfer {
    RTinfer {
        dim: Vec::new(),
        rank: 0,
        axes: Vec::new(),
        tag: None,
    }
}

fn axes_compat(a: &[String], b: &[String]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| x == y || x.is_empty() || y.is_empty())
}

fn axes_merge(a: &[String], b: &[String]) -> Vec<String> {
    if a.len() != b.len() {
        return a.to_vec();
    }
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| if x.is_empty() { y.clone() } else { x.clone() })
        .collect()
}

fn without_axis(t: &RTinfer, p: usize) -> RTinfer {
    let mut axes = t.axes.clone();
    if p < axes.len() {
        axes.remove(p);
    }
    RTinfer {
        dim: t.dim.clone(),
        rank: t.rank.saturating_sub(1),
        axes,
        tag: t.tag.clone(),
    }
}

fn named_subset(small: &RTinfer, big: &RTinfer) -> bool {
    small.rank != 0
        && small.rank < big.rank
        && small.axes.iter().all(|n| !n.is_empty())
        && small.axes.iter().collect::<BTreeSet<_>>().len() == small.axes.len()
        && small.axes.iter().all(|n| big.axes.contains(n))
}

fn unify_t(l: &RTinfer, r: &RTinfer, s: &LSubst) -> Option<LSubst> {
    if l.rank != r.rank {
        return None;
    }
    if let (Some(a), Some(b)) = (&l.tag, &r.tag) {
        if a != b {
            return None;
        }
    }
    lunify(&l.dim, &r.dim, s)
}

fn full_reduction(v: &RTinfer) -> Option<RTinfer> {
    if v.rank == 0 {
        return None;
    }
    Some(RTinfer {
        dim: v.dim.clone(),
        rank: 0,
        axes: Vec::new(),
        tag: v.tag.clone(),
    })
}

fn axis_reduction(v: &RTinfer, axis: &str) -> Option<RTinfer> {
    if v.rank == 0 {
        return None;
    }
    let p = find_axis(&v.axes, axis)?;
    Some(without_axis(v, p))
}

fn require_dimensionless(v: &RTinfer, s: &LSubst) -> Option<LSubst> {
    let vn = lsubst_normalize(&v.dim, s);
    if lequal(&vn, &Vec::new()) {
        return Some(s.clone());
    }
    if !lvars(&vn).is_empty() {
        return lunify(&v.dim, &Vec::new(), s);
    }
    None
}

fn require_index_unit(v: &RTinfer, s: &LSubst) -> Option<LSubst> {
    let want = lunit_atom("index");
    let vn = lsubst_normalize(&v.dim, s);
    if lequal(&vn, &want) {
        return Some(s.clone());
    }
    if !lvars(&vn).is_empty() {
        return lunify(&v.dim, &want, s);
    }
    None
}

fn unify_skip_lit(
    l: &RTinfer,
    r: &RTinfer,
    ll: bool,
    rl: bool,
    s: &LSubst,
) -> Option<LSubst> {
    if ll || rl {
        Some(s.clone())
    } else {
        unify_t(l, r, s)
    }
}

fn lit_aware_result(l: &RTinfer, r: &RTinfer, ll: bool, rl: bool) -> RTinfer {
    if ll && !rl {
        r.clone()
    } else {
        l.clone()
    }
}

fn cmp_rule(l: &RTinfer, r: &RTinfer, s: &LSubst) -> Option<(RTinfer, LSubst)> {
    if l.rank != r.rank && l.rank != 0 && r.rank != 0 {
        return None;
    }
    if l.rank == r.rank && !axes_compat(&l.axes, &r.axes) {
        return None;
    }
    let merged = l.rank.max(r.rank);
    let axes = if l.rank >= r.rank {
        l.axes.clone()
    } else {
        r.axes.clone()
    };
    let aligned_l = RTinfer {
        dim: l.dim.clone(),
        rank: merged,
        axes: if l.rank == merged {
            l.axes.clone()
        } else {
            vec![String::new(); merged]
        },
        tag: l.tag.clone(),
    };
    let aligned_r = RTinfer {
        dim: r.dim.clone(),
        rank: merged,
        axes: if r.rank == merged {
            r.axes.clone()
        } else {
            vec![String::new(); merged]
        },
        tag: r.tag.clone(),
    };
    let s1 = unify_t(&aligned_l, &aligned_r, s)?;
    Some((
        RTinfer {
            dim: lunit_atom("flag"),
            rank: merged,
            axes,
            tag: Some("flag".to_string()),
        },
        s1,
    ))
}

/// 类型环境镜像：变量名到推理值（前遮蔽联想表）。
type RTEnvU = Vec<(String, RTinfer)>;

fn renvu_lookup<'a>(env: &'a RTEnvU, x: &str) -> Option<&'a RTinfer> {
    env.iter().find(|(n, _)| n == x).map(|(_, v)| v)
}

/// 镜像 Lean inferT 的加法 / 减法 / 比较之外的统一收尾。
fn aligned_like(
    ta: &RTinfer,
    tb: &RTinfer,
    dim: LUExpr,
    tag: Option<String>,
    s1: &LSubst,
) -> Option<(RTinfer, LSubst)> {
    Some((
        RTinfer {
            dim,
            rank: ta.rank.max(tb.rank),
            axes: if ta.rank >= tb.rank {
                ta.axes.clone()
            } else {
                tb.axes.clone()
            },
            tag,
        },
        s1.clone(),
    ))
}

/// `inferT` 逐构造子镜像。
pub fn infert_mirror(
    term: &TTerm,
    env: &RTEnvU,
    s: &LSubst,
) -> Option<(RTinfer, LSubst)> {
    match term {
        TTerm::Lit(_) => Some((tinfer_of_literal(), s.clone())),
        TTerm::Var(x) => renvu_lookup(env, x).cloned().map(|t| (t, s.clone())),
        TTerm::Neg(a) => infert_mirror(a, env, s),
        TTerm::Add(a, b) | TTerm::Sub(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank != tb.rank || !axes_compat(&ta.axes, &tb.axes) {
                return None;
            }
            let s2 = unify_t(&ta, &tb, &s1)?;
            let tag = ta.tag.clone().or(tb.tag.clone());
            Some((
                RTinfer {
                    dim: ta.dim.clone(),
                    rank: ta.rank,
                    axes: axes_merge(&ta.axes, &tb.axes),
                    tag,
                },
                s2,
            ))
        }
        TTerm::Mul(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank != 0 && tb.rank != 0 {
                return None;
            }
            aligned_like(&ta, &tb, lmul(&ta.dim, &tb.dim), None, &s1)
        }
        TTerm::Dviv(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank != 0 && tb.rank != 0 && ta.rank != tb.rank && !named_subset(&tb, &ta) {
                return None;
            }
            if ta.rank == tb.rank && !axes_compat(&ta.axes, &tb.axes) {
                return None;
            }
            aligned_like(&ta, &tb, super::ldiv(&ta.dim, &tb.dim), None, &s1)
        }
        TTerm::Elemul(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank != tb.rank || !axes_compat(&ta.axes, &tb.axes) {
                return None;
            }
            Some((
                RTinfer {
                    dim: lmul(&ta.dim, &tb.dim),
                    rank: ta.rank,
                    axes: axes_merge(&ta.axes, &tb.axes),
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::Lt(a, b) | TTerm::Le(a, b) | TTerm::Eq(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            cmp_rule(&ta, &tb, &s1)
        }
        TTerm::SqrtE(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((
                RTinfer {
                    dim: lscale(&rat(1, 2), &ta.dim),
                    rank: ta.rank,
                    axes: ta.axes.clone(),
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::AbsE(a) => infert_mirror(a, env, s),
        TTerm::MinS(a, b) | TTerm::MaxS(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank != 0 || tb.rank != 0 {
                return None;
            }
            let ll = a.is_literal_t();
            let rl = b.is_literal_t();
            let s2 = unify_skip_lit(&ta, &tb, ll, rl, &s1)?;
            Some((lit_aware_result(&ta, &tb, ll, rl), s2))
        }
        TTerm::MinR(a) | TTerm::MaxR(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((full_reduction(&ta)?, s1))
        }
        TTerm::MinRA(a, axis) | TTerm::MaxRA(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((axis_reduction(&ta, axis)?, s1))
        }
        TTerm::ClampE(v, lo, hi) => {
            let (tv, s1) = infert_mirror(v, env, s)?;
            let (tl, _) = infert_mirror(lo, env, s)?;
            let (th, _) = infert_mirror(hi, env, s)?;
            if tl.rank != 0 || th.rank != 0 {
                return None;
            }
            let align = |bound: &RTinfer| RTinfer {
                dim: bound.dim.clone(),
                rank: tv.rank,
                axes: tv.axes.clone(),
                tag: bound.tag.clone(),
            };
            let s3 = if lo.is_literal_t() {
                Some(s1)
            } else {
                unify_t(&tv, &align(&tl), &s1)
            }?;
            let s5 = if hi.is_literal_t() {
                Some(s3)
            } else {
                unify_t(&tv, &align(&th), &s3)
            }?;
            Some((tv, s5))
        }
        TTerm::LogE(a) | TTerm::Log1pE(a) | TTerm::ExpE(a) | TTerm::SinE(a)
        | TTerm::CosE(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let s2 = require_dimensionless(&ta, &s1)?;
            Some((
                RTinfer {
                    dim: Vec::new(),
                    rank: ta.rank,
                    axes: ta.axes.clone(),
                    tag: None,
                },
                s2,
            ))
        }
        TTerm::Powr(a, e) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((
                RTinfer {
                    dim: lscale(e, &ta.dim),
                    rank: ta.rank,
                    axes: ta.axes.clone(),
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::SumR(a) | TTerm::MeanR(a) | TTerm::MedianR(a) | TTerm::ProdR(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((full_reduction(&ta)?, s1))
        }
        TTerm::SumRA(a, axis) | TTerm::MeanRA(a, axis) | TTerm::MedianRA(a, axis)
        | TTerm::ProdRA(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((axis_reduction(&ta, axis)?, s1))
        }
        TTerm::CountZero(a) | TTerm::CountTrue(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 {
                return None;
            }
            Some((
                RTinfer {
                    dim: lunit_atom("count"),
                    rank: 0,
                    axes: Vec::new(),
                    tag: Some("count".to_string()),
                },
                s1,
            ))
        }
        TTerm::CountZeroA(a, axis) | TTerm::CountTrueA(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let r = axis_reduction(&ta, axis)?;
            Some((
                RTinfer {
                    dim: lunit_atom("count"),
                    rank: r.rank,
                    axes: r.axes.clone(),
                    tag: Some("count".to_string()),
                },
                s1,
            ))
        }
        TTerm::SizeE(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 {
                return None;
            }
            Some((
                RTinfer {
                    dim: lunit_atom("count"),
                    rank: 0,
                    axes: Vec::new(),
                    tag: Some("count".to_string()),
                },
                s1,
            ))
        }
        TTerm::Dot(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank == 0 || tb.rank == 0 || ta.rank != tb.rank {
                return None;
            }
            if !axes_compat(&ta.axes, &tb.axes) {
                return None;
            }
            Some((
                RTinfer {
                    dim: lmul(&ta.dim, &tb.dim),
                    rank: 0,
                    axes: Vec::new(),
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::NormR(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 {
                return None;
            }
            Some((
                RTinfer {
                    dim: ta.dim.clone(),
                    rank: 0,
                    axes: Vec::new(),
                    tag: ta.tag.clone(),
                },
                s1,
            ))
        }
        TTerm::NormRA(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            Some((axis_reduction(&ta, axis)?, s1))
        }
        TTerm::SoftmaxR(a) | TTerm::LogSoftmaxR(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 {
                return None;
            }
            let s2 = require_dimensionless(&ta, &s1)?;
            Some((
                RTinfer {
                    dim: Vec::new(),
                    rank: ta.rank,
                    axes: ta.axes.clone(),
                    tag: None,
                },
                s2,
            ))
        }
        TTerm::SoftmaxRA(a, axis) | TTerm::LogSoftmaxRA(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 || !ta.axes.contains(axis) {
                return None;
            }
            let s2 = require_dimensionless(&ta, &s1)?;
            Some((
                RTinfer {
                    dim: Vec::new(),
                    rank: ta.rank,
                    axes: ta.axes.clone(),
                    tag: None,
                },
                s2,
            ))
        }
        TTerm::ContractE(a, b, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank == 0 || tb.rank == 0 {
                return None;
            }
            let pa = find_axis(&ta.axes, axis)?;
            let pb = find_axis(&tb.axes, axis)?;
            let ra = without_axis(&ta, pa);
            let rb = without_axis(&tb, pb);
            let mut axes = ra.axes.clone();
            axes.extend(rb.axes.iter().cloned());
            Some((
                RTinfer {
                    dim: lmul(&ta.dim, &tb.dim),
                    rank: ra.rank + rb.rank,
                    axes,
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::MatmulE(a, b) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (tb, _) = infert_mirror(b, env, s)?;
            if ta.rank == 0 || tb.rank == 0 {
                return None;
            }
            let ra = without_axis(&ta, ta.rank - 1);
            let rb = without_axis(&tb, 0);
            let mut axes = ra.axes.clone();
            axes.extend(rb.axes.iter().cloned());
            Some((
                RTinfer {
                    dim: lmul(&ta.dim, &tb.dim),
                    rank: ra.rank + rb.rank,
                    axes,
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::GatherE(xv, idx, axis) => {
            let (tx, s1) = infert_mirror(xv, env, s)?;
            let (ti, _) = infert_mirror(idx, env, s)?;
            if tx.rank == 0 {
                return None;
            }
            let p = find_axis(&tx.axes, axis)?;
            let s2 = require_index_unit(&ti, &s1)?;
            Some((without_axis(&tx, p), s2))
        }
        TTerm::ArgmaxE(a, axis) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank == 0 {
                return None;
            }
            let p = find_axis(&ta.axes, axis)?;
            let r = without_axis(&ta, p);
            Some((
                RTinfer {
                    dim: lunit_atom("index"),
                    rank: r.rank,
                    axes: r.axes.clone(),
                    tag: Some("index".to_string()),
                },
                s1,
            ))
        }
        TTerm::SortDesc(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank != 1 {
                return None;
            }
            Some((ta, s1))
        }
        TTerm::EigvalshE(a) | TTerm::SvdvalsE(a) | TTerm::NormRows(a) | TTerm::NormCols(a)
        | TTerm::MeanAxis0(a) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank != 2 {
                return None;
            }
            Some((
                RTinfer {
                    dim: ta.dim.clone(),
                    rank: 1,
                    axes: vec![String::new()],
                    tag: ta.tag.clone(),
                },
                s1,
            ))
        }
        TTerm::VarAxis0(a, _) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            if ta.rank != 2 {
                return None;
            }
            Some((
                RTinfer {
                    dim: lmul(&ta.dim, &ta.dim),
                    rank: 1,
                    axes: vec![String::new()],
                    tag: None,
                },
                s1,
            ))
        }
        TTerm::WhereE(c, tv, fv) => {
            let (tc, s1) = infert_mirror(c, env, s)?;
            let (tt, _) = infert_mirror(tv, env, s)?;
            let (tf, _) = infert_mirror(fv, env, s)?;
            let cn = lsubst_normalize(&tc.dim, &s1);
            let cond_ok = tc.tag.as_deref() == Some("flag")
                || lequal(&cn, &lunit_atom("flag"))
                || lequal(&cn, &Vec::new())
                || !lvars(&cn).is_empty();
            if !cond_ok {
                return None;
            }
            let merged = tt.rank.max(tf.rank);
            let anchor = if tt.rank >= tf.rank { &tt } else { &tf };
            let subset_ok = tc.rank == 0 || tc.rank == merged || named_subset(&tc, anchor);
            if !subset_ok {
                return None;
            }
            if tt.rank == tf.rank && !axes_compat(&tt.axes, &tf.axes) {
                return None;
            }
            let ll = tv.is_literal_t();
            let rl = fv.is_literal_t();
            let s2 = unify_skip_lit(&tt, &tf, ll, rl, &s1)?;
            let base = lit_aware_result(&tt, &tf, ll, rl);
            let axes = if tt.rank >= tf.rank {
                tt.axes.clone()
            } else {
                tf.axes.clone()
            };
            Some((
                RTinfer {
                    dim: base.dim,
                    rank: merged,
                    axes,
                    tag: base.tag,
                },
                s2,
            ))
        }
        TTerm::RowSpanResidual(a, d, cutoff) => {
            let (ta, s1) = infert_mirror(a, env, s)?;
            let (td, _) = infert_mirror(d, env, s)?;
            let (tc, _) = infert_mirror(cutoff, env, s)?;
            if ta.rank != 2 || td.rank != 2 || tc.rank != 0 {
                return None;
            }
            let s2 = require_dimensionless(&tc, &s1)?;
            if !axes_compat(&ta.axes[1.min(ta.axes.len())..], &td.axes[1.min(td.axes.len())..]) {
                return None;
            }
            Some((td, s2))
        }
        TTerm::Letv(x, val, body) => {
            if renvu_lookup(env, x).is_some() {
                return None;
            }
            let (tv, s1) = infert_mirror(val, env, s)?;
            let mut inner = vec![(x.clone(), tv)];
            inner.extend(env.iter().cloned());
            infert_mirror(body, &inner, &s1)
        }
    }
}

// ============ 翻译：AST → TTerm ============

/// 翻译时的作用域：已绑定的值变量名（参数 + let）。
/// 轴内核的轴槽里，不在作用域内的 `Var` 按轴名解析（与检查 / 求值端同一规则）。
/// 翻译时的作用域：已绑定的值变量 + 其中静态标量的名字。
/// 轴内核的轴槽里，未绑定的 `Var` 按轴名解析（与检查 / 求值端同一规则）。
#[derive(Debug, Clone, Default)]
pub struct Scope {
    /// 已绑定的值变量名（参数 + let）。
    bound: BTreeSet<String>,
    /// 其中静态标量的名字（秩 0 参数与标量值 let）。
    scalars: BTreeSet<String>,
}

/// 静态标量判定（保守）：字面量、归约全体形、size / count 恒为标量；
/// 其余结构不知道就如实非标量。用于 `min`/`max` 二元形与 `clamp` 边界的
/// 标量口径——运行时拒绝非标量边界的 `min(x, y)`，翻译层必须同一条闸。
fn definitely_scalar(expr: &Expr, lib: &Library, scope: &Scope, params: &BTreeMap<String, usize>) -> bool {
    match expr {
        Expr::Number(..) => true,
        Expr::Var(name) => scope.scalars.contains(name),
        Expr::Neg(inner) => definitely_scalar(inner, lib, scope, params),
        Expr::Binary(_, l, r) => {
            definitely_scalar(l, lib, scope, params) && definitely_scalar(r, lib, scope, params)
        }
        Expr::Let(_, _, body) => definitely_scalar(body, lib, scope, params),
        Expr::Index(..) => false,
        Expr::Call(name, args) => match name.as_str() {
            "sum" | "mean" | "median" | "prod" | "size" | "count_zero" | "count_true"
            | "dot" | "norm" => args.len() == 1,
            "sqrt" | "abs" | "log" | "log1p" | "exp" | "sin" | "cos" => {
                args.len() == 1 && definitely_scalar(&args[0], lib, scope, params)
            }
            "min" | "max" | "clamp" => args
                .iter()
                .all(|arg| definitely_scalar(arg, lib, scope, params)),
            "pow" => {
                args.len() == 2 && definitely_scalar(&args[0], lib, scope, params)
            }
            other => {
                if crate::eval::BUILTINS.contains(&other) {
                    false
                } else {
                    lib.get(other)
                        .map(|compiled| compiled.formula.ret.rank == crate::Rank::Scalar)
                        .unwrap_or(false)
                }
            }
        },
    }
}

/// 轴槽解析：槽位是未绑定 `Var` → 轴名；否则按值翻译（内核会在类型层拒绝）。
fn axis_slot(expr: &Expr, scope: &Scope) -> Option<String> {
    if let Expr::Var(candidate) = expr {
        if !scope.bound.contains(candidate) {
            return Some(candidate.clone());
        }
    }
    None
}

/// 把 `.atlas` 表达式翻译成 `TTerm`（张量片段）。
pub fn translate_tensor(
    expr: &Expr,
    lib: &Library,
    depth: usize,
    scope: &mut Scope,
    params: &BTreeMap<String, usize>,
) -> Result<TTerm, Untranslatable> {
    if depth > 32 {
        return unsupported("公式调用展开超过 32 层");
    }
    match expr {
        Expr::Number(_, raw) => crate::exact::parse_number(raw)
            .map(TTerm::Lit)
            .map_err(|error| Untranslatable(format!("字面量 `{raw}` 无法精确解析：{error}"))),
        Expr::Var(name) => Ok(TTerm::Var(name.clone())),
        Expr::Neg(inner) => Ok(TTerm::Neg(Box::new(translate_tensor(
            inner, lib, depth, scope, params,
        )?))),
        Expr::Index(..) => unsupported("索引 / 切片暂无张量证书片段的镜像构造子"),
        Expr::Let(name, value, body) => {
            if scope.bound.contains(name) {
                return unsupported(format!(
                    "`let {name}` 遮蔽了外层同名名字；检查端同一口径拒绝"
                ));
            }
            let scalar_value = definitely_scalar(value, lib, scope, params);
            let v = translate_tensor(value, lib, depth, scope, params)?;
            scope.bound.insert(name.clone());
            if scalar_value {
                scope.scalars.insert(name.clone());
            }
            let b = translate_tensor(body, lib, depth, scope, params);
            scope.bound.remove(name);
            scope.scalars.remove(name);
            Ok(TTerm::Letv(name.clone(), Box::new(v), Box::new(b?)))
        }
        Expr::Binary(op, left, right) => {
            let a = translate_tensor(left, lib, depth, scope, params)?;
            let b = translate_tensor(right, lib, depth, scope, params)?;
            let boxed = |t: TTerm| Box::new(t);
            Ok(match op {
                BinOp::Add => TTerm::Add(boxed(a), boxed(b)),
                BinOp::Sub => TTerm::Sub(boxed(a), boxed(b)),
                BinOp::Mul => TTerm::Mul(boxed(a), boxed(b)),
                BinOp::Div => TTerm::Dviv(boxed(a), boxed(b)),
                BinOp::ElementMul => TTerm::Elemul(boxed(a), boxed(b)),
                BinOp::Lt => TTerm::Lt(boxed(a), boxed(b)),
                BinOp::Le => TTerm::Le(boxed(a), boxed(b)),
                BinOp::Gt => TTerm::Lt(boxed(b), boxed(a)),
                BinOp::Ge => TTerm::Le(boxed(b), boxed(a)),
                BinOp::Eq => TTerm::Eq(boxed(a), boxed(b)),
                BinOp::Ne => TTerm::Add(
                    boxed(TTerm::Lt(
                        Box::new(a.clone()),
                        Box::new(b.clone()),
                    )),
                    boxed(TTerm::Lt(boxed(b), boxed(a))),
                ),
            })
        }
        Expr::Call(name, args) => call_tterm(name, args, lib, depth, scope, params),
    }
}

fn call_tterm(
    name: &str,
    args: &[Expr],
    lib: &Library,
    depth: usize,
    scope: &mut Scope,
    params: &BTreeMap<String, usize>,
) -> Result<TTerm, Untranslatable> {
    let tr = |arg: &Expr, scope: &mut Scope| translate_tensor(arg, lib, depth, scope, params);
    let unary = |make: fn(Box<TTerm>) -> TTerm,
                 scope: &mut Scope|
     -> Result<TTerm, Untranslatable> {
        if args.len() != 1 {
            return unsupported(format!("`{name}` 需要 1 个参数，收到 {}", args.len()));
        }
        Ok(make(Box::new(tr(&args[0], scope)?)))
    };
    /// 归约核分派：1 参 = 全体，2 参且轴槽 = 按轴；值形第二参数如实拒绝。
    macro_rules! reduction {
        ($full:expr, $axis:expr) => {{
            if args.len() == 1 {
                let a = tr(&args[0], scope)?;
                $full(Box::new(a))
            } else if args.len() == 2 {
                match axis_slot(&args[1], scope) {
                    Some(axis) => {
                        let a = tr(&args[0], scope)?;
                        $axis(Box::new(a), axis)
                    }
                    None => {
                        return unsupported(format!(
                            "`{name}` 第 1 参数需要轴名（公式形状里绑定的名字），收到值表达式"
                        ))
                    }
                }
            } else {
                return unsupported(format!("`{name}` 需要 1–2 个参数，收到 {}", args.len()));
            }
        }};
    }
    match name {
        "sqrt" => unary(TTerm::SqrtE, scope),
        "abs" => unary(TTerm::AbsE, scope),
        "log" => {
            if args.len() != 1 {
                return unsupported("`log` 的双参数底数形式不在证书片段内");
            }
            unary(TTerm::LogE, scope)
        }
        "log1p" => unary(TTerm::Log1pE, scope),
        "exp" => unary(TTerm::ExpE, scope),
        "sin" => unary(TTerm::SinE, scope),
        "cos" => unary(TTerm::CosE, scope),
        "min" | "max" => {
            let full: fn(Box<TTerm>) -> TTerm = if name == "min" {
                TTerm::MinR
            } else {
                TTerm::MaxR
            };
            let axis_make: fn(Box<TTerm>, String) -> TTerm = if name == "min" {
                TTerm::MinRA
            } else {
                TTerm::MaxRA
            };
            let scalar_make: fn(Box<TTerm>, Box<TTerm>) -> TTerm = if name == "min" {
                TTerm::MinS
            } else {
                TTerm::MaxS
            };
            match args.len() {
                1 => {
                    let a = tr(&args[0], scope)?;
                    Ok(full(Box::new(a)))
                }
                2 => {
                    if let Some(axis) = axis_slot(&args[1], scope) {
                        let a = tr(&args[0], scope)?;
                        Ok(axis_make(Box::new(a), axis))
                    } else {
                        // 二元标量形：两侧都必须静态标量——运行时拒绝数组逐点 min，
                        // 翻译层同一口径，不靠 deval 的形状闸兜底。
                        if !definitely_scalar(&args[0], lib, scope, params)
                            || !definitely_scalar(&args[1], lib, scope, params)
                        {
                            return unsupported(format!(
                                "`{name}` 的二元形只接受标量操作数（数组逐点选择不存在）"
                            ));
                        }
                        let a = tr(&args[0], scope)?;
                        let b = tr(&args[1], scope)?;
                        Ok(scalar_make(Box::new(a), Box::new(b)))
                    }
                }
                got => unsupported(format!("`{name}` 元数不符：收到 {got} 个参数")),
            }
        }
        "clamp" => {
            if args.len() != 3 {
                return unsupported(format!("`clamp` 需要 3 个参数，收到 {}", args.len()));
            }
            // 边界标量口径：运行时拒绝数组边界，翻译层同一闸。
            if !definitely_scalar(&args[1], lib, scope, params)
                || !definitely_scalar(&args[2], lib, scope, params)
            {
                return unsupported("`clamp` 的边界必须静态标量（逐元素广播）");
            }
            let a = tr(&args[0], scope)?;
            let b = tr(&args[1], scope)?;
            let c = tr(&args[2], scope)?;
            Ok(TTerm::ClampE(Box::new(a), Box::new(b), Box::new(c)))
        }
        "pow" => {
            if args.len() != 2 {
                return unsupported(format!("`pow` 需要 2 个参数，收到 {}", args.len()));
            }
            let base = tr(&args[0], scope)?;
            let exponent = crate::check::literal_exact(&args[1]).ok_or_else(|| {
                Untranslatable("`pow` 的指数不是纯数字字面量，无法镜像为常数指数幂".to_string())
            })?;
            Ok(TTerm::Powr(Box::new(base), exponent))
        }
        "sum" => Ok(reduction!(TTerm::SumR, TTerm::SumRA)),
        "mean" => Ok(reduction!(TTerm::MeanR, TTerm::MeanRA)),
        "median" => Ok(reduction!(TTerm::MedianR, TTerm::MedianRA)),
        "prod" => Ok(reduction!(TTerm::ProdR, TTerm::ProdRA)),
        "count_zero" => Ok(reduction!(TTerm::CountZero, TTerm::CountZeroA)),
        "count_true" => Ok(reduction!(TTerm::CountTrue, TTerm::CountTrueA)),
        "norm" => Ok(reduction!(TTerm::NormR, TTerm::NormRA)),
        "softmax" => Ok(reduction!(TTerm::SoftmaxR, TTerm::SoftmaxRA)),
        "log_softmax" => Ok(reduction!(TTerm::LogSoftmaxR, TTerm::LogSoftmaxRA)),
        "size" => unary(TTerm::SizeE, scope),
        "dot" => {
            if args.len() != 2 {
                return unsupported(format!("`dot` 需要 2 个参数，收到 {}", args.len()));
            }
            let a = tr(&args[0], scope)?;
            let b = tr(&args[1], scope)?;
            Ok(TTerm::Dot(Box::new(a), Box::new(b)))
        }
        "contract" => {
            if args.len() != 3 {
                return unsupported(format!("`contract` 需要 3 个参数，收到 {}", args.len()));
            }
            match axis_slot(&args[2], scope) {
                Some(axis) => {
                    let a = tr(&args[0], scope)?;
                    let b = tr(&args[1], scope)?;
                    Ok(TTerm::ContractE(Box::new(a), Box::new(b), axis))
                }
                None => unsupported("`contract` 第 2 参数必须是两侧共享的轴名"),
            }
        }
        "matmul" => {
            if args.len() != 2 {
                return unsupported(format!("`matmul` 需要 2 个参数，收到 {}", args.len()));
            }
            let a = tr(&args[0], scope)?;
            let b = tr(&args[1], scope)?;
            Ok(TTerm::MatmulE(Box::new(a), Box::new(b)))
        }
        "gather" => {
            if args.len() != 3 {
                return unsupported(format!("`gather` 需要 3 个参数，收到 {}", args.len()));
            }
            match axis_slot(&args[2], scope) {
                Some(axis) => {
                    let a = tr(&args[0], scope)?;
                    let b = tr(&args[1], scope)?;
                    Ok(TTerm::GatherE(Box::new(a), Box::new(b), axis))
                }
                None => unsupported("`gather` 第 2 参数必须是轴名"),
            }
        }
        "argmax" => {
            if args.len() != 2 {
                return unsupported(format!("`argmax` 需要 2 个参数，收到 {}", args.len()));
            }
            match axis_slot(&args[1], scope) {
                Some(axis) => {
                    let a = tr(&args[0], scope)?;
                    Ok(TTerm::ArgmaxE(Box::new(a), axis))
                }
                None => unsupported("`argmax` 第 1 参数必须是轴名"),
            }
        }
        "sort_desc" => unary(TTerm::SortDesc, scope),
        "eigvalsh" => unary(TTerm::EigvalshE, scope),
        "svdvals" => unary(TTerm::SvdvalsE, scope),
        "norm_rows" => unary(TTerm::NormRows, scope),
        "norm_cols" => unary(TTerm::NormCols, scope),
        "mean_axis0" => unary(TTerm::MeanAxis0, scope),
        "var_axis0" => {
            if args.len() != 2 {
                return unsupported(format!("`var_axis0` 需要 2 个参数，收到 {}", args.len()));
            }
            let ddof = crate::check::literal_exact(&args[1]).ok_or_else(|| {
                Untranslatable("`var_axis0` 的 ddof 不是纯数字字面量".to_string())
            })?;
            let a = tr(&args[0], scope)?;
            Ok(TTerm::VarAxis0(Box::new(a), ddof))
        }
        "where" => {
            if args.len() != 3 {
                return unsupported(format!("`where` 需要 3 个参数，收到 {}", args.len()));
            }
            let c = tr(&args[0], scope)?;
            let a = tr(&args[1], scope)?;
            let b = tr(&args[2], scope)?;
            Ok(TTerm::WhereE(Box::new(c), Box::new(a), Box::new(b)))
        }
        "row_span_residual" => {
            if args.len() != 3 {
                return unsupported(format!(
                    "`row_span_residual` 需要 3 个参数，收到 {}",
                    args.len()
                ));
            }
            let a = tr(&args[0], scope)?;
            let b = tr(&args[1], scope)?;
            let c = tr(&args[2], scope)?;
            Ok(TTerm::RowSpanResidual(
                Box::new(a),
                Box::new(b),
                Box::new(c),
            ))
        }
        other if crate::eval::BUILTINS.contains(&other) => {
            unsupported(format!("`{other}` 不在张量证书片段的镜像范围内"))
        }
        other => {
            let compiled = lib.get(other).ok_or_else(|| {
                Untranslatable(format!("调用了未定义的公式或原语 `{other}`"))
            })?;
            if compiled.formula.params.len() != args.len() {
                return unsupported(format!(
                    "公式 `{other}` 元数不符：需要 {}，收到 {}",
                    compiled.formula.params.len(),
                    args.len()
                ));
            }
            // 内联：被调公式体在**它自己的**形参作用域内翻译（轴判定只认它的形参）。
            let mut callee_scope = Scope::default();
            for param in &compiled.formula.params {
                callee_scope.bound.insert(param.name.clone());
                if param.ty.rank.arity() == 0 {
                    callee_scope.scalars.insert(param.name.clone());
                }
            }
            let callee_params: BTreeMap<String, usize> = compiled
                .formula
                .params
                .iter()
                .map(|param| (param.name.clone(), param.ty.rank.arity()))
                .collect();
            let mut term = translate_tensor(
                &compiled.formula.body,
                lib,
                depth + 1,
                &mut callee_scope,
                &callee_params,
            )?;
            for (param, arg) in compiled.formula.params.iter().zip(args.iter()).rev() {
                let value = tr(arg, scope)?;
                term = TTerm::Letv(param.name.clone(), Box::new(value), Box::new(term));
            }
            Ok(term)
        }
    }
}

/// 完成张量翻译管线：内联 + β 归约；返回的项不再含 let。
pub fn translate_tensor_closed(
    expr: &Expr,
    lib: &Library,
    params: &BTreeMap<String, usize>,
) -> Result<TTerm, Untranslatable> {
    let mut scope = Scope::default();
    for (name, arity) in params {
        scope.bound.insert(name.clone());
        if *arity == 0 {
            scope.scalars.insert(name.clone());
        }
    }
    Ok(translate_tensor(expr, lib, 0, &mut scope, params)?.beta_reduce())
}

// ============ Lean 文本发射 ============

/// `TTerm` 到 Lean `TExpr` 项文本。
pub fn tterm_text(term: &TTerm) -> String {
    let bb = |inner: &TTerm| tterm_text(inner);
    match term {
        TTerm::Lit(q) => format!("(.lit {})", q_text(q)),
        TTerm::Var(name) => format!("(.var \"{name}\")"),
        TTerm::Neg(a) => format!("(.neg {})", bb(a)),
        TTerm::Add(a, b) => format!("(.add {} {})", bb(a), bb(b)),
        TTerm::Sub(a, b) => format!("(.sub {} {})", bb(a), bb(b)),
        TTerm::Mul(a, b) => format!("(.mul {} {})", bb(a), bb(b)),
        TTerm::Dviv(a, b) => format!("(.dviv {} {})", bb(a), bb(b)),
        TTerm::Elemul(a, b) => format!("(.elemul {} {})", bb(a), bb(b)),
        TTerm::Lt(a, b) => format!("(.lt {} {})", bb(a), bb(b)),
        TTerm::Le(a, b) => format!("(.le {} {})", bb(a), bb(b)),
        TTerm::Eq(a, b) => format!("(.eq {} {})", bb(a), bb(b)),
        TTerm::SqrtE(a) => format!("(.sqrtE {})", bb(a)),
        TTerm::AbsE(a) => format!("(.absE {})", bb(a)),
        TTerm::MinS(a, b) => format!("(.minS {} {})", bb(a), bb(b)),
        TTerm::MaxS(a, b) => format!("(.maxS {} {})", bb(a), bb(b)),
        TTerm::MinR(a) => format!("(.minR {})", bb(a)),
        TTerm::MaxR(a) => format!("(.maxR {})", bb(a)),
        TTerm::MinRA(a, ax) => format!("(.minRA {} \"{ax}\")", bb(a)),
        TTerm::MaxRA(a, ax) => format!("(.maxRA {} \"{ax}\")", bb(a)),
        TTerm::ClampE(a, b, c) => format!("(.clampE {} {} {})", bb(a), bb(b), bb(c)),
        TTerm::LogE(a) => format!("(.logE {})", bb(a)),
        TTerm::Log1pE(a) => format!("(.log1pE {})", bb(a)),
        TTerm::ExpE(a) => format!("(.expE {})", bb(a)),
        TTerm::SinE(a) => format!("(.sinE {})", bb(a)),
        TTerm::CosE(a) => format!("(.cosE {})", bb(a)),
        TTerm::Powr(a, e) => format!("(.powr {} {})", bb(a), q_text(e)),
        TTerm::SumR(a) => format!("(.sumR {})", bb(a)),
        TTerm::SumRA(a, ax) => format!("(.sumRA {} \"{ax}\")", bb(a)),
        TTerm::MeanR(a) => format!("(.meanR {})", bb(a)),
        TTerm::MeanRA(a, ax) => format!("(.meanRA {} \"{ax}\")", bb(a)),
        TTerm::MedianR(a) => format!("(.medianR {})", bb(a)),
        TTerm::MedianRA(a, ax) => format!("(.medianRA {} \"{ax}\")", bb(a)),
        TTerm::ProdR(a) => format!("(.prodR {})", bb(a)),
        TTerm::ProdRA(a, ax) => format!("(.prodRA {} \"{ax}\")", bb(a)),
        TTerm::CountZero(a) => format!("(.countZero {})", bb(a)),
        TTerm::CountTrue(a) => format!("(.countTrue {})", bb(a)),
        TTerm::CountZeroA(a, ax) => format!("(.countZeroA {} \"{ax}\")", bb(a)),
        TTerm::CountTrueA(a, ax) => format!("(.countTrueA {} \"{ax}\")", bb(a)),
        TTerm::SizeE(a) => format!("(.sizeE {})", bb(a)),
        TTerm::Dot(a, b) => format!("(.dot {} {})", bb(a), bb(b)),
        TTerm::NormR(a) => format!("(.normR {})", bb(a)),
        TTerm::NormRA(a, ax) => format!("(.normRA {} \"{ax}\")", bb(a)),
        TTerm::SoftmaxR(a) => format!("(.softmaxR {})", bb(a)),
        TTerm::SoftmaxRA(a, ax) => format!("(.softmaxRA {} \"{ax}\")", bb(a)),
        TTerm::LogSoftmaxR(a) => format!("(.logSoftmaxR {})", bb(a)),
        TTerm::LogSoftmaxRA(a, ax) => format!("(.logSoftmaxRA {} \"{ax}\")", bb(a)),
        TTerm::ContractE(a, b, ax) => format!("(.contractE {} {} \"{ax}\")", bb(a), bb(b)),
        TTerm::MatmulE(a, b) => format!("(.matmulE {} {})", bb(a), bb(b)),
        TTerm::GatherE(a, b, ax) => format!("(.gatherE {} {} \"{ax}\")", bb(a), bb(b)),
        TTerm::ArgmaxE(a, ax) => format!("(.argmaxE {} \"{ax}\")", bb(a)),
        TTerm::SortDesc(a) => format!("(.sortDesc {})", bb(a)),
        TTerm::EigvalshE(a) => format!("(.eigvalshE {})", bb(a)),
        TTerm::SvdvalsE(a) => format!("(.svdvalsE {})", bb(a)),
        TTerm::NormRows(a) => format!("(.normRows {})", bb(a)),
        TTerm::NormCols(a) => format!("(.normCols {})", bb(a)),
        TTerm::MeanAxis0(a) => format!("(.meanAxis0 {})", bb(a)),
        TTerm::VarAxis0(a, d) => format!("(.varAxis0 {} {})", bb(a), q_text(d)),
        TTerm::WhereE(a, b, c) => format!("(.whereE {} {} {})", bb(a), bb(b), bb(c)),
        TTerm::RowSpanResidual(a, b, c) => {
            format!("(.rowSpanResidual {} {} {})", bb(a), bb(b), bb(c))
        }
        TTerm::Letv(x, val, body) => {
            format!("(.letv \"{x}\" {} {})", bb(val), bb(body))
        }
    }
}

fn string_list_text(items: &[String]) -> String {
    let inner: Vec<String> = items.iter().map(|item| format!("\"{item}\"")).collect();
    format!("[{}]", inner.join(", "))
}

fn nat_list_text(items: &[usize]) -> String {
    let inner: Vec<String> = items.iter().map(|item| item.to_string()).collect();
    format!("[{}]", inner.join(", "))
}

fn q_list_text(items: &[BigRational]) -> String {
    let inner: Vec<String> = items.iter().map(q_text).collect();
    format!("[{}]", inner.join(", "))
}

/// `RTVal` 到 Lean `TVal` 字面量文本。
pub fn rtval_text(value: &RTVal) -> String {
    format!(
        "⟨{}, {}, {}⟩",
        nat_list_text(&value.lens),
        string_list_text(&value.names),
        q_list_text(&value.data)
    )
}

/// `Tinfer` 元组期望文本：`(规范维度, 秩, 轴, 标签)`。
pub fn tinfer_expectation_text(t: &RTinfer) -> String {
    let tag = match &t.tag {
        Some(tag) => format!("some \"{tag}\""),
        None => "none".to_string(),
    };
    format!(
        "({}, {}, {}, {})",
        lnormalize_text(&lnormalize(&t.dim)),
        t.rank,
        string_list_text(&t.axes),
        tag
    )
}

// ============ 证书分析：类型环境、证人搜索 ============

/// 张量证书的一个采样点：参数赋值与精确求值结果。
pub struct TensorPoint {
    /// 参数名到张量赋值。
    pub assignments: Vec<(String, RTVal)>,
    /// 精确求得的值。
    pub value: RTVal,
}

/// 张量公式级证书分析结果。
pub struct TensorCert {
    /// 公式名。
    pub name: String,
    /// 翻译后的项（β 归约完成，无 let）。
    pub term: TTerm,
    /// 参数名序。
    pub params: Vec<String>,
    /// 类型环境条目（参数名, 推理值）；缺声明时为空表。
    pub env_entries: Vec<(String, RTinfer)>,
    /// 类型证书的判等期望文本（`(规范维度, 秩, 轴, 标签)`）；推理失败为 None。
    pub expectation: Option<String>,
    /// 多点精确求值（可能为空——超越运算是常态）。
    pub points: Vec<TensorPoint>,
    /// 如实记录的缺口与跳过原因。
    pub notes: Vec<String>,
}

/// 参数角色：从项结构里识别出的填充约束。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Role {
    /// gather 的索引载荷：非负整数、在界内。
    Index,
    /// eigvalsh / svdvals 的输入：对角矩阵才有精确值。
    Spectral,
}

/// 结构扫描：`gatherE` 第二子项的裸变量是索引角色；`eigvalshE` / `svdvalsE`
/// 的裸变量输入是谱角色。内联 + β 归约后只剩结构事实，扫不到就如实没有。
fn scan_roles(term: &TTerm, roles: &mut BTreeMap<String, Role>) {
    match term {
        TTerm::GatherE(_, idx, _) => {
            if let TTerm::Var(name) = idx.as_ref() {
                roles.insert(name.clone(), Role::Index);
            }
        }
        TTerm::EigvalshE(a) | TTerm::SvdvalsE(a) => {
            if let TTerm::Var(name) = a.as_ref() {
                roles.insert(name.clone(), Role::Spectral);
            }
        }
        _ => {}
    }
    term.each_child(|child| scan_roles(child, roles));
}

/// 标量赋值集：与标量证人同一族（全 1 对角 + 两组轮换），按配置选取。
fn scalar_set(kind: usize, count: usize) -> Vec<BigRational> {
    let cycle_a = [rat(1, 2), rat(3, 2), rat(2, 1), rat(3, 4)];
    let cycle_b = [rat(1, 4), rat(5, 4), rat(3, 1), rat(1, 2)];
    match kind {
        1 => (0..count).map(|i| cycle_a[i % 4].clone()).collect(),
        2 => (0..count).map(|i| cycle_b[(i + 1) % 4].clone()).collect(),
        _ => (0..count).map(|_| rone()).collect(),
    }
}

/// 张量填充族。
#[derive(Debug, Clone, Copy, PartialEq)]
enum Fill {
    /// 全零。
    Zeros,
    /// 常数 1/2（softmax 切片均匀 ⇒ 精确）。
    ConstHalf,
    /// 常数 1。
    ConstOne,
    /// 循环 [3/5, 4/5]（切片平方和为完全平方 ⇒ 范数精确）。
    Pythag,
}

fn fill_tensor(
    lens: &[usize],
    names: &[String],
    fill: Fill,
    role: Option<Role>,
    axis_len: usize,
) -> RTVal {
    let total = shape_total(lens);
    let cyclic = |values: &[BigRational]| -> Vec<BigRational> {
        (0..total).map(|i| values[i % values.len()].clone()).collect()
    };
    let data = match role {
        Some(Role::Index) => {
            // 索引必须非负整数且在界内：len 1 时只有 0 合法。
            if axis_len <= 1 {
                vec![rzero(); total]
            } else {
                cyclic(&[rzero(), rone()])
            }
        }
        Some(Role::Spectral) => {
            // 对角矩阵：对角元循环 [2, 3]，其余零。
            if lens.len() == 2 {
                let n = lens[1];
                let diag = [rat(2, 1), rat(3, 1)];
                (0..total)
                    .map(|i| {
                        if n > 0 && i / n == i % n {
                            diag[(i / n) % 2].clone()
                        } else {
                            rzero()
                        }
                    })
                    .collect()
            } else {
                cyclic(&[rat(1, 2)])
            }
        }
        None => match fill {
            Fill::Zeros => vec![rzero(); total],
            Fill::ConstHalf => vec![rat(1, 2); total],
            Fill::ConstOne => vec![rone(); total],
            Fill::Pythag => cyclic(&[rat(3, 5), rat(4, 5)]),
        },
    };
    RTVal {
        lens: lens.to_vec(),
        names: names.to_vec(),
        data,
    }
}

/// 证人配置：统一轴长 × 填充 × 标量集。统一轴长自动满足共享命名轴的长度合同；
/// 多个配置构成证据阶梯（len 1 退化但合法，len 2/4 更强）。
fn tensor_configs() -> Vec<(usize, Fill, usize)> {
    vec![
        (1, Fill::Zeros, 0),
        (2, Fill::ConstHalf, 1),
        (2, Fill::ConstOne, 0),
        (2, Fill::Zeros, 0),
        (4, Fill::ConstHalf, 2),
        (2, Fill::Pythag, 1),
    ]
}

/// 张量证人搜索：按配置逐个精确求值，成功即收录，最多 3 个。
fn tensor_sample_points(
    compiled: &Compiled,
    term: &TTerm,
    roles: &BTreeMap<String, Role>,
) -> Vec<TensorPoint> {
    let params = &compiled.formula.params;
    let scalar_positions: Vec<usize> = params
        .iter()
        .enumerate()
        .filter(|(_, p)| p.ty.rank.arity() == 0)
        .map(|(i, _)| i)
        .collect();
    let mut out: Vec<TensorPoint> = Vec::new();
    for (axis_len, fill, scalar_kind) in tensor_configs() {
        let scalars = scalar_set(scalar_kind, scalar_positions.len());
        let mut env: RTEnv = Vec::new();
        let mut assignments: Vec<(String, RTVal)> = Vec::new();
        let mut scalar_iter = scalars.iter();
        for param in params {
            let value = if param.ty.rank.arity() == 0 {
                // 标量索引角色（gather 的秩 0 位置参数）必须是非负整数，
                // 轮换的分数证人会让 deval 的分母闸如实失败——按角色给整数。
                if roles.get(&param.name).copied() == Some(Role::Index) {
                    let _ = scalar_iter.next();
                    RTVal::scalar(rzero())
                } else {
                    RTVal::scalar(scalar_iter.next().cloned().unwrap_or_else(rone))
                }
            } else {
                let lens = vec![axis_len; param.ty.rank.arity()];
                fill_tensor(
                    &lens,
                    &param.ty.axes,
                    fill,
                    roles.get(&param.name).copied(),
                    axis_len,
                )
            };
            env.push((param.name.clone(), value.clone()));
            assignments.push((param.name.clone(), value));
        }
        if let Some(value) = devalt_mirror(term, &env) {
            let point = TensorPoint { assignments, value };
            if !out.iter().any(|existing: &TensorPoint| {
                existing.assignments == point.assignments
            }) {
                out.push(point);
            }
        }
        if out.len() >= 3 {
            break;
        }
    }
    out
}

/// 分析一条张量公式：翻译、类型环境、类型期望、多点求值。不可翻译返回原因。
pub fn analyze_tensor(compiled: &Compiled, lib: &Library) -> Result<TensorCert, Untranslatable> {
    let params_map: BTreeMap<String, usize> = compiled
        .formula
        .params
        .iter()
        .map(|param| (param.name.clone(), param.ty.rank.arity()))
        .collect();
    let term = translate_tensor_closed(&compiled.formula.body, lib, &params_map)?;
    let free = term.free_vars();
    let param_names: Vec<String> = compiled
        .formula
        .params
        .iter()
        .map(|param| param.name.clone())
        .collect();
    for var in &free {
        if !param_names.contains(var) {
            return unsupported(format!("自由变量 `{var}` 不在形参内（库外依赖）"));
        }
    }
    let mut notes = Vec::new();

    // 类型环境：逐形参的声明维度 + 秩 + 命名轴（标签恒 none——
    // 标签是内核运算产物，参数声明不携带）。
    let mut env_entries: Vec<(String, RTinfer)> = Vec::new();
    let mut env_ok = true;
    for param in &compiled.formula.params {
        if param.ty.is_undeclared() {
            env_ok = false;
            notes.push(format!("参数 `{}` 缺单位声明，类型证书跳过", param.name));
            break;
        }
        match base_unit_expr(&param.ty.base) {
            Some(expr) => {
                let lu: LUExpr = expr
                    .factors()
                    .iter()
                    .map(|(k, e)| (k.clone(), e.clone()))
                    .collect();
                env_entries.push((
                    param.name.clone(),
                    RTinfer {
                        dim: lu,
                        rank: param.ty.rank.arity(),
                        axes: param.ty.axes.clone(),
                        tag: None,
                    },
                ));
            }
            None => {
                env_ok = false;
                notes.push(format!("参数 `{}` 的单位无法镜像，类型证书跳过", param.name));
                break;
            }
        }
    }
    if !env_ok {
        env_entries = Vec::new();
    }

    // 类型期望：内联后项的 inferT 结果（维度规范形 + 秩 + 轴 + 标签）。
    let expectation = if env_entries.is_empty() {
        None
    } else {
        let env: RTEnvU = env_entries.clone();
        match infert_mirror(&term, &env, &Vec::new()) {
            Some((t, _)) => Some(tinfer_expectation_text(&t)),
            None => {
                notes.push(
                    "内联后项的张量类型推理失败（内联暴露的组合缺口），类型证书跳过".to_string(),
                );
                None
            }
        }
    };

    let mut roles = BTreeMap::new();
    scan_roles(&term, &mut roles);
    let points = tensor_sample_points(compiled, &term, &roles);
    if points.is_empty() {
        notes.push(
            "全部证人配置上都不可以精确求值（超越运算 / 非对角谱 / 非均匀 softmax 是常态）；\
             deval 段缺席"
                .to_string(),
        );
    }

    Ok(TensorCert {
        name: compiled.formula.name.clone(),
        term,
        params: param_names,
        env_entries,
        expectation,
        points,
        notes,
    })
}

// ============ 环境文本发射 ============

/// 类型环境文本：`fun x => if x = "p" then some ⟨…⟩ else … none`（与标量同一形态）。
pub fn tenv_u_text(entries: &[(String, RTinfer)]) -> String {
    let mut text = "fun x => ".to_string();
    for (name, entry) in entries {
        let dim = lnormalize_text(&lnormalize(&entry.dim));
        text.push_str(&format!(
            "if x = \"{name}\" then some ⟨{dim}, {}, {}, none⟩ else ",
            entry.rank,
            string_list_text(&entry.axes)
        ));
    }
    text.push_str("none");
    text
}

/// 采样点的 devalT 环境文本：关联表字面量（前遮蔽语义）。
pub fn tenv_list_text(point: &TensorPoint) -> String {
    let entries: Vec<String> = point
        .assignments
        .iter()
        .map(|(name, value)| format!("(\"{name}\", {})", rtval_text(value)))
        .collect();
    format!("[{}]", entries.join(", "))
}
