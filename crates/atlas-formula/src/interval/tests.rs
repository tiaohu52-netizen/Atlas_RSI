use super::*;
use crate::Library;
use std::collections::BTreeMap;

/// 测试用精确闭区间（不需要 1-ulp 外扩，只为验证「逐 AST 节点推导」的机制）。
#[derive(Debug, Clone, Copy, PartialEq)]
struct TI {
    lo: f64,
    hi: f64,
}

impl IntervalAlgebra for TI {
    fn point(value: f64) -> Self {
        Self {
            lo: value,
            hi: value,
        }
    }
    fn add(&self, other: &Self) -> Self {
        Self {
            lo: self.lo + other.lo,
            hi: self.hi + other.hi,
        }
    }
    fn sub(&self, other: &Self) -> Self {
        Self {
            lo: self.lo - other.hi,
            hi: self.hi - other.lo,
        }
    }
    fn mul(&self, other: &Self) -> Self {
        let p = [
            self.lo * other.lo,
            self.lo * other.hi,
            self.hi * other.lo,
            self.hi * other.hi,
        ];
        Self {
            lo: p.iter().copied().fold(f64::INFINITY, f64::min),
            hi: p.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        }
    }
    fn mul_div(&self, other: &Self) -> Self {
        let inv = Self {
            lo: 1.0 / other.hi,
            hi: 1.0 / other.lo,
        };
        self.mul(&inv)
    }
    fn neg(&self) -> Self {
        Self {
            lo: -self.hi,
            hi: -self.lo,
        }
    }
    fn sqrt(&self) -> Option<Self> {
        if self.lo < 0.0 {
            None
        } else {
            Some(Self {
                lo: self.lo.sqrt(),
                hi: self.hi.sqrt(),
            })
        }
    }
    fn exp(&self) -> Self {
        Self {
            lo: self.lo.exp(),
            hi: self.hi.exp(),
        }
    }
    fn log(&self) -> Option<Self> {
        if self.lo <= 0.0 {
            None
        } else {
            Some(Self {
                lo: self.lo.ln(),
                hi: self.hi.ln(),
            })
        }
    }
    fn abs(&self) -> Self {
        if self.contains_zero() {
            Self {
                lo: 0.0,
                hi: self.lo.abs().max(self.hi.abs()),
            }
        } else {
            Self {
                lo: self.lo.abs().min(self.hi.abs()),
                hi: self.lo.abs().max(self.hi.abs()),
            }
        }
    }
    fn pow_const(&self, k: f64) -> Self {
        Self {
            lo: self.lo.powf(k),
            hi: self.hi.powf(k),
        }
    }
    fn inf(&self, other: &Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.min(other.hi),
        }
    }
    fn sup(&self, other: &Self) -> Self {
        Self {
            lo: self.lo.max(other.lo),
            hi: self.hi.max(other.hi),
        }
    }
    fn is_empty(&self) -> bool {
        self.lo > self.hi
    }
    fn is_point(&self) -> bool {
        self.lo == self.hi
    }
    fn contains_zero(&self) -> bool {
        self.lo <= 0.0 && self.hi >= 0.0
    }
    fn lower(&self) -> Option<f64> {
        Some(self.lo)
    }
    fn upper(&self) -> Option<f64> {
        Some(self.hi)
    }
}

fn env(pairs: &[(&'static str, (f64, f64))]) -> BTreeMap<&'static str, TI> {
    pairs
        .iter()
        .map(|(name, (lo, hi))| (*name, TI { lo: *lo, hi: *hi }))
        .collect()
}

/// 只在测试源里定义一条新公式：区间与反演全部可用，零 Rust 改动（阶段 2 验收 #2）。
#[test]
fn fresh_formula_intervals_work_without_touching_rust() {
    let source = "formula scale3(x: scalar) -> scalar = 4 * x + 1";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    // 正向区间：x∈[1,2] ⇒ 4x+1∈[5,9]。
    let ast = &lib.get("scale3").unwrap().formula.body;
    let out = eval(ast, &env(&[("x", (1.0, 2.0))]), &lib).unwrap();
    assert_eq!((out.lo, out.hi), (5.0, 9.0));
    // 反演：结果 ∈[5,9] ⇒ x∈[1,2]。
    let back = solve_var(ast, "x", TI { lo: 5.0, hi: 9.0 }, &env(&[]), &lib).unwrap();
    assert!((back.lo - 1.0).abs() < 1e-9 && (back.hi - 2.0).abs() < 1e-9);
}

/// 非线性、非仿射：区间仍保守覆盖；反演对不可分离的形态返回 None（不猜）。
#[test]
fn square_interval_is_sound_and_inversion_declines_when_ambiguous() {
    let source = "formula sq(x: scalar) -> scalar = x * x";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("sq").unwrap().formula.body;
    let out = eval(ast, &env(&[("x", (-1.0, 2.0))]), &lib).unwrap();
    assert!(out.lo <= -0.0 && out.hi >= 4.0, "x² over [-1,2] must cover [0,4]: {out:?}");
    // x*x 两侧都含 x，单约束反演不分离它（无仿射/单调快速通道）→ None：不猜。
    // （真正的单调 bisection 会把 [4,9] 收成 [2,3]；这条快速通道不在本阶段的保守反演里。）
    let back = solve_var(ast, "x", TI { lo: 4.0, hi: 9.0 }, &env(&[]), &lib);
    assert!(back.is_none(), "非可分离形态应拒绝反演而不是猜一个值");
}

/// 商的反演逐分支：x / y，已知 y 反推 x，已知 x 反推 y（target 跨 0 时不收缩）。
#[test]
fn quotient_inverts_both_sides_soundly() {
    let source = "formula q(x: scalar, y: scalar) -> scalar = x / y";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("q").unwrap().formula.body;
    // x = target * y：target∈[2,4]，y∈[3,3] ⇒ x∈[6,12]。
    let on_x = solve_var(ast, "x", TI { lo: 2.0, hi: 4.0 }, &env(&[("y", (3.0, 3.0))]), &lib)
        .unwrap();
    assert!((on_x.lo - 6.0).abs() < 1e-9 && (on_x.hi - 12.0).abs() < 1e-9);
    // y = x / target，target 跨 0 → 没有有限反演，返回 None（不猜）。
    let across_zero = solve_var(ast, "y", TI { lo: -1.0, hi: 1.0 }, &env(&[("x", (6.0, 6.0))]), &lib);
    assert!(across_zero.is_none());
}

/// 没有可靠区间规则的原语：点名缺什么，绝不放宽成无界。
#[test]
fn reductions_report_what_is_missing() {
    let source = "formula s(x: scalar[]) -> scalar = sum(x)";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("s").unwrap().formula.body;
    let err = eval(ast, &env(&[("x", (1.0, 2.0))]), &lib).unwrap_err();
    assert!(matches!(err, NotAnalyzable::Kernel(_)), "应点名缺的核：{err:?}");
}

/// 除法分母跨 0 的正向求值不猜符号。
#[test]
fn forward_division_across_zero_is_not_analyzable() {
    let source = "formula d(x: scalar, y: scalar) -> scalar = x / y";
    let lib = Library::from_sources(&[source]).expect("测试公式应编译");
    let ast = &lib.get("d").unwrap().formula.body;
    let err = eval(ast, &env(&[("x", (1.0, 1.0)), ("y", (-1.0, 1.0))]), &lib).unwrap_err();
    assert!(matches!(err, NotAnalyzable::Unsupported(_)), "{err:?}");
}
