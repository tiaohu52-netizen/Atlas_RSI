//! 保守闭区间：把 `atlas-formula` 的区间语义接到本组件上。
//!
//! 这里**不实现第二套算术**：[`Bound`] 只是 [`atlas_formula::interval::IntervalAlgebra`]
//! 的一个实现（1-ulp 外扩、空区间、逐端点 hull），区间规则本体仍然住在
//! `atlas-formula` 的 AST 走查里。

use atlas_formula::interval::IntervalAlgebra;

/// 下一个更大的 f64（1 ulp 外扩）；`inf` / `NaN` 原样返回。
///
/// 不用 `f64::next_up`：那是未稳定特性，本工作区锁在 rust-version 1.75。
fn up(value: f64) -> f64 {
    if value.is_nan() || value == f64::INFINITY {
        return value;
    }
    if value == 0.0 {
        return f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

/// 下一个更小的 f64。
fn down(value: f64) -> f64 {
    if value.is_nan() || value == f64::NEG_INFINITY {
        return value;
    }
    if value == 0.0 {
        return -f64::from_bits(1);
    }
    let bits = value.to_bits();
    if value > 0.0 {
        f64::from_bits(bits - 1)
    } else {
        f64::from_bits(bits + 1)
    }
}

/// 一个保守闭区间。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bound {
    /// 下界。
    pub low: f64,
    /// 上界。
    pub high: f64,
    /// 是否为空区间（`low > high` 的空标记；空区间不静默塌成点）。
    pub empty: bool,
}

impl Bound {
    /// 构造并外扩一个 ulp。
    ///
    /// 只用于**计算得出**的端点（区间算术的结果有舍入，可能溢出真实范围）；
    /// 调用方直接声明的界走 [`Bound::declared`]——声明本身就是主张，外扩会
    /// 伪造一个比声明更松的界（如 [0, 0.01] 被外扩成 [-5e-324, 0.0100…002]）。
    pub fn new(low: f64, high: f64) -> Self {
        if low > high {
            Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            }
        } else {
            Self {
                low: down(low),
                high: up(high),
                empty: false,
            }
        }
    }

    /// 调用方**直接声明**的闭区间：端点逐字采纳，不做 ulp 外扩。
    ///
    /// 声明的界是事实主张不是计算结果——没有任何算术发生，就没有需要外扩的
    /// 舍入余量；把 [0, 0.01] 外扩成 (-5e-324, 0.0100…002) 是伪造边界。
    pub fn declared(low: f64, high: f64) -> Self {
        if low > high {
            Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            }
        } else {
            Self {
                low,
                high,
                empty: false,
            }
        }
    }

    /// 是否为单点区间（空区间不是点）。
    pub fn is_point(&self) -> bool {
        !self.empty && self.low == self.high
    }

    /// 有序端点的最小/最大 hull。
    fn hull(points: [f64; 4]) -> Self {
        let low = points.iter().fold(f64::INFINITY, |acc, value| acc.min(*value));
        let high = points.iter().fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
        Self::new(low, high)
    }
}

impl IntervalAlgebra for Bound {
    fn point(value: f64) -> Self {
        Self {
            low: value,
            high: value,
            empty: false,
        }
    }

    fn add(&self, other: &Self) -> Self {
        if self.empty || other.empty {
            return Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            };
        }
        Self::new(self.low + other.low, self.high + other.high)
    }

    fn sub(&self, other: &Self) -> Self {
        if self.empty || other.empty {
            return Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            };
        }
        Self::new(self.low - other.high, self.high - other.low)
    }

    fn mul(&self, other: &Self) -> Self {
        if self.empty || other.empty {
            return Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            };
        }
        Self::hull([
            self.low * other.low,
            self.low * other.high,
            self.high * other.low,
            self.high * other.high,
        ])
    }

    fn mul_div(&self, other: &Self) -> Self {
        if self.empty || other.empty || other.contains_zero() {
            return Self {
                low: 0.0,
                high: 0.0,
                empty: true,
            };
        }
        let reciprocal = Self::new(1.0 / other.high, 1.0 / other.low);
        self.mul(&reciprocal)
    }

    fn neg(&self) -> Self {
        Self {
            low: -self.high,
            high: -self.low,
            empty: self.empty,
        }
    }

    fn sqrt(&self) -> Option<Self> {
        if self.empty || self.high < 0.0 {
            return None;
        }
        Some(Self::new(self.low.max(0.0).sqrt(), self.high.sqrt()))
    }

    fn exp(&self) -> Self {
        Self::new(self.low.exp(), self.high.exp())
    }

    fn log(&self) -> Option<Self> {
        if self.empty || self.high <= 0.0 {
            return None;
        }
        Some(Self::new(self.low.max(f64::MIN).ln(), self.high.ln()))
    }

    fn abs(&self) -> Self {
        if self.empty {
            return *self;
        }
        let high = self.low.abs().max(self.high.abs());
        let low = if self.contains_zero() {
            0.0
        } else {
            self.low.abs().min(self.high.abs())
        };
        Self::new(low, high)
    }

    fn pow_const(&self, k: f64) -> Self {
        if self.empty {
            return *self;
        }
        let mapped = |value: f64| value.powf(k);
        let points = [mapped(self.low), mapped(self.high)];
        let low = points.iter().fold(f64::INFINITY, |acc, value| acc.min(*value));
        let high = points.iter().fold(f64::NEG_INFINITY, |acc, value| acc.max(*value));
        Self::new(low, high)
    }

    fn inf(&self, other: &Self) -> Self {
        Self {
            low: self.low.min(other.low),
            high: self.high.min(other.high),
            empty: self.empty || other.empty,
        }
    }

    fn sup(&self, other: &Self) -> Self {
        Self {
            low: self.low.max(other.low),
            high: self.high.max(other.high),
            empty: self.empty || other.empty,
        }
    }

    fn is_empty(&self) -> bool {
        self.empty
    }

    fn is_point(&self) -> bool {
        !self.empty && self.low == self.high
    }

    fn contains_zero(&self) -> bool {
        !self.empty && self.low <= 0.0 && 0.0 <= self.high
    }

    fn lower(&self) -> Option<f64> {
        if self.empty {
            None
        } else {
            Some(self.low)
        }
    }

    fn upper(&self) -> Option<f64> {
        if self.empty {
            None
        } else {
            Some(self.high)
        }
    }
}

#[cfg(test)]
mod tests;
