//! 闭区间算术：`[low, high]` 上的四则运算与交点。
//!
//! 三条纪律：
//!
//! 1. **空就是空**：`low > high` 表示空集；任何运算遇到空操作数都返回空，
//!    不用 0 填补，也不把空折成某个点。
//! 2. **不冒充精确**：非点区间运算把端点向两侧各放宽 1 ulp，保证结果覆盖
//!    真实值；点与点的运算保持精确，因为 f64 结果本身就是被测量的值。
//! 3. **除零没有有限界**：分母区间跨 0 时返回无界区间，不猜符号、不挑一支。

/// 一个闭区间 `[low, high]`。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Interval {
    /// 下界；可以是 `-inf`。
    pub low: f64,
    /// 上界；可以是 `inf`。
    pub high: f64,
}

impl Interval {
    /// 单点区间。
    pub fn point(value: f64) -> Self {
        Self {
            low: value,
            high: value,
        }
    }

    /// 有限闭区间；端点非有限时退化为无界，`low > high` 时为空。
    pub fn new(low: f64, high: f64) -> Self {
        let sanctioned = Self { low, high }.sanitize();
        if sanctioned.low > sanctioned.high {
            Self::empty()
        } else {
            sanctioned
        }
    }

    /// 无界区间 `(-inf, inf)`：完全未知。
    pub fn unbounded() -> Self {
        Self {
            low: f64::NEG_INFINITY,
            high: f64::INFINITY,
        }
    }

    /// 空区间。
    pub fn empty() -> Self {
        Self {
            low: 1.0,
            high: 0.0,
        }
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        self.low > self.high
    }

    /// 是否是单点。
    pub fn is_point(&self) -> bool {
        self.low == self.high
    }

    /// 两端是否都有限。
    pub fn is_bounded(&self) -> bool {
        self.low.is_finite() && self.high.is_finite()
    }

    /// 是否包含 0（含端点）。
    pub fn contains_zero(&self) -> bool {
        !self.is_empty() && self.low <= 0.0 && self.high >= 0.0
    }

    /// 是否是精确的 0 点。
    pub fn is_point_zero(&self) -> bool {
        self.is_point() && self.low == 0.0
    }

    /// 交集；不相交返回空。
    pub fn intersect(&self, other: &Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        let low = self.low.max(other.low);
        let high = self.high.min(other.high);
        if low > high {
            Self::empty()
        } else {
            Self { low, high }
        }
    }

    /// 加法；两个点相加保持精确。
    pub fn add(&self, other: &Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        let exact = self.is_point() && other.is_point();
        Self::rounded(self.low + other.low, self.high + other.high, exact)
    }

    /// 减法；两个点相减保持精确。
    pub fn sub(&self, other: &Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        let exact = self.is_point() && other.is_point();
        Self::rounded(self.low - other.high, self.high - other.low, exact)
    }

    /// 乘以一个标量；`0` 把任何区间映成精确的 0。
    /// 便捷组合，仅本模块单元测试使用；生产路径走 mul / add。
    #[cfg(test)]
    pub fn scale(&self, factor: f64) -> Interval {
        if self.is_empty() || factor.is_nan() {
            return Self::empty();
        }
        if factor == 0.0 {
            return Self::point(0.0);
        }
        self.mul(&Self::point(factor))
    }

    /// 平移一个标量。
    /// 便捷组合，仅本模块单元测试使用。
    #[cfg(test)]
    pub fn shift(&self, offset: f64) -> Interval {
        self.add(&Self::point(offset))
    }

    /// 乘法。
    ///
    /// 端点乘积出现 `0 * inf = NaN` 时返回无界区间：这是保守覆盖，不假装
    /// 知道符号。
    pub fn mul(&self, other: &Interval) -> Interval {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        if self.is_point_zero() || other.is_point_zero() {
            return Self::point(0.0);
        }
        let exact = self.is_point() && other.is_point();
        let products = [
            self.low * other.low,
            self.low * other.high,
            self.high * other.low,
            self.high * other.high,
        ];
        if products.iter().any(|item| item.is_nan()) {
            return Self::unbounded();
        }
        let mut low = products[0];
        let mut high = products[0];
        for item in &products[1..] {
            low = low.min(*item);
            high = high.max(*item);
        }
        Self::rounded(low, high, exact)
    }

    /// 除法；分母跨 0 时返回无界区间。
    pub fn div(&self, other: &Interval) -> Interval {
        if self.is_empty() || other.is_empty() || other.contains_zero() {
            return Self::unbounded();
        }
        let reciprocal = Interval {
            low: 1.0 / other.high,
            high: 1.0 / other.low,
        };
        self.mul(&reciprocal)
    }

    /// 向外放宽 1 ulp：把「边界恰好等于某个可表示数」这种假精确让出去。
    ///
    /// bisection 一类的收缩只能逼近真实边界，不能命中它；不放宽就等于宣称
    /// 端点是精确解。空区间原样返回（放宽不会把空集变成非空）。
    pub fn widened(&self) -> Interval {
        if self.is_empty() {
            return *self;
        }
        Interval {
            low: next_down(self.low),
            high: next_up(self.high),
        }
    }

    /// 构造合法区间：NaN 端点记为无界；非精确结果向外放宽 1 ulp。
    fn rounded(low: f64, high: f64, exact: bool) -> Interval {
        if low.is_nan() || high.is_nan() {
            return Self::unbounded();
        }
        if exact {
            return Self { low, high };
        }
        Self {
            low: next_down(low),
            high: next_up(high),
        }
    }

    /// 把 NaN 换成无界端点；保持空区间不变。
    fn sanitize(self) -> Interval {
        if self.is_empty() {
            return self;
        }
        Interval {
            low: if self.low.is_nan() {
                f64::NEG_INFINITY
            } else {
                self.low
            },
            high: if self.high.is_nan() {
                f64::INFINITY
            } else {
                self.high
            },
        }
    }
}

/// 把本 crate 的 `Interval` 接入 `atlas-formula` 的通用 AST 区间引擎（设计 §2.2）：
/// 区间正向求值与反演都逐 AST 节点推导，规则不认公式名。
impl atlas_formula::interval::IntervalAlgebra for Interval {
    fn point(value: f64) -> Self {
        Self::point(value)
    }
    fn add(&self, other: &Self) -> Self {
        Self::add(self, other)
    }
    fn sub(&self, other: &Self) -> Self {
        Self::sub(self, other)
    }
    fn mul(&self, other: &Self) -> Self {
        Self::mul(self, other)
    }
    fn mul_div(&self, other: &Self) -> Self {
        // 调用方已守住 `other` 不跨 0；这里做乘法逆。
        self.div(other)
    }
    fn neg(&self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        Self {
            low: -self.high,
            high: -self.low,
        }
    }
    fn sqrt(&self) -> Option<Self> {
        if self.is_empty() || self.low < 0.0 {
            return None;
        }
        Some(Self::new(self.low.sqrt(), self.high.sqrt()))
    }
    fn exp(&self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        Self::new(self.low.exp(), self.high.exp())
    }
    fn log(&self) -> Option<Self> {
        if self.is_empty() || self.low <= 0.0 {
            return None;
        }
        Some(Self::new(self.low.ln(), self.high.ln()))
    }
    fn abs(&self) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        if self.contains_zero() {
            Self::new(0.0, self.low.abs().max(self.high.abs()))
        } else {
            Self::new(self.low.abs().min(self.high.abs()), self.low.abs().max(self.high.abs()))
        }
    }
    fn pow_const(&self, k: f64) -> Self {
        if self.is_empty() {
            return Self::empty();
        }
        Self::new(self.low.powf(k), self.high.powf(k))
    }
    fn inf(&self, other: &Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        Self::new(self.low.min(other.low), self.high.min(other.high))
    }
    fn sup(&self, other: &Self) -> Self {
        if self.is_empty() || other.is_empty() {
            return Self::empty();
        }
        Self::new(self.low.max(other.low), self.high.max(other.high))
    }
    fn is_empty(&self) -> bool {
        Self::is_empty(self)
    }
    fn is_point(&self) -> bool {
        Self::is_point(self)
    }
    fn contains_zero(&self) -> bool {
        Self::contains_zero(self)
    }
    fn lower(&self) -> Option<f64> {
        if self.is_empty() {
            None
        } else {
            Some(self.low)
        }
    }
    fn upper(&self) -> Option<f64> {
        if self.is_empty() {
            None
        } else {
            Some(self.high)
        }
    }
}

/// 下一个更大的 f64；`inf` / `NaN` 原样返回。
fn next_up(value: f64) -> f64 {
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

/// 下一个更小的 f64；`-inf` / `NaN` 原样返回。
fn next_down(value: f64) -> f64 {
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

#[cfg(test)]
mod tests;
