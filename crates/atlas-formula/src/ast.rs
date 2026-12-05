//! 公式的抽象语法树与类型。

use std::collections::BTreeMap;

use atlas_core::Unit;
use num_bigint::BigInt;
use num_rational::BigRational;

/// 单位的乘法表达式：`{单位名: 指数}`。
///
/// 空映射 = 无量纲。`ratio` / `share` / `cosine` / `scalar` 都映射到空：
/// 它们是**无量纲族的名字**，差别在语义标签，不在维度。
///
/// 有了它，`sqrt(dot(x, x))` 才能自己算出「u² 开方回到 u」，
/// 不需要在 Rust 里为每个算子手写单位规则，也不需要 `as<unit>` 这类强制收窄。
///
/// **缺声明是第三个状态**，不是无量纲：[`UnitExpr::unknown`]（写作 `unknown`）表示
/// 「这里没有声明单位」。它与空映射严格不相等，参与任何量纲代数都仍然是缺声明，
/// 因此检查器不会把「不知道」当成「无量纲」或「一致」（见 [`crate::dimension`]）。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Default)]
pub struct UnitExpr {
    factors: BTreeMap<String, BigRational>,
    /// 缺单位声明。放在 `factors` 之后：已声明表达式之间的序关系不变。
    undeclared: bool,
}

/// 缺单位声明的规范写法。
///
/// 这是量纲代数里唯一的保留记号（与 `scalar` 表示无量纲同一层次）：单位词表本身
/// 仍然开放，任何别的名字都按调用方声明的单位处理，不存在第二张单位词表。
pub const UNDECLARED_UNIT: &str = "unknown";

impl UnitExpr {
    /// 无量纲。
    pub fn one() -> Self {
        Self::default()
    }

    /// **缺单位声明**：没有事实可判，既不等于无量纲也不等于任何具名量纲。
    ///
    /// 代数规则：缺声明参与乘 / 除 / 幂 / 开方 / 代入，结果仍是缺声明
    /// （不能从一半事实推出整体量纲）。
    pub fn unknown() -> Self {
        Self {
            factors: BTreeMap::new(),
            undeclared: true,
        }
    }

    /// 是否缺单位声明。
    pub fn is_unknown(&self) -> bool {
        self.undeclared
    }

    /// 具名单位的表达式；无量纲族的名字落到空映射，`unknown` 落到缺声明。
    pub fn of(unit: &Unit) -> Self {
        let name = unit.as_str();
        Self::parse_label(name, false).unwrap_or_else(|| Self::atom(name))
    }

    fn atom(name: &str) -> Self {
        if name == UNDECLARED_UNIT {
            return Self::unknown();
        }
        if matches!(name, "scalar" | "ratio" | "share" | "cosine") {
            return Self::one();
        }
        Self::label_atom(name)
    }

    fn label_atom(name: &str) -> Self {
        let mut factors = BTreeMap::new();
        // 变量与开放单位名使用不同的内部命名空间；即便用户的单位名以 `?` 开头，
        // 也不能把它当成编译器的类型变量。
        factors.insert(
            format!("!{name}"),
            BigRational::from_integer(BigInt::from(1)),
        );
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 读取规范单位表达式；`*` 和 `^` 出现在单位名本身时用反斜杠转义。
    fn parse_label(label: &str, preserve_dimensionless: bool) -> Option<Self> {
        let mut pieces = Vec::new();
        let mut name = String::new();
        let mut power = String::new();
        let mut in_power = false;
        let mut chars = label.chars().peekable();
        while let Some(ch) = chars.next() {
            match ch {
                '\\' if matches!(chars.peek(), Some('*' | '^' | '\\')) && !in_power => {
                    name.push(chars.next()?);
                }
                '*' => {
                    pieces.push((
                        std::mem::take(&mut name),
                        std::mem::take(&mut power),
                        in_power,
                    ));
                    in_power = false;
                }
                '^' if !in_power => in_power = true,
                _ if in_power => power.push(ch),
                _ => name.push(ch),
            }
        }
        pieces.push((name, power, in_power));
        let mut out = Self::one();
        for (name, power, has_power) in pieces {
            if name.is_empty() {
                return None;
            }
            // 缺声明记号在两种模式下都是同一个事实：它不是语义标签，也不是量纲因子。
            if name == UNDECLARED_UNIT {
                out.undeclared = true;
                continue;
            }
            let power = if has_power {
                parse_power(&power)?
            } else {
                BigRational::from_integer(BigInt::from(1))
            };
            let atom = if preserve_dimensionless {
                Self::label_atom(&name)
            } else {
                Self::atom(&name)
            };
            for (key, unit_power) in atom.factors {
                *out.factors.entry(key).or_default() += unit_power * &power;
            }
        }
        if out.undeclared {
            return Some(Self::unknown());
        }
        out.factors
            .retain(|_, power| *power != BigRational::default());
        Some(out)
    }

    pub(crate) fn equivalent_labels(left: &Unit, right: &Unit) -> bool {
        if left == right {
            return true;
        }
        let left = Self::parse_label(left.as_str(), true);
        let right = Self::parse_label(right.as_str(), true);
        matches!((left, right), (Some(left), Some(right)) if left == right)
    }

    /// 一个单位变量。
    ///
    /// 内部用 `?` 前缀与真实单位名分开：`count` 是单位，`?u` 是类型变量；
    /// 否则统一算法会把单位名当成变量去绑定。
    pub fn var(name: &str) -> Self {
        let mut factors = BTreeMap::new();
        factors.insert(
            format!("?{name}"),
            BigRational::from_integer(BigInt::from(1)),
        );
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 是否类型变量名（内部表示）。
    pub fn is_variable_name(name: &str) -> bool {
        name.starts_with('?')
    }

    /// 某个变量的指数；不存在为 0。
    pub fn exponent(&self, name: &str) -> BigRational {
        self.factors.get(name).cloned().unwrap_or_default()
    }

    /// 全部因子（键是内部表示：单位 `!name`、类型变量 `?name`），按键序只读。
    pub fn factors(&self) -> &BTreeMap<String, BigRational> {
        &self.factors
    }

    /// 去掉某个变量（其余指数不变）。
    pub fn without(&self, name: &str) -> Self {
        let mut factors = self.factors.clone();
        factors.remove(name);
        Self {
            factors,
            undeclared: self.undeclared,
        }
    }

    /// 乘法：指数相加；任一侧缺声明则结果缺声明。
    pub fn mul(&self, other: &Self) -> Self {
        if self.undeclared || other.undeclared {
            return Self::unknown();
        }
        let mut factors = self.factors.clone();
        for (name, power) in &other.factors {
            *factors.entry(name.clone()).or_default() += power;
        }
        factors.retain(|_, power| *power != BigRational::default());
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 除法：指数相减；任一侧缺声明则结果缺声明。
    pub fn div(&self, other: &Self) -> Self {
        if self.undeclared || other.undeclared {
            return Self::unknown();
        }
        let mut factors = self.factors.clone();
        for (name, power) in &other.factors {
            *factors.entry(name.clone()).or_default() -= power;
        }
        factors.retain(|_, power| *power != BigRational::default());
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 开平方：单位指数乘以 1/2，保留分数维度。
    pub fn sqrt(&self) -> Self {
        // 有理指数下，任何维度都能开方（指数折半），没有失败分支。
        self.pow(&BigRational::new(BigInt::from(1), BigInt::from(2)))
    }

    /// 按有理指数幂变换单位；指数计算使用精确有理数。缺声明的幂仍是缺声明。
    pub fn pow(&self, exponent: &BigRational) -> Self {
        if self.undeclared {
            return Self::unknown();
        }
        let mut factors: BTreeMap<String, BigRational> = self
            .factors
            .iter()
            .map(|(name, power)| (name.clone(), power * exponent))
            .collect();
        factors.retain(|_, power| *power != BigRational::default());
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 是否无量纲。
    ///
    /// **缺声明不是无量纲**：`unknown` 的因子表也是空的，但它没有「量纲为 1」这个事实，
    /// 所以这里必须返回 false，否则 `log(未声明)` 会冒充通过。
    pub fn is_dimensionless(&self) -> bool {
        !self.undeclared && self.factors.is_empty()
    }

    /// 全部因子的内部名称（用于多态统一）。
    pub fn variables(&self) -> Vec<&str> {
        self.factors.keys().map(String::as_str).collect()
    }

    /// 把某个变量替换成表达式并合并指数；缺声明的一侧不被代入补全。
    pub fn substitute(&self, var: &str, replacement: &UnitExpr) -> Self {
        let Some(power) = self.factors.get(var).cloned() else {
            return self.clone();
        };
        if self.undeclared || replacement.undeclared {
            return Self::unknown();
        }
        let mut factors = self.factors.clone();
        factors.remove(var);
        for (name, other) in &replacement.factors {
            *factors.entry(name.clone()).or_default() += other * &power;
        }
        factors.retain(|_, power| *power != BigRational::default());
        Self {
            factors,
            undeclared: false,
        }
    }

    /// 规范表示（`count^2`、`nat/token`、`1`、缺声明 `unknown`）。
    pub fn label(&self) -> String {
        if self.undeclared {
            return UNDECLARED_UNIT.to_string();
        }
        if self.factors.is_empty() {
            return "1".to_string();
        }
        let mut parts = Vec::new();
        for (name, power) in &self.factors {
            let shown = if let Some(variable) = name.strip_prefix('?') {
                variable.to_string()
            } else {
                name.strip_prefix('!')
                    .unwrap_or(name)
                    .chars()
                    .flat_map(|ch| {
                        if matches!(ch, '*' | '^' | '\\') {
                            vec!['\\', ch]
                        } else {
                            vec![ch]
                        }
                    })
                    .collect::<String>()
            };
            if *power == BigRational::from_integer(BigInt::from(1)) {
                parts.push(shown);
            } else if power.is_integer() {
                parts.push(format!("{shown}^{}", power.numer()));
            } else {
                parts.push(format!("{shown}^({}/{})", power.numer(), power.denom()));
            }
        }
        parts.join("*")
    }
}

fn parse_power(raw: &str) -> Option<BigRational> {
    let raw = raw
        .strip_prefix('(')
        .and_then(|s| s.strip_suffix(')'))
        .unwrap_or(raw);
    if let Some((numerator, denominator)) = raw.split_once('/') {
        let numerator = numerator.parse::<BigInt>().ok()?;
        let denominator = denominator.parse::<BigInt>().ok()?;
        if denominator == BigInt::from(0) {
            return None;
        }
        Some(BigRational::new(numerator, denominator))
    } else {
        Some(BigRational::from_integer(raw.parse::<BigInt>().ok()?))
    }
}

/// 类型里的**秩**（形状）：标量 0、`u[]` 1、`u[,]` 2、`u[..]` 及更高为张量。
///
/// 秩是类型的一部分，不是运行时的猜测：`u[]`（一维数组）与 `u[,]`（有形状的切片）
/// 是两个不同的声明。逐元素运算要求两侧同秩；归约内核按声明覆盖到**不低于**它的秩
/// （见 [`Rank::accepts`]），因为 `sum` / `size` / `count_zero` 这类全体归约对任何
/// ≥ 1 的秩都只有唯一含义。秩 ≥ 3 用 [`Rank::Tensor`] 表示，可带**命名轴**
/// （见 [`Ty::axes`]）；更高的秩不再在语法层被拒绝，但绝不静默展平或重塑。
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Rank {
    /// 秩 0：标量（`u`）。
    Scalar,
    /// 秩 1：一维数组（`u[]`）。
    Vector,
    /// 秩 2：矩阵，即带两条声明维度的切片载荷（`u[,]`）。
    Matrix,
    /// 秩 ≥ 3：张量，带声明的维数（`u[,,]` 起）。变体只用于维数 ≥ 3；
    /// 派生顺序 Scalar < Vector < Matrix < Tensor(n)，与维数序一致。
    Tensor(usize),
}

impl Rank {
    /// 类型标注里的后缀：`u` / `u[]` / `u[,]` / `u[,,]` …
    pub fn suffix(self) -> String {
        match self {
            Self::Scalar => String::new(),
            Self::Vector => "[]".to_string(),
            Self::Matrix => "[,]".to_string(),
            Self::Tensor(arity) => format!("[{}]", vec![String::new(); arity].join(",")),
        }
    }

    /// 报错用的人话秩（消息里必须出现「秩 0 / 1 / 2 / ≥3」，让调用点能看出差在哪一秩）。
    pub fn label(self) -> String {
        match self {
            Self::Scalar => "秩 0 标量".to_string(),
            Self::Vector => "秩 1 数组 `[]`".to_string(),
            Self::Matrix => "秩 2 矩阵 `[,]`".to_string(),
            Self::Tensor(arity) => format!("秩 {arity} 张量"),
        }
    }

    /// 维数。
    pub fn arity(self) -> usize {
        match self {
            Self::Scalar => 0,
            Self::Vector => 1,
            Self::Matrix => 2,
            Self::Tensor(arity) => arity,
        }
    }

    /// 由维数得到秩；维数 ≥ 3 落在 [`Rank::Tensor`]，不再有语言上限。
    pub fn from_arity(arity: usize) -> Option<Self> {
        match arity {
            0 => Some(Self::Scalar),
            1 => Some(Self::Vector),
            2 => Some(Self::Matrix),
            _ => Some(Self::Tensor(arity)),
        }
    }

    /// 声明秩能否由实参秩满足：实参至少要有声明的秩（按维数比较）。
    ///
    /// `u[]` 接受秩 1 及以上（体里的数学是全体归约时，更高秩只是元素更多）；
    /// `u[,]` 接受秩 ≥ 2。反向（把秩 2 当成秩 1、或把秩 1 当成秩 2）永远不成立——
    /// 那需要展平或重塑，而 Atlas 不做这两件事。
    pub fn accepts(self, actual: Self) -> bool {
        self.arity() <= actual.arity()
    }
}

/// 类型：维度表达式 + 秩 + **命名轴**；`base` 是声明时的写法（具名单位或单位变量）。
#[derive(Debug, Clone, PartialEq)]
pub struct Ty {
    /// 声明写法。
    pub base: Base,
    /// 秩（标量 / `u[]` / `u[,]` / 秩 ≥ 3 张量）。
    pub rank: Rank,
    /// 声明的轴名，长度等于 `rank.arity()`。
    ///
    /// 空字符串是**匿名轴**：匿名轴永不参与名字查找（`sum(x, t)` 里的 `t` 只匹配
    /// 非空名字）。这就是设计 §2.1 要的「命名轴是类型的一部分」；不引入单独的
    /// `AxisDecl` 类型，`Vec<String>` 的每个槽位即一条声明维度，空串 = 匿名。
    pub axes: Vec<String>,
}

/// 类型基础：具名单位或单位变量。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Base {
    /// `count` / `nat/token` / `scalar` …
    Named(Unit),
    /// 单位变量（如 `u`），在公式内多态。
    Var(String),
    /// 单位的乘积或商，如 `u*v`、`u/v`。
    Expr(UnitExpr),
}

impl Ty {
    /// 完整构造：轴名个数必须等于秩的维数（不满足即构造错误，不静默补匿名）。
    pub fn new(base: Base, rank: Rank, axes: Vec<String>) -> Self {
        debug_assert_eq!(axes.len(), rank.arity(), "命名轴个数必须等于秩的维数");
        Self { base, rank, axes }
    }

    /// 匿名轴构造：`axes` 全为空串（与旧的 `Ty { base, rank }` 写法等价）。
    pub fn anonymous(base: Base, rank: Rank) -> Self {
        Self {
            base,
            rank,
            axes: vec![String::new(); rank.arity()],
        }
    }

    /// 具名标量类型（秩 0，无轴）。
    pub fn named(unit: Unit) -> Self {
        Self::anonymous(Base::Named(unit), Rank::Scalar)
    }

    /// **未声明单位**的类型（源里写作 `unknown` / `unknown[]` / `unknown[t,d]`）。
    ///
    /// 秩与命名轴仍然是声明出来的事实；缺的只有单位。规范表示是
    /// `Base::Expr(UnitExpr::unknown())`，因此它不走具名单位的身份比对，
    /// 也不会被统一算法绑定成某个实际单位。
    pub fn undeclared(rank: Rank, axes: Vec<String>) -> Self {
        Self::new(Base::Expr(UnitExpr::unknown()), rank, axes)
    }

    /// 这个类型是否缺单位声明。
    pub fn is_undeclared(&self) -> bool {
        match &self.base {
            Base::Named(unit) => UnitExpr::of(unit).is_unknown(),
            Base::Var(_) => false,
            Base::Expr(dim) => dim.is_unknown(),
        }
    }

    /// 具名单位的秩 1 类型（`unit[轴名…]`；空串槽位为匿名轴）。
    pub fn vector(unit: Unit, axes: Vec<String>) -> Self {
        Self::new(Base::Named(unit), Rank::Vector, axes)
    }

    /// 具名单位的秩 2 类型。
    pub fn matrix(unit: Unit, axes: Vec<String>) -> Self {
        Self::new(Base::Named(unit), Rank::Matrix, axes)
    }

    /// 具名单位的秩 ≥ 3 张量类型；秩由轴个数给出。
    pub fn tensor(unit: Unit, axes: Vec<String>) -> Self {
        Self::new(
            Base::Named(unit),
            Rank::from_arity(axes.len()).unwrap_or(Rank::Scalar),
            axes,
        )
    }

    /// 是否存在命名（非空）轴。
    pub fn has_named_axes(&self) -> bool {
        self.axes.iter().any(|name| !name.is_empty())
    }

    /// 是否标量（秩 0）。
    pub fn is_scalar(&self) -> bool {
        self.rank == Rank::Scalar
    }

    /// 人话表示：匿名轴渲染成空槽（`u[,]`），命名轴渲染成 `u[t,d]`。
    pub fn label(&self) -> String {
        let base = match &self.base {
            Base::Named(unit) => unit.as_str().to_string(),
            Base::Var(name) => name.clone(),
            Base::Expr(expr) => expr.label(),
        };
        if self.rank.arity() == 0 {
            return base;
        }
        if !self.has_named_axes() {
            return format!("{base}{}", self.rank.suffix());
        }
        format!("{base}[{}]", self.axes.join(","))
    }
}

/// 公式参数。
#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    /// 参数名。
    pub name: String,
    /// 参数类型。
    pub ty: Ty,
}

/// 一条公式。
#[derive(Debug, Clone, PartialEq)]
pub struct Formula {
    /// 公式名（也是它定义的 op 名）。
    pub name: String,
    /// 定义的起始字节偏移（`formula` 关键字处；`usize::MAX` = 程序化构造、没有源位置）。
    ///
    /// 定义期量纲错误用它点名位置：AST 节点不带 span，位置粒度是**这条定义**，
    /// 具体是哪一处等式由错误消息里的 site 说明（哪个运算 / 哪条返回类型）。
    pub pos: usize,
    /// 参数表。
    pub params: Vec<Param>,
    /// 返回类型（必须是具名单位）。
    pub ret: Ty,
    /// 操作数是否必须属于同一个量（图级身份检查的默认值）。
    pub same_quantity: bool,
    /// 声明属性（`@op=` / `@family=` / `@level=` / `@comparability=` …）。
    ///
    /// 属性是**签名引用**，不是能力闸门：`atlas-compute` 读取这里声明的 family / level
    /// 字符串来解释这条公式实现的是哪个算子（设计 §2.2）。`@op` 可重复，一条公式
    /// 可以背书多个算子。
    pub attrs: Vec<Attr>,
    /// 公式体。
    pub body: Expr,
}

/// 一条**声明-only 记录**：一个签名，没有公式体。
///
/// 结构类算子（读语料、读对象、张量长度、常量源……）不是数值公式，它们的**类型与
/// 单位签名**同样以 IR 声明（设计 §2.2：结构原语保留为签名引用表，不在 Rust 里散写）。
/// `@op=` 属性给出它声明的算子名；`@family` / `@level` 决定解释口径。
#[derive(Debug, Clone, PartialEq)]
pub struct Declare {
    /// 记录名（用于报错与去重；算子名来自 `@op`）。
    pub name: String,
    /// 参数表。
    pub params: Vec<Param>,
    /// 返回类型。
    pub ret: Ty,
    /// 操作数是否必须属于同一个量。
    pub same_quantity: bool,
    /// 声明属性。
    pub attrs: Vec<Attr>,
}

/// 一个 `@name=value` 属性项。
///
/// `value` 是**字面文本**：字符串去掉引号，裸标识符 / 数字保持原样，
/// `@flag`（无 `=`）时 `value` 为 [`AttrValue::Bare`]。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Attr {
    /// 属性名。
    pub name: String,
    /// 属性值。
    pub value: AttrValue,
}

/// 属性值的形态。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttrValue {
    /// `@name=value`（value 是字符串、标识符或数字的字面文本）。
    Text(String),
    /// `@name`（无值，视为布尔旗标为真）。
    Bare,
}

impl AttrValue {
    /// 字面文本；旗标（无值）返回空串。
    pub fn text(&self) -> &str {
        match self {
            Self::Text(text) => text,
            Self::Bare => "",
        }
    }

    /// 布尔属性：`true` / 旗标为真，其余为假。
    pub fn bool_value(&self) -> bool {
        match self {
            Self::Bare => true,
            Self::Text(text) => text == "true" || text == "1",
        }
    }
}

impl Attr {
    /// 构造属性。
    pub fn new(name: impl Into<String>, value: AttrValue) -> Self {
        Self {
            name: name.into(),
            value,
        }
    }
}

/// 二元运算。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    /// `+`
    Add,
    /// `-`
    Sub,
    /// `*`（乘法：指数相加）
    Mul,
    /// `/`（除法：指数相减）
    Div,
    /// `.*`（逐元素乘）
    ElementMul,
    /// `<`（比较；结果是单位标签 `flag` 的布尔载荷）
    Lt,
    /// `<=`
    Le,
    /// `>`
    Gt,
    /// `>=`
    Ge,
    /// `==`
    Eq,
    /// `!=`
    Ne,
}

/// 索引 / 切片的单个选择器（见 [`Expr::Index`]）。
#[derive(Debug, Clone, PartialEq)]
pub enum Sel {
    /// 单点索引 `x[i]`：移除这一条轴。越界是运行时错误，不钳位。
    At(Expr),
    /// 区间 `x[a:b]`（任一端可缺省，缺省 = 从头 / 到末尾）：保留这一条轴。
    Range(Option<Expr>, Option<Expr>),
}

/// 表达式。
#[derive(Debug, Clone, PartialEq)]
pub enum Expr {
    /// 数值字面量（无量纲）：f64 读数 + 源文本原样。
    /// 精确有理语义按源文本（`0.1` 就是 1/10），不按 f64 舍入后的二进制分数。
    Number(f64, String),
    /// 变量引用。
    Var(String),
    /// 取负。
    Neg(Box<Expr>),
    /// 二元运算。
    Binary(BinOp, Box<Expr>, Box<Expr>),
    /// 调用（内置原语或另一条公式）。
    Call(String, Vec<Expr>),
    /// `let name = value in body`：表达式作用域的绑定（只在体内可见）。
    Let(String, Box<Expr>, Box<Expr>),
    /// 索引 / 切片：选择器按声明顺序逐条作用于轴；
    /// [`Sel::At`] 移除该轴，[`Sel::Range`] 保留该轴。
    /// 轴名不是索引（`x[t]` 里的 `t` 若未绑定成值就是未定义名字错误）；
    /// 命名轴只作为归约 / 缩并的第二个参数出现。
    Index(Box<Expr>, Vec<Sel>),
}
