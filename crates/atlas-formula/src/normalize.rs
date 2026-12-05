//! 规范化（设计 §4 `normalize`）：IR 定义 → 规范形文本与内容摘要。
//!
//! **摘要的判据是定义的内容，不是名字**（§2.3）：
//!
//! * 展示名、形参名、命名轴名、单位变量名、`let` 绑定名一律**按位置改名**（α- Renaming），
//!   所以 `f(x: u[]) = mean(x)` 与 `g(y: v[]) = mean(y)` 是同一个定义；换名字不构成
//!   新估计量——这是「同义不同名被拒」那一侧的病。
//! * 反过来，任何**改变数学**的写法都会改变摘要：单位标签、秩、命名轴的**位置与条数**、
//!   归约沿的哪一条轴、数字、算子结构、`same_quantity`、参与数学的属性。
//! * 引用另一条定义时写进摘要的是**被引者的摘要**，不是它的名字：改一条被公式调用的
//!   子公式，摘要沿依赖链传上来（同名换实现必须被看出来）。数学原语（`sum` / `dot`
//!   …）是语言的内核，渲染成 `prim(sum)`。
//! * `@op` / `@family` / `@level` 不进摘要：它们是路由与展示（哪个算子用这条公式、
//!   属于哪个族、哪一层级），不是数学。`@formula=` 进摘要，并写成被指向定义的摘要。
//!
//! 规范形是**文本**而不是二次 AST：摘要 = 这段文本的 `sha256`，人可以逐行复核
//! 「这两份定义凭什么算一样 / 不一样」。第一行写格式版本，改渲染规则即改所有摘要，
//! 不会出现两代规范形互相冒充。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use atlas_core::normalized::{
    NormalizedDefinition, NormalizedDefinitions, NormalizeRequest, NORMALIZE_FORMAT,
    SCHEMA_NORMALIZED_DEFINITION,
};
use num_rational::BigRational;
use sha2::Sha256;

use crate::ast::{Attr, AttrValue, Base, BinOp, Declare, Expr, Formula, Param, Sel, Ty, UnitExpr};
use crate::eval::BUILTINS;
use crate::parser::{parse_items, Item};
use crate::FormulaError;

/// 不进摘要的属性名（默认集合）。
///
/// 这三项是**签名引用**：`@op` 说哪个算子用这条公式，`@family` / `@level` 说它怎么被
/// 解释。把它们写进摘要会让「同一条数学登记成两个算子」产生两个身份，正是 §2.3 要
/// 消除的错。调用方只能**追加**（`NormalizeRequest::extra_display_attrs`），不能把
/// 参与数学的属性从这个集合里挤出去。
pub const DEFAULT_DISPLAY_ATTRS: [&str; 3] = ["op", "family", "level"];

/// `sha256:<hex>`：规范形文本的内容摘要。
fn digest_of(canonical: &str) -> String {
    let sum = <Sha256 as sha2::Digest>::digest(canonical.as_bytes());
    let mut out = String::from("sha256:");
    for byte in sum {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}

/// 分发公式库里某条定义的**内容摘要**（`sha256:…`）；传入名字可带 `atlas.` 前缀。
///
/// 为什么要这个入口：可比性判定（`atlas_core::definition::estimator_admission`）看的是定义摘要，
/// 而产物里的 `estimator` 常常只是一个名字 —— §2.3 点名的旧病「同名不同义会被当成可比」就在这里。
/// 这里走的是与 `normalize` 组件**同一条路径**（`normalize_sources` + 同一份规范形文本），
/// 所以生产者盖的摘要与任何人自己跑 `atlas normalize --json` 算出来的逐字相等；
/// 不是第二套哈希。
///
/// 表只建一次：分发库随二进制固定，逐条输出重算只会白付一遍解析。规范化本身失败
/// （只可能出现在公式库被改坏的场合）就当作「说不出摘要」，不编一个出来。
pub fn definition_digest(name: &str) -> Option<&'static str> {
    static CACHE: OnceLock<BTreeMap<String, String>> = OnceLock::new();
    let digests = CACHE.get_or_init(|| {
        normalize_sources(&[], &[], &NormalizeOptions::default())
            .map(|all| {
                all.definitions
                    .into_iter()
                    .map(|item| (item.name, item.digest))
                    .collect()
            })
            .unwrap_or_default()
    });
    let bare = name.strip_prefix("atlas.").unwrap_or(name);
    digests.get(bare).map(String::as_str)
}

/// 一条待规范化的 IR 定义：有公式体的 `formula`，或只有签名的 `declare`。
#[derive(Debug, Clone)]
pub enum Definition {
    /// 工程公式（数学体在 `formula.body` 里）。
    Formula(Formula),
    /// 声明-only 记录（结构原语的签名）。
    Declare(Declare),
}

impl Definition {
    /// 定义形态标签（进规范形的 `kind=`）。
    pub fn kind(&self) -> &'static str {
        match self {
            Self::Formula(_) => "formula",
            Self::Declare(_) => "declare",
        }
    }
    /// 定义名（只作展示：不进规范形）。
    pub fn name(&self) -> &str {
        match self {
            Self::Formula(formula) => &formula.name,
            Self::Declare(declare) => &declare.name,
        }
    }
    fn params(&self) -> &[Param] {
        match self {
            Self::Formula(formula) => &formula.params,
            Self::Declare(declare) => &declare.params,
        }
    }
    fn ret(&self) -> &Ty {
        match self {
            Self::Formula(formula) => &formula.ret,
            Self::Declare(declare) => &declare.ret,
        }
    }
    fn same_quantity(&self) -> bool {
        match self {
            Self::Formula(formula) => formula.same_quantity,
            Self::Declare(declare) => declare.same_quantity,
        }
    }
    fn attrs(&self) -> &[Attr] {
        match self {
            Self::Formula(formula) => &formula.attrs,
            Self::Declare(declare) => &declare.attrs,
        }
    }
    fn body(&self) -> Option<&Expr> {
        match self {
            Self::Formula(formula) => Some(&formula.body),
            Self::Declare(_) => None,
        }
    }
}

/// 规范化选项；由 [`NormalizeRequest`] 读出，也供 Rust 调用方直接构造。
#[derive(Debug, Clone)]
pub struct NormalizeOptions {
    /// 是否把随二进制分发的公式库也当作可引用 / 可选择 / 可比较的定义。
    pub include_shipped: bool,
    /// 追加的展示属性名（在 [`DEFAULT_DISPLAY_ATTRS`] 之上扩充）。
    pub extra_display_attrs: Vec<String>,
}

impl Default for NormalizeOptions {
    fn default() -> Self {
        Self {
            include_shipped: true,
            extra_display_attrs: Vec::new(),
        }
    }
}

impl NormalizeOptions {
    /// 请求文档 → 选项。
    pub fn from_request(request: &NormalizeRequest) -> Self {
        Self {
            include_shipped: request.shipped,
            extra_display_attrs: request.extra_display_attrs.clone(),
        }
    }
}

/// 按 [`NormalizeRequest`] 规范化（`normalize` 组件的入口）。
pub fn normalize(request: &NormalizeRequest) -> Result<NormalizedDefinitions, FormulaError> {
    let sources: Vec<&str> = request.sources.iter().map(String::as_str).collect();
    normalize_sources(&sources, &request.select, &NormalizeOptions::from_request(request))
}

/// 规范化一组源文本；`select` 为空即规范化全部定义。
pub fn normalize_sources(
    sources: &[&str],
    select: &[String],
    options: &NormalizeOptions,
) -> Result<NormalizedDefinitions, FormulaError> {
    let mut definitions: BTreeMap<String, Definition> = BTreeMap::new();
    let mut shipped: BTreeMap<String, Definition> = BTreeMap::new();
    if options.include_shipped {
        for source in crate::shipped_sources() {
            collect(source, &mut shipped)?;
        }
    }
    for source in sources {
        collect(source, &mut definitions)?;
    }
    let shadowed: Vec<String> = definitions
        .keys()
        .filter(|name| shipped.contains_key(*name))
        .cloned()
        .collect();
    // 输入定义覆盖分发定义（调用方带来的是他要规范化哪一份数学），
    // 覆盖了谁必须写在产物里，不静默替换。
    for (name, item) in shipped {
        definitions.entry(name).or_insert(item);
    }

    let mut names: Vec<String> = if select.is_empty() {
        definitions.keys().cloned().collect()
    } else {
        for wanted in select {
            if !definitions.contains_key(wanted) {
                return Err(FormulaError::new(
                    "unknown_name",
                    usize::MAX,
                    format!("要规范化的定义 `{wanted}` 不在输入里，也不在分发公式库里"),
                ));
            }
        }
        let mut names: Vec<String> = select.to_vec();
        names.sort();
        names.dedup();
        names
    };
    names.sort();

    let mut display = BTreeSet::new();
    for name in DEFAULT_DISPLAY_ATTRS {
        display.insert(name.to_string());
    }
    display.extend(options.extra_display_attrs.iter().cloned());

    let mut canonicals: BTreeMap<String, NormalizedDefinition> = BTreeMap::new();
    let mut active = BTreeSet::new();
    let mut out = Vec::new();
    for name in names {
        let item = definitions
            .get(&name)
            .expect("选择表与定义表在同一步里核对过");
        let done = render(
            item,
            &definitions,
            &display,
            &mut canonicals,
            &mut active,
        )?;
        out.push(done.clone());
    }
    Ok(NormalizedDefinitions {
        schema: SCHEMA_NORMALIZED_DEFINITION.to_string(),
        format: NORMALIZE_FORMAT.to_string(),
        definitions: out,
        shadowed,
    })
}

/// 把一份源文本里的顶层项并进定义表；重名与遮蔽数学原语都是错误，不是覆盖。
fn collect(source: &str, into: &mut BTreeMap<String, Definition>) -> Result<(), FormulaError> {
    for item in parse_items(source)? {
        let definition = match item {
            Item::Formula(formula) => Definition::Formula(formula),
            Item::Declare(declare) => Definition::Declare(declare),
        };
        let name = definition.name().to_string();
        if BUILTINS.contains(&name.as_str()) {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("定义 `{name}` 与数学原语同名；请改名"),
            ));
        }
        if into.contains_key(&name) {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("定义 `{name}` 重复；同一份输入里只能有一条"),
            ));
        }
        into.insert(name, definition);
    }
    Ok(())
}

/// 渲染一条定义；被引用到的定义先递归算出自己的规范形与摘要。
///
/// `canonicals` 是记忆表：同一条定义在一次调用里只渲染一遍，因此循环引用要么命中
/// 记忆、要么由 `active` 当场拒绝（`Library` 在编译期已拒绝循环，这里是独立输入面）。
fn render(
    item: &Definition,
    definitions: &BTreeMap<String, Definition>,
    display: &BTreeSet<String>,
    canonicals: &mut BTreeMap<String, NormalizedDefinition>,
    active: &mut BTreeSet<String>,
) -> Result<NormalizedDefinition, FormulaError> {
    let name = item.name().to_string();
    if let Some(done) = canonicals.get(&name) {
        return Ok(done.clone());
    }
    if !active.insert(name.clone()) {
        return Err(FormulaError::new(
            "syntax",
            usize::MAX,
            format!("规范化遇到循环定义，涉及 `{name}`"),
        ));
    }
    let rendered = {
        let mut state = State {
            definitions,
            display,
            canonicals,
            active,
            vars: BTreeMap::new(),
            axes: BTreeMap::new(),
            params: BTreeMap::new(),
            locals: Vec::new(),
            deps: BTreeSet::new(),
            attr_lines: Vec::new(),
            lines: vec![
                format!("format={}", NORMALIZE_FORMAT),
                format!("kind={}", item.kind()),
            ],
        };
        state.run(item)
    };
    active.remove(&name);
    let done = match rendered {
        Ok((canonical, deps)) => NormalizedDefinition {
            name: name.clone(),
            kind: item.kind().to_string(),
            digest: digest_of(&canonical),
            canonical,
            ops: item
                .attrs()
                .iter()
                .filter(|attr| attr.name == "op")
                .map(|attr| attr.value.text().to_string())
                .collect(),
            dependencies: deps,
        },
        Err(problem) => return Err(problem),
    };
    canonicals.insert(name, done.clone());
    Ok(done)
}

/// 一条定义的规范化状态：改名表 + 正在拼的规范形行。
struct State<'a> {
    definitions: &'a BTreeMap<String, Definition>,
    display: &'a BTreeSet<String>,
    canonicals: &'a mut BTreeMap<String, NormalizedDefinition>,
    active: &'a mut BTreeSet<String>,
    vars: BTreeMap<String, String>,
    axes: BTreeMap<String, String>,
    params: BTreeMap<String, usize>,
    locals: Vec<(String, String)>,
    deps: BTreeSet<String>,
    attr_lines: Vec<String>,
    lines: Vec<String>,
}

impl<'a> State<'a> {
    /// 拼出这条定义的规范形，连同它引用到的定义摘要。
    fn run(&mut self, item: &Definition) -> Result<(String, Vec<String>), FormulaError> {
        self.signature(item)?;
        if let Some(body) = item.body() {
            let text = self.expr(body)?;
            self.lines.push(format!("body={text}"));
        }
        self.attrs(item)?;
        // 属性行之间顺序无意义（源里写序不同 = 同一定义），统一排到最后再比较。
        self.attr_lines.sort();
        self.lines.extend(self.attr_lines.drain(..));
        Ok((self.lines.join("\n"), self.deps.iter().cloned().collect()))
    }

    /// 签名行：元数、按位置改名的参数类型、返回类型、同量要求。
    fn signature(&mut self, item: &Definition) -> Result<(), FormulaError> {
        self.lines.push(format!("arity={}", item.params().len()));
        for (index, param) in item.params().iter().enumerate() {
            self.params.insert(param.name.clone(), index);
        }
        for (index, param) in item.params().iter().enumerate() {
            let ty = self.ty(&param.ty)?;
            self.lines.push(format!("param[{index}]={ty}"));
        }
        let ret = self.ty(item.ret())?;
        self.lines.push(format!("return={ret}"));
        self.lines.push(format!(
            "same_quantity={}",
            if item.same_quantity() { "true" } else { "false" }
        ));
        Ok(())
    }

    /// 属性行：展示属性跳过，其余按「名字+值」排序书写（源里顺序不同 = 同一定义）。
    ///
    /// `@formula=` 例外：它指向承载数学的另一条定义，因此写成**那条定义的摘要**。
    fn attrs(&mut self, item: &Definition) -> Result<(), FormulaError> {
        for attr in item.attrs() {
            if self.display.contains(&attr.name) {
                continue;
            }
            let value = match &attr.value {
                AttrValue::Text(text) if attr.name == "formula" => self.reference(text)?,
                AttrValue::Text(text) => format!("text({text})"),
                AttrValue::Bare => "flag".to_string(),
            };
            self.attr_lines.push(format!("attr[{}]={value}", attr.name));
        }
        Ok(())
    }
    /// 单位变量的规范名：按签名里首次出现顺序编号（`u` → `u0`）。
    fn var(&mut self, name: &str) -> String {
        let next = format!("u{}", self.vars.len());
        self.vars.entry(name.to_string()).or_insert(next).clone()
    }

    /// 命名轴的规范名：同上（`vocab` → `a0`）。轴名是绑定名，换名不改数学。
    fn axis(&mut self, name: &str) -> String {
        let next = format!("a{}", self.axes.len());
        self.axes.entry(name.to_string()).or_insert(next).clone()
    }

    /// 类型：基底（单位 / 变量 / 代数式）+ 秩 + 逐槽轴名。
    fn ty(&mut self, ty: &Ty) -> Result<String, FormulaError> {
        let base = match &ty.base {
            Base::Named(unit) => format!("unit({})", unit.as_str()),
            Base::Var(name) => format!("var({})", self.var(name)),
            Base::Expr(expr) => format!("dim({})", self.unit_expr(expr)?),
        };
        if ty.axes.len() != ty.rank.arity() {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("类型 `{base}` 的轴槽位数与秩不一致"),
            ));
        }
        let mut axes = Vec::new();
        for name in &ty.axes {
            axes.push(if name.is_empty() {
                "_".to_string()
            } else {
                self.axis(name)
            });
        }
        Ok(format!("{base}#{}[{}]", ty.rank.arity(), axes.join(",")))
    }

    /// 单位代数式：因子按键排序，指数一律写成既约分数（`count^2/1`）。
    /// 缺单位声明规范化成 `unknown`，不塌成无量纲 `1`（两者不是同一个事实）。
    fn unit_expr(&mut self, expr: &UnitExpr) -> Result<String, FormulaError> {
        if expr.is_unknown() {
            return Ok(crate::ast::UNDECLARED_UNIT.to_string());
        }
        if expr.is_dimensionless() {
            return Ok("1".to_string());
        }
        let mut parts = Vec::new();
        for key in expr.variables() {
            let power = expr.exponent(key);
            let shown = match key.strip_prefix('?') {
                Some(name) => self.var(name),
                None => key.strip_prefix('!').unwrap_or(key).to_string(),
            };
            parts.push(format!("{shown}^{}", ratio(&power)));
        }
        Ok(parts.join("*"))
    }

    /// 调用目标：数学原语、已定义的另一条定义（写成它的摘要），否则报错。
    fn reference(&mut self, name: &str) -> Result<String, FormulaError> {
        if BUILTINS.contains(&name) {
            return Ok(format!("prim({name})"));
        }
        let item = self.definitions.get(name).ok_or_else(|| {
            FormulaError::new(
                "unknown_name",
                usize::MAX,
                format!("引用了没有定义的名字 `{name}`；规范化不猜它是什么"),
            )
        })?;
        let done = render(
            item,
            self.definitions,
            self.display,
            &mut *self.canonicals,
            &mut *self.active,
        )?;
        self.deps.insert(done.digest.clone());
        Ok(format!("ref({})", done.digest))
    }

    fn expr(&mut self, expr: &Expr) -> Result<String, FormulaError> {
        match expr {
            Expr::Number(value, _) => Ok(format!("num({value:?})")),
            Expr::Var(name) => self.variable(name),
            Expr::Neg(inner) => {
                let text = self.expr(inner)?;
                Ok(format!("(- {text})"))
            }
            Expr::Binary(op, left, right) => {
                let left = self.expr(left)?;
                let right = self.expr(right)?;
                Ok(format!("({} {left} {right})", operator(*op)))
            }
            Expr::Call(name, args) => {
                let head = self.reference(name)?;
                let mut parts = Vec::new();
                for arg in args {
                    parts.push(self.expr(arg)?);
                }
                Ok(format!("({head} {})", parts.join(" ")))
            }
            Expr::Let(name, value, body) => {
                let value = self.expr(value)?;
                let canonical = format!("l{}", self.locals.len());
                self.locals.push((name.clone(), canonical.clone()));
                let inner = self.expr(body);
                self.locals.pop();
                Ok(format!("(let {canonical} = {value} {})", inner?))
            }
            Expr::Index(inner, selectors) => {
                let inner = self.expr(inner)?;
                let mut parts = Vec::new();
                for sel in selectors {
                    parts.push(self.sel(sel)?);
                }
                Ok(format!("(index {inner} {})", parts.join(" ")))
            }
        }
    }

    /// 绑定名查找：`let` 绑定 → 形参 → 命名轴。都不是就是未定义名字（不猜）。
    fn variable(&mut self, name: &str) -> Result<String, FormulaError> {
        if let Some((_, canonical)) = self.locals.iter().rev().find(|(bound, _)| bound == name) {
            return Ok(format!("local({canonical})"));
        }
        if let Some(index) = self.params.get(name) {
            return Ok(format!("p{index}"));
        }
        // 轴名在签名渲染时就登记过；这里只查，不再编号（否则顺序会随体里的写法漂）。
        if let Some(axis) = self.axes.get(name) {
            let axis = axis.clone();
            return Ok(format!("axis({axis})"));
        }
        Err(unknown(name))
    }

    fn sel(&mut self, sel: &Sel) -> Result<String, FormulaError> {
        match sel {
            Sel::At(inner) => {
                let text = self.expr(inner)?;
                Ok(format!("at({text})"))
            }
            Sel::Range(start, end) => {
                let left = match start {
                    Some(inner) => self.expr(inner)?,
                    None => "_".to_string(),
                };
                let right = match end {
                    Some(inner) => self.expr(inner)?,
                    None => "_".to_string(),
                };
                Ok(format!("range({left},{right})"))
            }
        }
    }
}

fn unknown(name: &str) -> FormulaError {
    FormulaError::new(
        "unknown_name",
        usize::MAX,
        format!("引用了未绑定的名字 `{name}`；形参 / 命名轴 / `let` 绑定里都没有它"),
    )
}

/// 既约分数的稳定写法：`numer/denom`（`BigRational` 内部已约分）。
fn ratio(power: &BigRational) -> String {
    format!("{}/{}", power.numer(), power.denom())
}

/// 二元算子的规范符号（语言层的名字，不是算子名）。
fn operator(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "add",
        BinOp::Sub => "sub",
        BinOp::Mul => "mul",
        BinOp::Div => "div",
        BinOp::ElementMul => "element_mul",
        BinOp::Lt => "lt",
        BinOp::Le => "le",
        BinOp::Gt => "gt",
        BinOp::Ge => "ge",
        BinOp::Eq => "eq",
        BinOp::Ne => "ne",
    }
}
