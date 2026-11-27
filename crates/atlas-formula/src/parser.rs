//! 语法分析：token → AST。

use atlas_core::Unit;

use crate::ast::{
    Attr, AttrValue, Base, BinOp, Declare, Expr, Formula, Param, Rank, Sel, Ty, UnitExpr,
    UNDECLARED_UNIT,
};
use crate::lexer::{lex, Spanned, Tok};
use crate::FormulaError;

/// 一个顶层声明项：一条公式，或一条声明-only 记录。
#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    /// `formula …`。
    Formula(Formula),
    /// `declare …`。
    Declare(Declare),
}

/// 解析源文件里的全部**公式**（忽略 `declare` 记录，保持旧签名不变）。
pub fn parse_all(source: &str) -> Result<Vec<Formula>, FormulaError> {
    Ok(parse_items(source)?
        .into_iter()
        .filter_map(|item| match item {
            Item::Formula(formula) => Some(formula),
            Item::Declare(_) => None,
        })
        .collect())
}

/// 解析源文件里的全部顶层项（公式与声明记录）。
pub fn parse_items(source: &str) -> Result<Vec<Item>, FormulaError> {
    let tokens = lex(source)?;
    let mut parser = Parser { tokens, index: 0 };
    let mut out = Vec::new();
    while !parser.at_eof() {
        out.push(parser.item()?);
    }
    Ok(out)
}

/// 解析唯一一条公式；多于一条时报语法错。
pub fn parse_one(source: &str) -> Result<Formula, FormulaError> {
    let mut formulas = parse_all(source)?;
    if formulas.len() != 1 {
        return Err(FormulaError::new(
            "syntax",
            usize::MAX,
            format!("期望恰好一条公式，收到 {} 条", formulas.len()),
        ));
    }
    Ok(formulas.remove(0))
}

struct Parser {
    tokens: Vec<Spanned>,
    index: usize,
}

impl Parser {
    fn at_eof(&self) -> bool {
        matches!(self.peek(), Tok::Eof)
    }

    fn peek(&self) -> &Tok {
        &self.tokens[self.index].tok
    }

    fn pos(&self) -> usize {
        self.tokens[self.index].pos
    }

    fn bump(&mut self) -> Spanned {
        let token = self.tokens[self.index].clone();
        self.index = (self.index + 1).min(self.tokens.len() - 1);
        token
    }

    fn eat(&mut self, wanted: &Tok) -> bool {
        if self.peek() == wanted {
            self.bump();
            true
        } else {
            false
        }
    }

    fn expect(&mut self, wanted: &Tok, what: &str) -> Result<(), FormulaError> {
        if self.eat(wanted) {
            Ok(())
        } else {
            Err(FormulaError::new(
                "syntax",
                self.pos(),
                format!("这里需要{what}，收到 `{}`", token_label(self.peek())),
            ))
        }
    }

    fn ident(&mut self, what: &str) -> Result<String, FormulaError> {
        let pos = self.pos();
        match self.bump().tok {
            Tok::Ident(name) => Ok(name),
            other => Err(FormulaError::new(
                "syntax",
                pos,
                format!("这里需要{what}，收到 `{}`", token_label(&other)),
            )),
        }
    }

    /// 顶层项：`formula` 或 `declare`。
    fn item(&mut self) -> Result<Item, FormulaError> {
        let pos = self.pos();
        let keyword = self.ident("顶层关键字 `formula` 或 `declare`")?;
        match keyword.as_str() {
            "formula" => Ok(Item::Formula(self.formula_body(pos)?)),
            "declare" => Ok(Item::Declare(self.declare_body(pos)?)),
            other => Err(FormulaError::new(
                "syntax",
                pos,
                format!("顶层项必须以 `formula` 或 `declare` 开头，收到 `{other}`"),
            )),
        }
    }

    /// `formula <signature> @attrs = <body>`（关键字已消费）。
    fn formula_body(&mut self, pos: usize) -> Result<Formula, FormulaError> {
        let name = self.ident("公式名")?;
        let (params, ret, same_quantity) = self.signature()?;
        let attrs = self.attrs()?;
        self.expect(&Tok::Eq, "`=`")?;
        let body = self.expr()?;
        let _ = self.eat(&Tok::Semicolon);
        Ok(Formula {
            name,
            pos,
            params,
            ret,
            same_quantity,
            attrs,
            body,
        })
    }

    /// `declare <signature> @attrs`（关键字已消费；没有公式体）。
    fn declare_body(&mut self, _pos: usize) -> Result<Declare, FormulaError> {
        let name = self.ident("声明名")?;
        let (params, ret, same_quantity) = self.signature()?;
        let attrs = self.attrs()?;
        let _ = self.eat(&Tok::Semicolon);
        Ok(Declare {
            name,
            params,
            ret,
            same_quantity,
            attrs,
        })
    }

    /// 共享签名：可选类型参数 `<u,…>`、参数表、`-> 返回类型`、可选 `same_quantity`。
    fn signature(&mut self) -> Result<(Vec<Param>, Ty, bool), FormulaError> {
        let mut type_params: Vec<String> = Vec::new();
        if self.eat(&Tok::Lt) {
            loop {
                let param = self.ident("类型参数")?;
                if type_params.contains(&param) {
                    return Err(FormulaError::new(
                        "syntax",
                        self.pos(),
                        format!("类型参数 `{param}` 重复声明"),
                    ));
                }
                type_params.push(param);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::Gt, "`>`")?;
        }
        self.expect(&Tok::LParen, "`(`")?;
        let mut params = Vec::new();
        if !matches!(self.peek(), Tok::RParen) {
            loop {
                let param_name = self.ident("参数名")?;
                self.expect(&Tok::Colon, "`:`")?;
                let ty = self.ty(&type_params)?;
                params.push(Param {
                    name: param_name,
                    ty,
                });
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
        }
        self.expect(&Tok::RParen, "`)`")?;
        self.expect(&Tok::Arrow, "`->`")?;
        let ret = self.ty(&type_params)?;
        // 可选的身份声明：`... -> ratio same_quantity …`。
        let same_quantity = if matches!(self.peek(), Tok::Ident(name) if name == "same_quantity") {
            self.bump();
            true
        } else {
            false
        };
        Ok((params, ret, same_quantity))
    }

    /// 属性列表：`@name` 或 `@name=value`，可重复；`value` 是字符串、标识符或数字。
    fn attrs(&mut self) -> Result<Vec<Attr>, FormulaError> {
        let mut attrs = Vec::new();
        while self.eat(&Tok::At) {
            let name = self.ident("属性名")?;
            let value = if self.eat(&Tok::Eq) {
                match self.bump().tok {
                    Tok::Str(text) => AttrValue::Text(text),
                    Tok::Ident(word) => AttrValue::Text(word),
                    Tok::Number(number) => AttrValue::Text(number.to_string()),
                    other => {
                        return Err(FormulaError::new(
                            "syntax",
                            self.pos(),
                            format!(
                                "属性 `{name}` 的值需要字符串、标识符或数字，收到 `{}`",
                                token_label(&other)
                            ),
                        ))
                    }
                }
            } else {
                AttrValue::Bare
            };
            attrs.push(Attr { name, value });
        }
        Ok(attrs)
    }

    /// 类型 = 单位表达式 + 秩 + 命名轴：
    /// `u`（秩 0）、`u[]`（秩 1 匿名）、`u[t]`（秩 1 命名轴 t）、`u[,]`（秩 2 匿名）、
    /// `u[t,d]`（秩 2 命名）、`u[a,b,c]` / `u[,,]`（秩 3）。
    ///
    /// 括号里每个槽位要么为空（匿名轴），要么是一个标识符（命名轴的名字）。
    /// 秩 ≥ 3 从语法层解禁：更高的秩是合法的声明，绝不由展平或重塑得到。
    fn ty(&mut self, type_params: &[String]) -> Result<Ty, FormulaError> {
        let base = self.unit_expr(type_params)?;
        if !self.eat(&Tok::LBracket) {
            return Ok(Ty::anonymous(base, Rank::Scalar));
        }
        let mut axes: Vec<String> = Vec::new();
        // 括号里至少一条槽位：`u[]` = 1 条匿名轴，`u[,]` = 2 条，`u[t,d]` = 2 条命名。
        loop {
            // 槽位：空（下一个 token 是 `,` 或 `]`）或标识符。
            let name = match self.peek() {
                Tok::Ident(axis) => {
                    let axis = axis.clone();
                    self.bump();
                    axis
                }
                Tok::Comma | Tok::RBracket => String::new(),
                other => {
                    return Err(FormulaError::new(
                        "syntax",
                        self.pos(),
                        format!(
                            "类型的轴槽位只能是空（匿名轴）或标识符（命名轴），收到 `{}`",
                            token_label(other)
                        ),
                    ))
                }
            };
            if !name.is_empty() && axes.iter().any(|previous| previous == &name) {
                return Err(FormulaError::new(
                    "syntax",
                    self.pos(),
                    format!("类型 `{}` 里命名轴 `{name}` 重复声明", base_label(&base)),
                ));
            }
            if type_params.iter().any(|param| param == &name) && !name.is_empty() {
                return Err(FormulaError::new(
                    "syntax",
                    self.pos(),
                    format!(
                        "命名轴 `{name}` 与类型参数同名；轴名请另取，避免和 `u` 这类单位变量混淆"
                    ),
                ));
            }
            axes.push(name);
            if !self.eat(&Tok::Comma) {
                break;
            }
        }
        self.expect(&Tok::RBracket, "`]`")?;
        let rank = Rank::from_arity(axes.len()).ok_or_else(|| {
            FormulaError::new("syntax", self.pos(), "类型的维数无法构成秩")
        })?;
        Ok(Ty::new(base, rank, axes))
    }

    fn unit_expr(&mut self, type_params: &[String]) -> Result<Base, FormulaError> {
        let mut base = self.unit_factor(type_params)?;
        while matches!(self.peek(), Tok::Star | Tok::Slash) {
            let divide = self.eat(&Tok::Slash);
            if !divide {
                self.expect(&Tok::Star, "`*`")?;
            }
            let right = self.unit_factor(type_params)?;
            let left_dim = base_dimension(&base);
            let right_dim = base_dimension(&right);
            base = Base::Expr(if divide {
                left_dim.div(&right_dim)
            } else {
                left_dim.mul(&right_dim)
            });
        }
        Ok(base)
    }

    fn unit_factor(&mut self, type_params: &[String]) -> Result<Base, FormulaError> {
        if self.eat(&Tok::LParen) {
            let inner = self.unit_expr(type_params)?;
            self.expect(&Tok::RParen, "`)`")?;
            return Ok(inner);
        }
        let name = self.ident("类型")?;
        if name == "sqrt" && self.eat(&Tok::LParen) {
            let inner = self.unit_expr(type_params)?;
            self.expect(&Tok::RParen, "`)`")?;
            return Ok(Base::Expr(base_dimension(&inner).sqrt()));
        }
        if type_params.iter().any(|param| param == &name) {
            return Ok(Base::Var(name));
        }
        // `unknown` 是**缺单位声明**的规范记号，不是开放单位名：它落成
        // `Base::Expr(UnitExpr::unknown())`，因此不走具名单位的身份比对，
        // 统一算法也不会把它绑定成某个实际单位（缺事实不冒充一致）。
        if name == UNDECLARED_UNIT {
            return Ok(Base::Expr(UnitExpr::unknown()));
        }
        // 没声明成类型参数的名字按开放单位名处理。
        Ok(Base::Named(Unit::from_name(&name)))
    }

    fn expr(&mut self) -> Result<Expr, FormulaError> {
        // `let <ident> = <expr> in <expr>`：绑定只在体内可见（表达式作用域）。
        if matches!(self.peek(), Tok::Ident(name) if name == "let") {
            let pos = self.pos();
            self.bump();
            let name = self.ident("`let` 绑定的名字")?;
            self.expect(&Tok::Eq, "`=`")?;
            let value = self.comparison()?;
            if !matches!(self.peek(), Tok::Ident(word) if word == "in") {
                return Err(FormulaError::new(
                    "syntax",
                    self.pos(),
                    format!(
                        "`let {name} = …` 之后需要关键字 `in`（位置 {pos} 起的是 let 表达式）"
                    ),
                ));
            }
            self.bump();
            let body = self.expr()?;
            return Ok(Expr::Let(name, Box::new(value), Box::new(body)));
        }
        self.comparison()
    }

    /// 比较：结合得比加法更松；两侧都是加法表达式。
    fn comparison(&mut self) -> Result<Expr, FormulaError> {
        let mut left = self.additive()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                Tok::EqEq => BinOp::Eq,
                Tok::Ne => BinOp::Ne,
                _ => break,
            };
            self.bump();
            let right = self.additive()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn additive(&mut self) -> Result<Expr, FormulaError> {
        let mut left = self.multiplicative()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let right = self.multiplicative()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn multiplicative(&mut self) -> Result<Expr, FormulaError> {
        let mut left = self.unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::DotStar => BinOp::ElementMul,
                _ => break,
            };
            self.bump();
            let right = self.unary()?;
            left = Expr::Binary(op, Box::new(left), Box::new(right));
        }
        Ok(left)
    }

    fn unary(&mut self) -> Result<Expr, FormulaError> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Neg(Box::new(self.unary()?)));
        }
        self.primary()
    }

    fn primary(&mut self) -> Result<Expr, FormulaError> {
        let pos = self.pos();
        match self.bump().tok {
            Tok::Number(value) => Ok(Expr::Number(value)),
            Tok::LParen => {
                let inner = self.expr()?;
                self.expect(&Tok::RParen, "`)`")?;
                self.postfix(inner)
            }
            Tok::Ident(name) => {
                if !self.eat(&Tok::LParen) {
                    return self.postfix(Expr::Var(name));
                }
                let mut args = Vec::new();
                if !matches!(self.peek(), Tok::RParen) {
                    loop {
                        args.push(self.expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                }
                self.expect(&Tok::RParen, "`)`")?;
                self.postfix(Expr::Call(name, args))
            }
            other => Err(FormulaError::new(
                "syntax",
                pos,
                format!("这里需要一个表达式，收到 `{}`", token_label(&other)),
            )),
        }
    }

    /// 后缀索引 / 切片：`x[0]`、`x[2:5]`、`x[:]`、`x[:, 3]`。
    ///
    /// 每个选择器按声明顺序作用于一条轴：`At` 移除该轴，`Range` 保留该轴；
    /// 未写到的尾部轴默认整条保留（`x[0]` 取矩阵的第一维）。
    /// 索引是数字 / 表达式，不是轴名——轴名只作为归约 / 缩并的参数出现。
    fn postfix(&mut self, mut expr: Expr) -> Result<Expr, FormulaError> {
        while matches!(self.peek(), Tok::LBracket) {
            self.bump();
            let mut sels = Vec::new();
            if matches!(self.peek(), Tok::RBracket) {
                return Err(FormulaError::new(
                    "syntax",
                    self.pos(),
                    "索引 `x[]` 至少要有一个选择器；保留整条轴请写 `x[:]`",
                ));
            }
            loop {
                sels.push(self.selector()?);
                if !self.eat(&Tok::Comma) {
                    break;
                }
            }
            self.expect(&Tok::RBracket, "`]`")?;
            expr = Expr::Index(Box::new(expr), sels);
        }
        Ok(expr)
    }

    fn selector(&mut self) -> Result<Sel, FormulaError> {
        if matches!(self.peek(), Tok::Colon) {
            self.bump();
            let high = if self.at_selector_end() {
                None
            } else {
                Some(self.comparison()?)
            };
            return Ok(Sel::Range(None, high));
        }
        let start = self.comparison()?;
        if self.eat(&Tok::Colon) {
            let high = if self.at_selector_end() {
                None
            } else {
                Some(self.comparison()?)
            };
            return Ok(Sel::Range(Some(start), high));
        }
        Ok(Sel::At(start))
    }

    fn at_selector_end(&self) -> bool {
        matches!(self.peek(), Tok::Comma | Tok::RBracket)
    }
}

fn base_label(base: &Base) -> String {
    match base {
        Base::Named(unit) => unit.as_str().to_string(),
        Base::Var(name) => name.clone(),
        Base::Expr(expr) => expr.label(),
    }
}

fn base_dimension(base: &Base) -> UnitExpr {
    match base {
        Base::Named(unit) => UnitExpr::of(unit),
        Base::Var(name) => UnitExpr::var(name),
        Base::Expr(expr) => expr.clone(),
    }
}

fn token_label(token: &Tok) -> String {
    match token {
        Tok::Ident(name) => name.clone(),
        Tok::Number(value) => value.to_string(),
        Tok::LParen => "(".to_string(),
        Tok::RParen => ")".to_string(),
        Tok::LBracket => "[".to_string(),
        Tok::RBracket => "]".to_string(),
        Tok::Comma => ",".to_string(),
        Tok::Colon => ":".to_string(),
        Tok::Arrow => "->".to_string(),
        Tok::Eq => "=".to_string(),
        Tok::Semicolon => ";".to_string(),
        Tok::Plus => "+".to_string(),
        Tok::Minus => "-".to_string(),
        Tok::Star => "*".to_string(),
        Tok::DotStar => ".*".to_string(),
        Tok::Slash => "/".to_string(),
        Tok::Lt => "<".to_string(),
        Tok::Le => "<=".to_string(),
        Tok::Ge => ">=".to_string(),
        Tok::EqEq => "==".to_string(),
        Tok::Ne => "!=".to_string(),
        Tok::Gt => ">".to_string(),
        Tok::At => "@".to_string(),
        Tok::Str(text) => format!("\"{text}\""),
        Tok::Eof => "文件结束".to_string(),
    }
}
