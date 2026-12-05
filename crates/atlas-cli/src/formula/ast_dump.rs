//! `atlas formula ast`：把 `.atlas` 源解析成**表达式树**并输出 JSON。
//!
//! 与 `atlas formula check` 的分工：`check` 回答「这批源能不能编译」，
//! 这里回答「编译器看到的树是什么形状」。清单生成器与覆盖台账需要的是结构，
//! 不是整行文本——正则搬得动字符串，搬不动树。
//!
//! 只读：解析后立刻序列化，不做类型检查、不求值、不碰公式库。

use atlas_formula::ast::{
    Attr, AttrValue, Base, BinOp, Declare, Expr, Formula, Param, Rank, Sel, Ty, UnitExpr,
};
use atlas_formula::parser::{parse_items, Item};

use crate::{jsonio, Args, Fault};

/// AST JSON 的形状版本。字段只增不改：消费方按 `schema` 认版本，
/// 新增节点种类不会把旧读者弄坏。
const AST_SCHEMA: &str = "atlas.formula/ast/1";

/// `atlas formula ast <公式.atlas> [--json] [--out <AST.json>]`。
pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    for flag in args.flags.keys() {
        if flag != "out" {
            return Err(Fault::Usage(format!("未知参数 --{flag}")));
        }
    }
    let path = args.at(0, "公式源")?;
    if args.positional.len() > 1 {
        return Err(Fault::Usage(
            "ast 一次只解析一份公式源（多条请逐份调用）".to_string(),
        ));
    }
    let source = std::fs::read_to_string(path)
        .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    let items =
        parse_items(&source).map_err(|error| Fault::Runtime(format!("{path} 解析失败：{error}")))?;
    let document = document_json(path, &items);
    if args.switch("json") || args.flag("out").is_some() {
        jsonio::emit(&args, &document)?;
        return Ok(());
    }
    summarise(path, &items);
    Ok(())
}

/// 整份源的 JSON 文档。
fn document_json(path: &str, items: &[Item]) -> serde_json::Value {
    serde_json::json!({
        "schema": AST_SCHEMA,
        "source": path,
        "items": items.iter().map(item_json).collect::<Vec<_>>(),
    })
}

/// 人类可读摘要：每行一条顶层项 + 节点计数。
fn summarise(path: &str, items: &[Item]) {
    let mut formulas = 0usize;
    let mut declares = 0usize;
    let mut nodes = 0usize;
    for item in items {
        match item {
            Item::Formula(formula) => {
                formulas += 1;
                let count = node_count(&formula.body);
                nodes += count;
                println!(
                    "formula {}({}) -> {}  节点 {count}",
                    formula.name,
                    param_labels(&formula.params),
                    formula.ret.label(),
                );
            }
            Item::Declare(declare) => {
                declares += 1;
                println!(
                    "declare {}({}) -> {}",
                    declare.name,
                    param_labels(&declare.params),
                    declare.ret.label(),
                );
            }
        }
    }
    println!("[ok] {path}：{formulas} 条公式 / {declares} 条声明，表达式节点 {nodes}");
}

fn param_labels(params: &[Param]) -> String {
    params
        .iter()
        .map(|param| format!("{}: {}", param.name, param.ty.label()))
        .collect::<Vec<_>>()
        .join(", ")
}

fn item_json(item: &Item) -> serde_json::Value {
    match item {
        Item::Formula(formula) => formula_json(formula),
        Item::Declare(declare) => declare_json(declare),
    }
}

fn formula_json(formula: &Formula) -> serde_json::Value {
    serde_json::json!({
        "kind": "formula",
        "name": formula.name,
        "pos": pos_json(formula.pos),
        "params": params_json(&formula.params),
        "ret": ty_json(&formula.ret),
        "same_quantity": formula.same_quantity,
        "attrs": attrs_json(&formula.attrs),
        "body": expr_json(&formula.body),
    })
}

fn declare_json(declare: &Declare) -> serde_json::Value {
    serde_json::json!({
        "kind": "declare",
        "name": declare.name,
        "params": params_json(&declare.params),
        "ret": ty_json(&declare.ret),
        "same_quantity": declare.same_quantity,
        "attrs": attrs_json(&declare.attrs),
    })
}

/// 源位置；程序化构造的公式没有位置，写 `null` 而不是编一个偏移。
fn pos_json(pos: usize) -> serde_json::Value {
    if pos == usize::MAX {
        serde_json::Value::Null
    } else {
        serde_json::json!(pos)
    }
}

fn params_json(params: &[Param]) -> Vec<serde_json::Value> {
    params
        .iter()
        .map(|param| {
            serde_json::json!({
                "name": param.name,
                "ty": ty_json(&param.ty),
            })
        })
        .collect()
}

fn ty_json(ty: &Ty) -> serde_json::Value {
    serde_json::json!({
        "label": ty.label(),
        "base": base_json(&ty.base),
        "rank": rank_json(ty.rank),
        "axes": ty.axes,
    })
}

/// 单位一侧：`named`（具名单位）/ `var`（单位变量）/ `expr`（单位乘除式）。
/// `dimension` 是代数规范形（`UnitExpr::label()`），调用方不必再实现一遍单位代数；
/// `name` 才是源里写的那个标签，两者不互相替代。
fn base_json(base: &Base) -> serde_json::Value {
    match base {
        Base::Named(unit) => serde_json::json!({
            "kind": "named",
            "name": unit.as_str(),
            "dimension": UnitExpr::of(unit).label(),
        }),
        Base::Var(name) => serde_json::json!({
            "kind": "var",
            "name": name,
            "dimension": UnitExpr::var(name).label(),
        }),
        Base::Expr(expr) => serde_json::json!({
            "kind": "expr",
            "name": serde_json::Value::Null,
            "dimension": expr.label(),
        }),
    }
}

fn rank_json(rank: Rank) -> serde_json::Value {
    let (kind, arity) = match rank {
        Rank::Scalar => ("scalar", 0usize),
        Rank::Vector => ("vector", 1),
        Rank::Matrix => ("matrix", 2),
        Rank::Tensor(arity) => ("tensor", arity),
    };
    serde_json::json!({ "kind": kind, "arity": arity })
}

fn attrs_json(attrs: &[Attr]) -> Vec<serde_json::Value> {
    attrs
        .iter()
        .map(|attr| match &attr.value {
            AttrValue::Text(text) => serde_json::json!({
                "name": attr.name,
                "text": text,
            }),
            AttrValue::Bare => serde_json::json!({
                "name": attr.name,
                "text": serde_json::Value::Null,
            }),
        })
        .collect()
}

fn expr_json(expr: &Expr) -> serde_json::Value {
    match expr {
        // 词法层已拒绝非有限 f64（`lexer::number`），所以这里不需要「NaN 怎么写」的分支。
        Expr::Number(value, raw) => {
            serde_json::json!({ "kind": "number", "value": value, "raw": raw })
        }
        Expr::Var(name) => serde_json::json!({ "kind": "var", "name": name }),
        Expr::Neg(arg) => serde_json::json!({ "kind": "neg", "arg": expr_json(arg) }),
        Expr::Binary(op, left, right) => serde_json::json!({
            "kind": "binary",
            "op": binop_name(*op),
            "left": expr_json(left),
            "right": expr_json(right),
        }),
        Expr::Call(name, args) => serde_json::json!({
            "kind": "call",
            "fn": name,
            "args": args.iter().map(expr_json).collect::<Vec<_>>(),
        }),
        Expr::Let(name, value, body) => serde_json::json!({
            "kind": "let",
            "name": name,
            "value": expr_json(value),
            "body": expr_json(body),
        }),
        Expr::Index(base, sels) => serde_json::json!({
            "kind": "index",
            "base": expr_json(base),
            "sels": sels.iter().map(sel_json).collect::<Vec<_>>(),
        }),
    }
}

fn sel_json(sel: &Sel) -> serde_json::Value {
    match sel {
        Sel::At(index) => serde_json::json!({ "kind": "at", "value": expr_json(index) }),
        Sel::Range(from, to) => serde_json::json!({
            "kind": "range",
            "from": from.as_ref().map(|bound| expr_json(bound)),
            "to": to.as_ref().map(|bound| expr_json(bound)),
        }),
    }
}

fn binop_name(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::ElementMul => ".*",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
    }
}

fn node_count(expr: &Expr) -> usize {
    match expr {
        Expr::Number(..) | Expr::Var(_) => 1,
        Expr::Neg(arg) => 1 + node_count(arg),
        Expr::Binary(_, left, right) => 1 + node_count(left) + node_count(right),
        Expr::Call(_, args) => 1 + args.iter().map(node_count).sum::<usize>(),
        Expr::Let(_, value, body) => 1 + node_count(value) + node_count(body),
        Expr::Index(base, sels) => {
            1 + node_count(base)
                + sels
                    .iter()
                    .map(|sel| match sel {
                        Sel::At(index) => node_count(index),
                        Sel::Range(from, to) => {
                            from.as_ref().map_or(0, |bound| node_count(bound))
                                + to.as_ref().map_or(0, |bound| node_count(bound))
                        }
                    })
                    .sum::<usize>()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_is_structural_not_a_line_of_text() {
        let source = "formula ratio_of<u>(x: u[], n: scalar) -> u = sum(x) / n";
        let items = parse_items(source).expect("样例必须能解析");
        assert_eq!(items.len(), 1);
        let document = document_json("<inline>", &items);
        let body = &document["items"][0]["body"];
        assert_eq!(body["kind"], "binary");
        assert_eq!(body["op"], "/");
        assert_eq!(body["left"]["kind"], "call");
        assert_eq!(body["left"]["fn"], "sum");
        assert_eq!(body["left"]["args"][0]["name"], "x");
        assert_eq!(body["right"]["kind"], "var");
        assert_eq!(document["items"][0]["params"][0]["ty"]["rank"]["kind"], "vector");
        assert_eq!(document["items"][0]["params"][0]["ty"]["axes"][0], "");
        let Item::Formula(formula) = &items[0] else {
            panic!("样例是 formula，不是 declare");
        };
        assert_eq!(node_count(&formula.body), 4);
    }
}
