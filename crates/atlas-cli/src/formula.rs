//! `atlas formula`：工程公式编译器的入口。
//!
//! 公式是数据（`.atlas` 源），不是 Rust 分支；这里做「列出已编译公式」、
//! 「编译一份公式源并报告结果」、「核对生产者的折叠量归属表」，以及
//! 标量精确有理求值（`eval`）。f64 数值域的执行面在 `atlas compute run` 里。

use crate::args::print_help;
use crate::{Args, Fault};
mod ast_dump;
mod certgen;
mod eval;
mod survey;

/// Python 生产者侧的 L2 折叠量归属表。
///
/// **同一份物理文件**：Rust 侧编译期嵌入读取，不复制、不另立来源（PY-7）。
/// 这份表声明「Python 要折的每个量用库里哪条公式、端口叫什么」；以前只有
/// Python 读它、公式库的所有者（Rust）反而不知道，公式一改名就会在运行时才炸。
/// 现在 `atlas formula verify-registry` 让它成为 Rust 侧可核对的事实。
const SUMMARY_FORMULAS_JSON: &str =
    include_str!("../../../atlas_runtime/data/summary_formulas.json");

const USAGE: &str = "用法：
  atlas formula survey <具名签名.json> [--limit N] [--out <报告.json>]
        从公式真实类型查哪些可实例化；兼容不代表同一估计量。未查与不兼容分列。
  atlas formula list [--json]
        列出随二进制分发的工程公式（名字 / 参数类型 / 返回类型）
  atlas formula check <公式.atlas> [--json]
        编译一份公式源：语法、单位、类型、元数、与现有公式库的冲突
  atlas formula ast <公式.atlas> [--json] [--out <AST.json>]
        解析成表达式树并输出 JSON（不检查类型、不求值）：节点按 kind 分
        number / var / neg / binary / call / let / index；单位另带代数规范形
  atlas formula pack <公式.atlas>… [--json]
        把一组公式源组织成一个单元：去重、编译、列出本地公式、给出内容摘要
        摘要与计算包结果里的 local_formulas_digest 同算法，可直接对照
  atlas formula verify-registry [归属表.json] [--json]
        核对折叠量归属表：公式是否已分发、端口名是否与公式形参一致
        不给路径则核对编译期嵌入的那一份（atlas_runtime/data/summary_formulas.json）
        退出码：0 通过 / 1 编译或核对失败 / 2 用法错
  atlas formula cert --out <证书目录> [--json]
        生成公式证书（Lean 模块）：类型 / 多点精确求值 / 包络宽度 / 导数四支柱；
        不可镜像的公式如实记缺口；证书编译由内核独立复核
  atlas formula eval <公式名> <参数=有理数>… [--file <公式.atlas>] [--json] [--out <结果.json>]
        标量精确有理求值：字面量按源文本进值（0.1 就是 1/10），四则与比较精确闭合；
        超越运算只在结果精确可表时有值，否则点名不可精确表达（不近似、不取样）
        值写法：3 / -2.5 / .25 / 1e-3 / 3/4；f64 数值域的执行面在 atlas compute run
        退出码：0 有精确值 / 1 不可精确表达或运行失败 / 2 用法错";

/// `atlas formula` 的入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "list" => list(&argv[1..]),
        "ast" => ast_dump::run(&argv[1..]),
        "survey" => survey::run(&argv[1..]),
        "check" => check(&argv[1..]),
        "pack" => pack(&argv[1..]),
        "eval" => eval::run(&argv[1..]),
        "cert" => certgen::run(&argv[1..]),
        "verify-registry" => verify_registry(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 formula 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

/// 单位一侧的**结构**：`named`（具名单位，含刚打上的无量纲标签）、`var`（单位变量，
/// 由实参绑定）、`expr`（单位乘除式，机械解析不出唯一单位，要调用方自己声明）。
fn unit_form(base: &atlas_formula::ast::Base) -> serde_json::Value {
    match base {
        atlas_formula::ast::Base::Named(unit) => {
            serde_json::json!({"kind": "named", "name": unit.as_str()})
        }
        atlas_formula::ast::Base::Var(name) => {
            serde_json::json!({"kind": "var", "name": name})
        }
        atlas_formula::ast::Base::Expr(_) => serde_json::json!({"kind": "expr", "name": null}),
    }
}

pub(crate) fn signatures() -> Vec<serde_json::Value> {
    let library = atlas_formula::library();
    library
        .names()
        .filter_map(|name| library.get(name))
        .map(|compiled| {
            serde_json::json!({
                "name": compiled.formula.name,
                "params": compiled
                    .signature
                    .params
                    .iter()
                    .map(atlas_formula::ast::Ty::label)
                    .collect::<Vec<_>>(),
                "ret": compiled.signature.ret.label(),
                // 结构化的单位一侧：调用方（`atlas_runtime/ir_eval.py`）要靠它决定 IR 文档
                // 输出端口的单位。只给展示串 `ret` 的话，Python 就得猜「哪个名字是单位变量」
                // —— 猜错一个绑定就是一个假读数，而这里编译器本来就知道答案，不该往外推。
                "param_forms": compiled
                    .signature
                    .params
                    .iter()
                    .map(|param| unit_form(&param.base))
                    .collect::<Vec<_>>(),
                "ret_form": unit_form(&compiled.signature.ret.base),
                // 定义的**内容摘要**（规范形文本算出来的 `sha256:…`）。为什么要一起给：
                // 比较链路认的是定义摘要而不是名字（设计 §2.3 / `atlas_core::estimator_admission`），
                // 而摘要只能由看得见公式库的一侧算 —— 在这里给一个键，生产者（含 Python）
                // 就不必自己抄一份哈希或第二套规范化，两个生产者盖的是同一个值。
                "digest": atlas_formula::normalize::definition_digest(&compiled.formula.name)
                    .map(str::to_string),
            })
        })
        .collect()
}

fn list(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let rows = signatures();
    if args.switch("json") {
        let text = serde_json::to_string_pretty(&serde_json::json!({ "formulas": rows }))
            .map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
        return Ok(());
    }
    for row in &rows {
        println!(
            "{}\t({}) -> {}",
            row["name"].as_str().unwrap_or(""),
            row["params"]
                .as_array()
                .map(|items| items
                    .iter()
                    .filter_map(|item| item.as_str())
                    .collect::<Vec<_>>()
                    .join(", "))
                .unwrap_or_default(),
            row["ret"].as_str().unwrap_or("")
        );
    }
    Ok(())
}

fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "公式源")?;
    let source = std::fs::read_to_string(path)
        .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
    // 用户的公式源与随二进制分发的库一起编译：新公式可以引用既有公式，
    // 重名则按「公式重复定义」拒绝。
    match atlas_compute::compile_formula_sources(&[source.as_str()]) {
        Ok(_) => {
            if args.switch("json") {
                println!("{}", serde_json::json!({"ok": true, "path": path}));
            } else {
                println!("[ok] {path}：公式源通过编译");
            }
            Ok(())
        }
        Err(error) => {
            if args.switch("json") {
                println!(
                    "{}",
                    serde_json::json!({
                        "ok": false,
                        "path": path,
                        "kind": error.kind,
                        "pos": error.pos,
                        "message": error.message,
                    })
                );
            } else {
                println!("[fail] {path}：{error}");
            }
            Err(Fault::Runtime(format!("公式源未通过编译：{error}")))
        }
    }
}

/// `atlas formula pack`：把一组 `.atlas` 源组织成**可校验、可摘要**的单元。
///
/// 这是「公式的组织方」在 CLI 上的入口：Python 侧把表达式写成文件，由这里
/// 统一去重、编译、列出新增公式并给出内容摘要。计算包的 `local_formulas`
/// 直接使用同一批源，结果里的 `local_formulas_digest` 与本命令的 `digest`
/// 同算法 —— 两边可以直接对照，不需要谁再实现一遍。
///
/// 去重按**文本内容**而不是文件名：同一份源换个文件名不该被编译两次。
fn pack(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    if args.positional.is_empty() {
        return Err(Fault::Usage(
            "pack 需要至少一份 `.atlas` 公式源\n用法：atlas formula pack <公式.atlas>… [--json]"
                .to_string(),
        ));
    }
    let mut texts: Vec<String> = Vec::new();
    for path in &args.positional {
        let text = std::fs::read_to_string(path)
            .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?;
        texts.push(text);
    }
    let mut seen: std::collections::BTreeSet<&str> = std::collections::BTreeSet::new();
    let unique: Vec<&str> = texts
        .iter()
        .filter(|text| seen.insert(text.as_str()))
        .map(String::as_str)
        .collect();

    let library = atlas_compute::compile_formula_sources(&unique)
        .map_err(|error| Fault::Runtime(format!("公式源未通过编译：{error}")))?;
    let digest = atlas_compute::local_formulas_digest_of(&unique)
        .ok_or_else(|| Fault::Runtime("没有可编译的公式源".to_string()))?;

    // 只列**本次新增**的公式：随二进制分发的那些在 `formula list` 里已经能查。
    let shipped: std::collections::BTreeSet<&str> = atlas_formula::library().names().collect();
    let formulas: Vec<serde_json::Value> = library
        .names()
        .filter(|name| !shipped.contains(name))
        .filter_map(|name| library.get(name))
        .map(|compiled| {
            serde_json::json!({
                "name": compiled.formula.name,
                "params": compiled.signature.params.iter()
                    .map(atlas_formula::ast::Ty::label).collect::<Vec<_>>(),
                "ret": compiled.signature.ret.label(),
            })
        })
        .collect();

    if args.switch("json") {
        println!(
            "{}",
            serde_json::json!({
                "ok": true,
                "digest": digest,
                "sources": unique,
                "formulas": formulas,
            })
        );
    } else {
        println!(
            "[ok] {} 份源（去重后）/ {} 条新增公式，摘要 {digest}",
            unique.len(),
            formulas.len()
        );
        for row in &formulas {
            println!("  {}", row["name"].as_str().unwrap_or(""));
        }
    }
    Ok(())
}

/// 归属表 ↔ 随二进制分发的公式库：逐条核对公式是否存在、端口名是否与形参一致。
///
/// 只按两类事实判定，不认实验名、不认目录名：
/// * `section.name.formula` 必须能在编译进二进制的公式库里取到；
/// * `param` / `params` 必须与那条公式的形参**同名且同序**——Python 侧的
///   `ir_fold` 正是拿这些名字当 IR 端口，名字漂了 `compute run` 才会拒，
///   现在编译期就能发现。
fn registry_issues(text: &str) -> Result<(usize, Vec<String>), String> {
    let doc: serde_json::Value =
        serde_json::from_str(text).map_err(|err| format!("归属表不是合法 JSON：{err}"))?;
    let library = atlas_formula::library();
    let mut issues = Vec::new();
    let mut checked = 0usize;
    for section in ["folds", "online_folds"] {
        let Some(entries) = doc.get(section).and_then(serde_json::Value::as_object) else {
            issues.push(format!("归属表缺 {section} 段"));
            continue;
        };
        for (name, spec) in entries {
            // 段内的说明文字、形状事实条目不是公式归属，按结构跳过（不按名字判断）。
            let Some(obj) = spec.as_object() else { continue };
            let Some(formula) = obj.get("formula").and_then(serde_json::Value::as_str) else {
                continue;
            };
            checked += 1;
            let Some(compiled) = library.get(formula) else {
                issues.push(format!("{section}.{name} 指向未分发的公式 `{formula}`"));
                continue;
            };
            let actual: Vec<&str> = compiled
                .formula
                .params
                .iter()
                .map(|param| param.name.as_str())
                .collect();
            let declared: Vec<&str> = match obj.get("params") {
                Some(value) => value
                    .as_array()
                    .map(|items| items.iter().filter_map(serde_json::Value::as_str).collect())
                    .unwrap_or_default(),
                None => obj
                    .get("param")
                    .and_then(serde_json::Value::as_str)
                    .map(|port| vec![port])
                    .unwrap_or_default(),
            };
            if declared != actual {
                issues.push(format!(
                    "{section}.{name} 端口 {declared:?} 与公式 `{formula}` 形参 {actual:?} 不一致"
                ));
            }
        }
    }
    // 缺口登记不能过时：声明「还没有公式」的量若已有同名公式，说明表没跟上库。
    if let Some(needs) = doc.get("needs_formula").and_then(serde_json::Value::as_object) {
        for name in needs.keys() {
            if library.get(name).is_some() {
                issues.push(format!("needs_formula.{name} 已分发同名公式，缺口登记过时"));
            }
        }
    }
    Ok((checked, issues))
}

fn verify_registry(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    // 默认核对编译期嵌入的那一份（单来源）；显式给路径时核对任意归属表，
    // 让这条消费途径可被复算、可被验收，而不是只能对当前文件恒真通过。
    let explicit = argv.iter().find(|arg| !arg.starts_with('-')).cloned();
    let (source, text) = match explicit {
        Some(path) => (
            path.clone(),
            std::fs::read_to_string(&path)
                .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?,
        ),
        None => (
            "atlas_runtime/data/summary_formulas.json".to_string(),
            SUMMARY_FORMULAS_JSON.to_string(),
        ),
    };
    let (checked, issues) = registry_issues(&text).map_err(Fault::Runtime)?;
    let ok = issues.is_empty();
    if args.switch("json") {
        println!(
            "{}",
            serde_json::json!({
                "ok": ok,
                "source": source,
                "entries": checked,
                "issues": issues,
            })
        );
    } else if ok {
        println!("[ok] 归属表 {checked} 条折叠量全部指向已分发公式，端口名一致");
    } else {
        for issue in &issues {
            println!("[fail] {issue}");
        }
    }
    if ok {
        Ok(())
    } else {
        Err(Fault::Runtime(format!("归属表有 {} 条漂移", issues.len())))
    }
}

#[cfg(test)]
mod tests;
