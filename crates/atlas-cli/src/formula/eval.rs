//! `atlas formula eval`：公式在标量精确有理数上的求值入口。
//!
//! 与 `atlas compute run` 的分工：那里是 f64 数值域的执行面；这里数值域是
//! 精确有理数，字面量按源文本进值（`0.1` 就是 1/10），超越运算只在结果
//! 精确可表时有值，否则点名不可精确表达——不近似、不取样。这条链路与
//! 形式化包的 `SExpr.deval` 镜像，是证书生成（多点精确求值）的生产端。

use atlas_formula::exact::{eval_exact, parse_number, wire, ExactEnv};

use crate::{jsonio, Args, Fault};

/// `atlas formula eval <公式名> <参数=值>… [--file <公式.atlas>] [--json]`。
pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    for flag in args.flags.keys() {
        if flag != "file" && flag != "out" {
            return Err(Fault::Usage(format!("未知参数 --{flag}")));
        }
    }
    let name = args.at(0, "公式名")?;
    let file_source = match args.flag("file") {
        Some(path) => Some(
            std::fs::read_to_string(path)
                .map_err(|err| Fault::Runtime(format!("读 {path} 失败：{err}")))?,
        ),
        None => None,
    };
    let library = build_library(file_source.as_deref())?;
    let compiled = library.get(name).ok_or_else(|| {
        Fault::Runtime(format!("公式 `{name}` 不在公式库内"))
    })?;

    let mut assignments = ExactEnv::new();
    for positional in &args.positional[1..] {
        let (key, raw) = positional.split_once('=').ok_or_else(|| {
            Fault::Usage(format!("实参 `{positional}` 需要写成 `名字=有理数`"))
        })?;
        let value = parse_number(raw).map_err(|error| Fault::Usage(error.to_string()))?;
        if assignments.insert(key.to_string(), value).is_some() {
            return Err(Fault::Usage(format!("实参 `{key}` 被给了两次")));
        }
    }
    let mut env = ExactEnv::new();
    for param in &compiled.formula.params {
        if param.ty.rank != atlas_formula::Rank::Scalar {
            return Err(Fault::Runtime(format!(
                "公式 `{name}` 的参数 `{}` 声明为{}；数组载荷不在标量精确片段内",
                param.name,
                param.ty.rank.label()
            )));
        }
        let value = assignments.remove(&param.name).ok_or_else(|| {
            Fault::Usage(format!(
                "缺实参 `{}`（公式 `{name}` 的每个参数都必须赋值）",
                param.name
            ))
        })?;
        env.insert(param.name.clone(), value);
    }
    if let Some(extra) = assignments.keys().next() {
        return Err(Fault::Usage(format!(
            "实参 `{extra}` 不是公式 `{name}` 的形参"
        )));
    }

    match eval_exact(&compiled.formula.body, &env, &library) {
        Ok(value) => {
            let text = wire(&value);
            if args.switch("json") {
                jsonio::emit(
                    &args,
                    &serde_json::json!({
                        "schema": "atlas.formula/exact-eval/1",
                        "formula": name,
                        "numeric_domain": "exact_rational",
                        "assignments": env
                            .iter()
                            .map(|(key, value)| (key.clone(), serde_json::Value::String(wire(value))))
                            .collect::<serde_json::Map<_, _>>(),
                        "value": text,
                    }),
                )?;
            } else {
                println!("{name} = {text}");
            }
            Ok(())
        }
        Err(error) => {
            if args.switch("json") {
                jsonio::emit(
                    &args,
                    &serde_json::json!({
                        "schema": "atlas.formula/exact-eval/1",
                        "formula": name,
                        "numeric_domain": "exact_rational",
                        "error": {
                            "kind": error.kind,
                            "message": error.message,
                        },
                    }),
                )?;
            } else {
                eprintln!("{name}：{error}");
            }
            Err(Fault::Exit(1))
        }
    }
}

/// 装配公式库：工程库 + 可选的用户源（重名在编译期具名拒绝）。
fn build_library(file_source: Option<&str>) -> Result<atlas_formula::Library, Fault> {
    let mut sources: Vec<&str> = atlas_formula::shipped_sources().to_vec();
    if let Some(source) = file_source {
        sources.push(source);
    }
    atlas_formula::Library::from_sources(&sources).map_err(|error| Fault::Runtime(error.to_string()))
}
