//! `atlas formula cert`：公式证书生成器（第一期 C）。
//!
//! 对每个批次（`formulas/*.atlas`）生成一份 Lean 证书模块：
//! 每条可镜像的标量公式得到 `term` 定义 + 类型证书（infer 核判等）+
//! 多点精确求值证书（deval 核判等）+ 包络宽度证书（enclose 核判定）+
//! 导数证书（sderiv 判等 + sderiv_sound 实例化）。不可镜像的公式在同一份
//! 文件里以注释如实记录缺口。数值内容全部由 `atlas-formula::exact` 在同一份
//! AST 上算出，内核在编译时独立复核——两边不一致就是编译失败。

use std::fmt::Write as _;
use std::path::Path;

use atlas_formula::cert::{
    analyze, env_i_text, env_q_text, q_text, sterm_text, FormulaCert,
};
use atlas_formula::cert::tensor::{
    analyze_tensor, rtval_text, tenv_list_text, tenv_u_text, tterm_text, TensorCert,
};
use atlas_formula::parser;

use crate::{jsonio, Args, Fault};

/// `atlas formula cert [--out <证书目录>] [--json]`。
pub(super) fn run(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    for flag in args.flags.keys() {
        if flag != "out" {
            return Err(Fault::Usage(format!("未知参数 --{flag}")));
        }
    }
    let out_dir = args
        .flag("out")
        .ok_or_else(|| Fault::Usage("缺 --out：证书目录必须由调用方给出".to_string()))?;
    let library = atlas_formula::library();

    let mut modules: Vec<String> = Vec::new();
    let mut report = serde_json::json!({"schema": "atlas.formula/certgen/1", "batches": []});
    let batches = report["batches"].as_array_mut().expect("刚建的数组");

    for (relative, source) in atlas_formula::shipped_files() {
        let key = module_key(relative);
        let file = generate_batch(relative, source, library, &key);
        let dir = Path::new(out_dir).join("Atlas").join("Formula").join("Cert");
        std::fs::create_dir_all(&dir)
            .map_err(|error| Fault::Runtime(format!("建目录 {} 失败：{error}", dir.display())))?;
        let path = dir.join(format!("{key}.lean"));
        std::fs::write(&path, &file.text)
            .map_err(|error| Fault::Runtime(format!("写 {} 失败：{error}", path.display())))?;
        modules.push(format!("import Atlas.Formula.Cert.{key}"));
        batches.push(serde_json::json!({
            "batch": relative,
            "module": format!("Atlas.Formula.Cert.{key}"),
            "certified": file.certified,
            "skipped": file.skipped,
        }));
    }

    let aggregate_dir = Path::new(out_dir).join("Atlas").join("Formula");
    std::fs::create_dir_all(&aggregate_dir)
        .map_err(|error| Fault::Runtime(format!("建目录 {} 失败：{error}", aggregate_dir.display())))?;
    let aggregate = format!(
        "-- 证书聚合模块：由 atlas formula cert 生成，勿手改。\n{}\n",
        modules.join("\n")
    );
    std::fs::write(aggregate_dir.join("Cert.lean"), aggregate)
        .map_err(|error| Fault::Runtime(format!("写聚合模块失败：{error}")))?;

    if args.switch("json") {
        jsonio::emit(&args, &report)?;
    } else {
        let certified: usize = batches
            .iter()
            .map(|batch| batch["certified"].as_u64().unwrap_or(0) as usize)
            .sum();
        let skipped: usize = batches
            .iter()
            .map(|batch| batch["skipped"].as_u64().unwrap_or(0) as usize)
            .sum();
        println!("证书生成完成：{certified} 条公式，{skipped} 条如实跳过 → {out_dir}");
    }
    Ok(())
}

struct BatchFile {
    text: String,
    certified: usize,
    skipped: usize,
}

/// 批次键：`formulas/sub/name.atlas` → `Sub__Name`（与旧义务模块同一拼法）。
fn module_key(relative: &str) -> String {
    let stem = relative
        .strip_prefix("formulas/")
        .unwrap_or(relative)
        .strip_suffix(".atlas")
        .unwrap_or(relative);
    stem.split('/')
        .map(|part| {
            let mut chars = part.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        })
        .collect::<Vec<_>>()
        .join("__")
}

fn generate_batch(
    relative: &str,
    source: &str,
    library: &atlas_formula::Library,
    key: &str,
) -> BatchFile {
    let mut text = String::new();
    let _ = writeln!(
        text,
        "import Mathlib\nimport Atlas.Formula.Expr\nimport Atlas.Formula.Infer\nimport Atlas.Formula.Enclose\nimport Atlas.Formula.Deriv\nimport Atlas.Formula.Tensor\nimport Atlas.Formula.TensorInfer\n\nset_option maxRecDepth 8192\n"
    );
    let _ = writeln!(
        text,
        "/-!\n# 公式证书：{relative}\n\n本文件由 `atlas formula cert` 生成，勿手改。\
每条证书四个支柱各自独立判定：类型（infer 核判等）、多点精确求值（deval 核判等）、\
包络宽度（enclose 核判定，参数级与宽度界由生成期镜像探测给出）、\
导数（sderiv 判等 + sderiv_sound 实例化）。\n-/\n\nnamespace Atlas.Formula\n\nnamespace Cert\n\nopen SExpr\n"
    );

    let mut certified = 0usize;
    let mut skipped = 0usize;
    let items = match parser::parse_items(source) {
        Ok(items) => items,
        Err(error) => {
            let _ = writeln!(text, "-- 批次解析失败：{error}");
            let _ = writeln!(text, "\nend Cert\n\nend Atlas.Formula\n");
            return BatchFile {
                text,
                certified,
                skipped: skipped + 1,
            };
        }
    };

    for item in &items {
        let parser::Item::Formula(formula) = item else {
            continue;
        };
        let Some(compiled) = library.get(&formula.name) else {
            continue;
        };
        // 标量路径优先（既有 296 条证书逐字节不变），失败回退张量路径；
        // 两条都失败如实记录更具体的那条原因。
        match analyze(compiled, library) {
            Ok(cert) => {
                emit_formula(&mut text, &cert, key);
                certified += 1;
            }
            Err(Untranslatable(scalar_reason)) => match analyze_tensor(compiled, library) {
                Ok(cert) => {
                    emit_tensor_formula(&mut text, &cert, key);
                    certified += 1;
                }
                Err(Untranslatable(tensor_reason)) => {
                    let reason = if is_tensor_row(compiled) {
                        tensor_reason
                    } else {
                        scalar_reason
                    };
                    let _ = writeln!(
                        text,
                        "-- 公式 `{}` 未镜像：{reason}\n",
                        formula.name
                    );
                    skipped += 1;
                }
            },
        }
    }

    let _ = writeln!(text, "\nend Cert\n\nend Atlas.Formula\n");
    BatchFile {
        text,
        certified,
        skipped,
    }
}

use atlas_formula::cert::Untranslatable;

fn emit_formula(text: &mut String, cert: &FormulaCert, key: &str) {
    let safe = cert.name.replace(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_', "_");
    let term_name = format!("{key}_{safe}Term");
    let term_text = sterm_text(&cert.term);

    let _ = writeln!(text, "/-- `{}` 镜像的表达式项（内联 + β 归约后无 let）。 -/", cert.name);
    let _ = writeln!(text, "def {term_name} : SExpr :=\n  {term_text}\n");

    let row = &safe;

    // 支柱一：类型
    if let Some(declared) = &cert.declared_u {
        if !cert.env_u.is_empty() {
            let env_name = format!("{term_name}EnvU");
            let _ = writeln!(
                text,
                "/-- 类型环境：逐形参的声明单位。 -/\ndef {env_name} : String → Option UExpr :=\n  {}\n",
                cert.env_u
            );
            let _ = writeln!(
                text,
                "theorem {row}.typeCert : ({term_name}.infer {env_name} []).map (fun p => UExpr.normalize p.1) = some {declared} := by decide\n"
            );
        }
    }

    // 支柱二：多点精确求值
    for (index, point) in cert.points.iter().enumerate() {
        let env_name = format!("{term_name}Env{index}");
        let _ = writeln!(
            text,
            "def {env_name} : String → Q := {}\n",
            env_q_text(point)
        );
        let _ = writeln!(
            text,
            "theorem {row}.devalCert{index} : SExpr.deval {term_name} {env_name} = some {} := by decide\n",
            q_text(&point.value)
        );
    }

    // 支柱三：包络宽度。参数级与宽度界都由生成期的镜像探测决定，
    // 内核在编译时对未归约的 enclose 项独立复核。
    if let Some(encl) = &cert.encl {
        let env_name = format!("{term_name}EnvI");
        let _ = writeln!(
            text,
            "def {env_name} : EnvI := {}\n",
            env_i_text(&encl.assignments)
        );
        let _ = writeln!(
            text,
            "theorem {row}.enclCert : checkEncl {term_name} {env_name} {} {} = true := by decide\n",
            encl.m, encl.k
        );
        let _ = writeln!(
            text,
            "theorem {row}.widthCert : Q.leb (widthEncl (enclose {term_name} {env_name} {} {})) (Q.make {} {}) = true := by decide\n",
            encl.m, encl.k, encl.width_num, encl.width_den
        );
    }

    // 支柱四：导数
    for (param, deriv) in &cert.derivs {
        let deriv_name = format!("{term_name}D_{param}");
        let deriv_text = sterm_text(deriv);
        let _ = writeln!(
            text,
            "def {deriv_name} : SExpr :=\n  {deriv_text}\n"
        );
        let _ = writeln!(
            text,
            "theorem {row}.derivEq_{param} : {term_name}.sderiv \"{param}\" = some {deriv_name} := by native_decide\n"
        );
        let _ = writeln!(
            text,
            "theorem {row}.derivSound_{param} : ∀ v : ℝ,\n    HasDerivAt\n      (fun t => SExpr.denote {term_name}\n        (Function.update (fun _ => (0 : ℝ)) \"{param}\" t))\n      (SExpr.denote {deriv_name}\n        (Function.update (fun _ => (0 : ℝ)) \"{param}\" v)) v := by\n  intro v\n  exact sderiv_sound {term_name} {deriv_name} (fun _ => (0 : ℝ)) \"{param}\" v\n    (by native_decide) (by trivial)\n"
        );
    }

    // 缺口如实记录
    for note in &cert.notes {
        let _ = writeln!(text, "-- `{}` 注记：{note}", cert.name);
    }
    let _ = writeln!(text);
}

/// 公式形状上是否张量行（任一参数或返回值非标量）——决定缺口记哪条原因。
fn is_tensor_row(compiled: &atlas_formula::Compiled) -> bool {
    compiled
        .formula
        .params
        .iter()
        .any(|param| param.ty.rank != atlas_formula::Rank::Scalar)
        || compiled.formula.ret.rank != atlas_formula::Rank::Scalar
}

/// 张量行的证书发射：类型（inferT 核判等）+ 多点精确求值（devalT 核判等）。
fn emit_tensor_formula(text: &mut String, cert: &TensorCert, key: &str) {
    let safe = cert.name.replace(|ch: char| !ch.is_ascii_alphanumeric() && ch != '_', "_");
    let term_name = format!("{key}_T{safe}Term");
    let term_text = tterm_text(&cert.term);

    let _ = writeln!(text, "/-- `{}` 镜像的张量表达式项（内联 + β 归约后无 let）。 -/", cert.name);
    let _ = writeln!(text, "def {term_name} : TExpr :=\n  {term_text}\n");

    let row = &safe;

    // 支柱一：类型（inferT 核判等，期望是 `(规范维度, 秩, 轴, 标签)` 四元组）。
    if let Some(expectation) = &cert.expectation {
        if !cert.env_entries.is_empty() {
            let env_name = format!("{term_name}EnvU");
            let _ = writeln!(
                text,
                "/-- 类型环境：逐形参的声明维度 + 秩 + 命名轴。 -/\ndef {env_name} : TEnvU :=\n  {}\n",
                tenv_u_text(&cert.env_entries)
            );
            let _ = writeln!(
                text,
                "theorem {row}.typeCertT : ({term_name}.inferT {env_name} []).map (fun p => (UExpr.normalize p.1.dim, p.1.rank, p.1.axes, p.1.tag)) = some {expectation} := by decide\n"
            );
        }
    }

    // 支柱二：多点精确求值（devalT 核判等）。
    for (index, point) in cert.points.iter().enumerate() {
        let env_name = format!("{term_name}Env{index}");
        let _ = writeln!(
            text,
            "def {env_name} : List (String × TVal) := {}\n",
            tenv_list_text(point)
        );
        let _ = writeln!(
            text,
            "theorem {row}.devalCertT{index} : {term_name}.devalT {env_name} = some {} := by decide\n",
            rtval_text(&point.value)
        );
    }

    // 缺口如实记录
    for note in &cert.notes {
        let _ = writeln!(text, "-- `{}` 注记：{note}", cert.name);
    }
    let _ = writeln!(text);
}
