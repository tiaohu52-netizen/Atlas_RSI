//! `atlas selfmeasure` —— 声明 v3/v4 ⇒ 观测计划。
//!
//! 这是自测量链在控制面的唯一入口：
//!
//! ```text
//! atlas selfmeasure plan --declaration <声明.json> [--out <计划.json>]
//! ```
//!
//! 与两个相邻入口划界：
//! - `atlas plan <spec>` 是**作业图**（`atlas.plan/1`），回答「要跑哪些节点」；
//!   这里回答「模型声明自己能算哪些量」，产物是 `atlas.observation_plan/1`。
//! - `atlas prescribe ...` 是训练决策（选方法 / 判适配度），不生成观测计划。
//!
use std::fs;
use std::path::{Path, PathBuf};

use atlas_selfmeasure::{
    plan_v4, try_observation_plan, DeclarationInspection, DeclarationV4, ObservationPlan,
    PlanBudget,
};

use crate::{Args, Fault};

use crate::jsonio::write_json;

const USAGE: &str = "\
用法：
  atlas selfmeasure inspect --declaration <声明.json> [--json]
        只读巡检：通路 / 变量 / 条件 / 测量 / 引用违规（不生成计划）
  atlas selfmeasure check --declaration <声明.json> [--json]
        严格检查声明：重复通路、口径冲突、依赖/引用与 grounding；不合格 exit 1
  atlas selfmeasure groups --declaration <声明.json> [--json]
        按 MeasurementIdentity 输出测量分组、条数和已提供值条数
  atlas selfmeasure plan --declaration <声明.json> [--out <计划.json>]
        声明 v3/v4 → atlas.observation_plan/1（不给 --out 就打到标准输出）
        生成前执行与 check 相同的严格声明校验
  atlas selfmeasure instrument [--laws <file,file,…>] [--faces-out <faces.json>] [--out <state.json>]
        live 采集仪器七面（catalog / 公式库 / 规则集 / 规律台账 / 组合面 + 两版本）→
        atlas.instrument_faces/1 → atlas.instrument_state/1。catalog/公式/规则/组合面
        从当前二进制与 ATLAS_COMPOSITIONS 派生；规律台账由调用方给文件（文件内容
        摘要进 faces）；不执行模型。R4 自述不再靠手拼 JSON。
";

/// `atlas selfmeasure` 的派发。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let cmd = argv.first().ok_or_else(|| {
        Fault::Usage("selfmeasure 缺子命令（inspect/check/groups/plan）".to_string())
    })?;
    let rest = &argv[1..];
    match cmd.as_str() {
        "inspect" => cmd_inspect(rest),
        "check" => cmd_check(rest),
        "groups" => cmd_groups(rest),
        "plan" => cmd_plan(rest),
        "instrument" => cmd_instrument(rest),
        "-h" | "--help" | "help" => {
            print!("{USAGE}");
            Ok(())
        }
        other => Err(Fault::Usage(format!("selfmeasure 未知子命令 {other:?}"))),
    }
}

/// 只读巡检：报告声明里有什么、引用了什么、提供了多少真实值。
///
/// 违规不会让巡检失败 —— 巡检的用途就是让人看见问题；真正拦闸的是 `plan`。
fn cmd_inspect(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = match args.flag("declaration") {
        Some(raw) => PathBuf::from(raw),
        None => PathBuf::from(args.at(0, "声明文件（--declaration <file>）")?),
    };
    let text = fs::read_to_string(&path)
        .map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let declaration = DeclarationV4::from_json_value(&value)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let source_schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or(atlas_selfmeasure::SCHEMA_DECLARATION_V3);
    let report = DeclarationInspection::of_with_source(&declaration, source_schema);
    if args.switch("json") {
        let text = serde_json::to_string_pretty(&report)
            .map_err(|e| Fault::Runtime(format!("序列化失败：{e}")))?;
        println!("{text}");
    } else {
        print!("{}", report.summary());
    }
    Ok(())
}

/// 严格声明检查：与 `plan` 共用 atlas-selfmeasure 的同一套校验，
/// 只做接线，不在 CLI 里重写判断逻辑。
fn cmd_check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = match args.flag("declaration") {
        Some(raw) => PathBuf::from(raw),
        None => PathBuf::from(args.at(0, "声明文件（--declaration <file>）")?),
    };
    let text = fs::read_to_string(&path)
        .map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let source_schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or(atlas_selfmeasure::SCHEMA_DECLARATION_V3)
        .to_string();
    let declaration = DeclarationV4::from_json_value(&value)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let plan_error = try_observation_plan(&declaration.as_v3())
        .err()
        .map(|err| err.to_string());
    let reference_violations = declaration.reference_violations();
    let ok = plan_error.is_none() && reference_violations.is_empty();
    let doc = serde_json::json!({
        "ok": ok,
        "model": declaration.model,
        "declaration_schema": source_schema,
        "plan_error": plan_error,
        "reference_violations": reference_violations,
    });
    if args.switch("json") {
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| Fault::Runtime(format!("序列化失败：{e}")))?;
        println!("{text}");
    } else if ok {
        println!(
            "声明检查通过：{}（{}）",
            doc["model"].as_str().unwrap_or(""),
            doc["declaration_schema"].as_str().unwrap_or("")
        );
    } else {
        if let Some(err) = doc["plan_error"].as_str() {
            println!("声明错误：{err}");
        }
        for violation in doc["reference_violations"].as_array().into_iter().flatten() {
            println!("引用错误：{}", violation.as_str().unwrap_or(""));
        }
    }
    if ok {
        Ok(())
    } else {
        Err(Fault::Runtime("声明检查未通过".to_string()))
    }
}

/// 只输出测量身份分组：分组逻辑来自 atlas-selfmeasure，CLI 不重新分组。
fn cmd_groups(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = match args.flag("declaration") {
        Some(raw) => PathBuf::from(raw),
        None => PathBuf::from(args.at(0, "声明文件（--declaration <file>）")?),
    };
    let text = fs::read_to_string(&path)
        .map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let source_schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or(atlas_selfmeasure::SCHEMA_DECLARATION_V3)
        .to_string();
    let declaration = DeclarationV4::from_json_value(&value)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    let report = DeclarationInspection::of_with_source(&declaration, &source_schema);
    let groups = report.measurement_groups;
    if args.switch("json") {
        let doc = serde_json::json!({
            "model": declaration.model,
            "declaration_schema": source_schema,
            "groups": groups,
        });
        let text = serde_json::to_string_pretty(&doc)
            .map_err(|e| Fault::Runtime(format!("序列化失败：{e}")))?;
        println!("{text}");
    } else if groups.is_empty() {
        println!("没有已声明的测量条目");
    } else {
        for group in groups {
            println!(
                "{} pathway={} quantity={} n={} provided={}",
                group.identity.model,
                group.identity.pathway,
                group.identity.quantity,
                group.n,
                group.n_provided
            );
        }
    }
    Ok(())
}

fn cmd_plan(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = match args.flag("declaration") {
        Some(raw) => PathBuf::from(raw),
        None => PathBuf::from(args.at(0, "声明文件（--declaration <file>）")?),
    };
    let text = fs::read_to_string(&path)
        .map_err(|e| Fault::Runtime(format!("读 {} 失败：{e}", path.display())))?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    // v3 自动升级为 v4；未知版本明确报错（不按 v3 猜着读）。
    let declaration = DeclarationV4::from_json_value(&value)
        .map_err(|e| Fault::Runtime(format!("解析 {} 失败：{e}", path.display())))?;
    // 严格校验与 check 共用同一入口，避免 plan 绕过声明矛盾。
    try_observation_plan(&declaration.as_v3())
        .map_err(|err| Fault::Runtime(format!("声明检查未通过：{err}")))?;
    let violations = declaration.reference_violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "声明引用不成立（{} 条）：\n{}",
            violations.len(),
            violations.join("\n")
        )));
    }
    let report = plan_v4(&declaration, &PlanBudget::default());
    let plan = ObservationPlan::from_report(&declaration.model, report);
    if !plan.counts_are_consistent() {
        return Err(Fault::Runtime(
            "计划计数不一致（n_ready + n_missing ≠ n_items）".to_string(),
        ));
    }
    match args.flag("out") {
        Some(out) => {
            write_json(Path::new(out), &plan)?;
            eprintln!(
                "观测计划写入 {out}（{} 项，{} ready）",
                plan.n_items, plan.n_ready
            );
        }
        None => {
            let text = serde_json::to_string_pretty(&plan)
                .map_err(|e| Fault::Runtime(format!("序列化失败：{e}")))?;
            println!("{text}");
        }
    }
    Ok(())
}

/// live 采集仪器七面并产出 `atlas.instrument_state/1`（P12 / R4 自我对象化）。
///
/// 采集面与来源（全部**当前事实**，不手填）：
/// - `catalog`：`Catalog::discover().manifest()`（含 ATLAS_COMPOSITIONS 注册后的组件面）；
/// - `formulas`：随二进制分发的公式源全文（`atlas_formula::shipped_sources()`）；
/// - `rules`：`atlas_check::rules()` 的规则 id 集；
/// - `laws`：调用方提供的规律台账文件，逐文件内容 sha256（文件缺失/不可读即失败）；
/// - `compositions`：当前目录里已注册的批准组合 id；
/// - `kernel_version` / `code_version`：当前二进制的包版本（派生，不硬编码语义值）。
///
/// 摘要计算在 `atlas-recursion::compute_instrument_state`（单一实现）；本命令只采集。
/// 采集不是执行：这条命令不跑模型、不注册组件、不批准规律。
fn cmd_instrument(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;

    let (catalog, _approved) = crate::catalog::discover()?;
    let catalog_manifest = catalog.manifest();
    let compositions: Vec<String> = catalog
        .compositions()
        .iter()
        .map(|definition| definition.id.clone())
        .collect();
    let formulas: Vec<String> = atlas_formula::shipped_sources()
        .iter()
        .map(|source| (*source).to_string())
        .collect();
    let mut rules: Vec<String> = atlas_check::rules()
        .iter()
        .map(|rule| rule.id.clone())
        .collect();
    rules.sort();
    rules.dedup();

    // 规律台账：调用方供给的文件；逐文件内容摘要进 faces（台账不存在 = 空台账，
    // 这是诚实事实，不是缺口——R4 自述如实记录「当前没有已批准规律」）。
    let mut laws = Vec::new();
    if let Some(raw) = args.flag("laws") {
        for path in raw.split(',').map(str::trim).filter(|path| !path.is_empty()) {
            let bytes = fs::read(path).map_err(|error| {
                Fault::Runtime(format!("读规律台账 {path} 失败：{error}"))
            })?;
            use sha2::{Digest, Sha256};
            laws.push(format!(
                "sha256:{}",
                hex::encode(Sha256::digest(bytes.as_slice()))
            ));
        }
    }

    let version = env!("CARGO_PKG_VERSION").to_string();
    let faces = atlas_recursion::InstrumentFaces {
        schema: atlas_recursion::SCHEMA_INSTRUMENT_FACES.into(),
        catalog: catalog_manifest,
        formulas,
        rules,
        laws,
        compositions,
        kernel_version: version.clone(),
        code_version: version,
    };
    let face_violations = atlas_recursion::instrument_faces_violations(&faces);
    if !face_violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "采集到的仪器面不自洽（Atlas 缺陷，不是输入的错）：{}",
            face_violations.join("；")
        )));
    }
    let state = atlas_recursion::compute_instrument_state(&faces);
    let state_violations = atlas_recursion::instrument_state_violations(&state);
    if !state_violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "仪器状态不自洽（Atlas 缺陷）：{}",
            state_violations.join("；")
        )));
    }

    match args.flag("faces-out") {
        Some(out) => crate::jsonio::write_json(
            Path::new(&out),
            &serde_json::to_value(&faces).map_err(|error| Fault::Runtime(error.to_string()))?,
        )?,
        None => {}
    }
    let state_value =
        serde_json::to_value(&state).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(&out), &state_value)?,
        None => {
            let text = serde_json::to_string_pretty(&state_value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
        }
    }
    // 组件计数只在 catalog 面真的带 components 数组时显示；缺席是「面没声明」，
    // 不折成 0 冒充「0 个组件」。
    let components_note = match faces.catalog.get("components") {
        Some(serde_json::Value::Array(items)) => format!("catalog/components={} ", items.len()),
        _ => String::new(),
    };
    eprintln!(
        "selfmeasure instrument: {components_note}formulas={} rules={} laws={} compositions={} code_version={}",
        faces.formulas.len(),
        faces.rules.len(),
        faces.laws.len(),
        faces.compositions.len(),
        state.code_version
    );
    Ok(())
}
