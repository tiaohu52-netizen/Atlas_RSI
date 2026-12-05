//! `atlas compute`：模型语言的算术入口。
//!
//! 输入是一整包 `atlas.computation/2`（输入 + 带类型 DAG + 测量身份输出），
//! 不是「请量一个 X」。`check` 只校验，`run` 校验后先交给内部求值器；
//! 内部不认识的算子不会让整包失败，而是逐节点记 `needs_backend`。
//!
//! 给出 `--backend <id> --dir <注册目录>` 时，`run` 会把**整包**打包成
//! `atlas.computation_dispatch/2`（含内部已算出的 `resolved` 值）交给外部
//! exec 执行器，读回 `atlas.computation_result/2` 后与内部结果合并：
//! 内外都算出且数值不一致记 `error`，不静默采信任一方。
//!
//! 退出码：
//! - `check`：合格 0，不合格 1，用法错 2；
//! - `run`：`ok` / `partial` / `missing` / `needs_backend` 都是 0（结果本身就是
//!   答案）；`error` 是 1；用法错 2。

use atlas_backend::{
    ComponentProtocol,
    BackendRegistry, BackendRequest, BackendStatus, CorpusRef, ModelRef, SCHEMA_BACKEND_REQUEST,
};

mod compare;
mod execution;
mod materialize;
use atlas_compute::{
    build as build_dispatch, evaluate_with_values, merge, Computation, ComputationDispatch,
    ComputationResult, ComputeStatus, Evaluation, ExecutionReceipt, SCHEMA_COMPUTATION,
};
use serde_json::{json, Map};

use crate::{backend, Args, Fault};

/// 子命令用法。
const USAGE: &str = "\
atlas compute —— 模型语言的算术层（atlas.computation/2）
用法：
  atlas compute check <计算包.json> [--json]
        校验算术 DAG：id 唯一、引用 ground、端口存在、无环、输出单位与身份
  atlas compute run <计算包.json> [--out <结果.json>] [--dispatch-out <派发包.json>]
                    [--proposals '<proposal 数组 JSON>']
        校验后求值，产出 atlas.computation_result/2；未知 op 记 needs_backend
        动作提案只登记进派发包的 proposal 区：Atlas 不执行、不训练，裁定权归 authority
  atlas compute run <计算包.json> --backend <id> --dir <注册目录> [--timeout-ms N]
                    [--out <结果.json>] [--dispatch-out <派发包.json>] [--cache <缓存目录>]
        把整包 atlas.computation_dispatch/2 交给外部 exec 执行器，合并内外结果
  atlas compute run <计算包.json> --backend id1,id2 --dir <注册目录> [--cache <缓存目录>]
        按 atlas.computation_shard/1 分片执行：每片选一个能全覆盖它的后端，逐片合并
  atlas compute run <计算包.json> --backend auto --dir <注册目录> [其余同上]
        按声明的能力与协议自动分片；无法分片时按稳定顺序选择整包后端
  atlas compute explain <计算包.json> [--dir <注册目录>] [--json]
        不执行外部，只报告内部缺口与每个后端的能力覆盖/拒绝原因
  atlas compute compare <左结果.json> --left-output <id> <右结果.json> --right-output <id>
                    --relation <关系名> --domain <文本> [--tolerance X] [--out <比较.json>]
        把两个已登记读数比较成可审计证据（atlas.comparison/1）：身份不可比就不带差值，
        关系不可复算就 undetermined；跨产物比较要用 --left-witness / --right-witness。
        一侧是 atlas.bundle/2 时：一维 module 轴读数用 output 选标签，秩 ≥ 2 的 L1 读数用
        --left-select / --right-select（{\"轴名\": 标签}）逐轴钉位取恰好一个元素
  --dir 也可用环境变量 ATLAS_BACKENDS 指定（仅 --backend 时必需）。

退出码：0 成功 / 1 运行失败（含 error 结果）/ 2 用法错
";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "check" => check(&argv[1..]),
        "run" => run_one(&argv[1..]),
        "explain" => explain(&argv[1..]),
        "compare" => compare::run(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 compute 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn read_computation(path: &str) -> Result<Computation, Fault> {
    let value: serde_json::Value = crate::jsonio::read_json(path)?;
    let schema = value
        .get("schema")
        .and_then(|schema| schema.as_str())
        .unwrap_or_default();
    if schema != SCHEMA_COMPUTATION && atlas_compute::migrate::legacy_kind(schema).is_none() {
        return Err(Fault::Usage(format!(
            "{path} 的 schema 是 `{schema}`，不是 `{SCHEMA_COMPUTATION}`（/1 会自动迁移）"
        )));
    }
    let mut computation = atlas_compute::load_computation(&value)
        .map_err(|err| Fault::Runtime(format!("{path}：{err}")))?;
    materialize::bundle_inputs(&mut computation, std::path::Path::new(path))?;
    // 过渡提示，**不阻断**：公式源还挂在 meta 下的文档照常求值，但那条通道
    // schema 看不见、结果里也没有摘要可核对；正式字段是顶层 local_formulas。
    if computation.local_formulas.is_empty()
        && computation.meta.get("formula_sources").is_some()
    {
        eprintln!(
            "[note] {path}：公式源写在 meta.formula_sources（过渡路径）。请迁到顶层 \
             local_formulas —— 那条通道有 schema 校验，结果里会记 local_formulas_digest，\
             可被独立核对。"
        );
    }
    Ok(computation)
}

fn check(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "计算包")?;
    let computation = read_computation(path)?;
    let violations = computation.violations();

    if args.switch("json") {
        let text = serde_json::to_string_pretty(&json!({
            "ok": violations.is_empty(),
            "schema": SCHEMA_COMPUTATION,
            "id": computation.id,
            "nodes": computation.nodes.len(),
            "outputs": computation.outputs.len(),
            "violations": violations,
        }))
        .map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
    } else if violations.is_empty() {
        println!(
            "[ok] {}：算术 DAG 合格（{} 个节点 / {} 条测量输出）",
            path,
            computation.nodes.len(),
            computation.outputs.len()
        );
    } else {
        println!("[fail] {}：{} 条违规", path, violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(Fault::Runtime(format!(
            "{path} 有 {} 条违规（见上）",
            violations.len()
        )))
    }
}

fn run_one(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.at(0, "计算包")?;
    let computation = read_computation(path)?;
    let violations = computation.violations();
    if !violations.is_empty() {
        println!("[fail] {}：{} 条违规，拒绝求值", path, violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
        return Err(Fault::Runtime(format!(
            "{path} 不合格：{} 条违规",
            violations.len()
        )));
    }

    let evaluation = evaluate_with_values(&computation).map_err(Fault::Runtime)?;
    let dispatch = prepare_dispatch(&args, &computation, &evaluation)?;
    let result = match args.flag("backend") {
        Some("auto") if missing_outputs(&computation, &evaluation).is_empty() => {
            eprintln!("[auto] 内部求值已覆盖全部输出，无需外部后端");
            evaluation.result.clone()
        }
        Some("auto") => match auto_select_backend(&args, &computation, &evaluation)? {
            Some(id) => run_with_backend(&args, &computation, &evaluation, &dispatch, &id)?,
            None => execution::run_shards(&args, &computation, &evaluation, &dispatch, None)?,
        },
        Some(id) => match backend_list(id)? {
            // `--backend id1,id2`：多后端按片执行，每片选一个能全覆盖它的后端。
            Some(allowed) if allowed.len() > 1 => {
                execution::run_shards(&args, &computation, &evaluation, &dispatch, Some(&allowed))?
            }
            // 逗号列表去重后只剩一个 id：等同单后端整包执行。
            Some(allowed) => {
                run_with_backend(&args, &computation, &evaluation, &dispatch, &allowed[0])?
            }
            None => run_with_backend(&args, &computation, &evaluation, &dispatch, id)?,
        },
        None => evaluation.result.clone(),
    };

    emit(&args, &result)?;
    report_needs_backend(&result);
    if result.status == ComputeStatus::Error {
        let reasons = result
            .outputs
            .iter()
            .filter(|item| item.status == atlas_backend::BackendStatus::Error)
            .filter_map(|item| {
                item.reason
                    .as_ref()
                    .map(|reason| format!("{}：{reason}", item.id))
            })
            .collect::<Vec<_>>()
            .join("；");
        return Err(Fault::Runtime(format!("算术执行失败：{reasons}")));
    }
    Ok(())
}

/// 把 `--backend id1,id2` 解析成允许列表。
///
/// 逗号列表显式限定分片执行的候选；`auto` 可在没有整包覆盖时自动尝试分片。
fn backend_list(raw: &str) -> Result<Option<Vec<String>>, Fault> {
    if !raw.contains(',') {
        return Ok(None);
    }
    let ids: Vec<String> = raw.split(',').map(|item| item.trim().to_string()).collect();
    if ids.iter().any(|id| id.is_empty()) {
        return Err(Fault::Usage(format!(
            "--backend `{raw}` 含空 id；分片执行按 `id1,id2` 给出后端列表"
        )));
    }
    let mut unique: Vec<String> = Vec::new();
    for id in ids {
        if !unique.contains(&id) {
            unique.push(id);
        }
    }
    Ok(Some(unique))
}

/// 打包整包算术；给了 `--dispatch-out` 就落盘（外部失败时仍有可审计的输入）。
fn prepare_dispatch(
    args: &Args,
    computation: &Computation,
    evaluation: &Evaluation,
) -> Result<ComputationDispatch, Fault> {
    let mut dispatch = build_dispatch(computation, evaluation);
    // 动作提案由调用方显式给出：Atlas 只登记，不执行、不替任何人裁定。
    if let Some(raw) = args.flag("proposals") {
        let proposals: Vec<atlas_compute::dispatch::Proposal> = serde_json::from_str(raw)
            .map_err(|err| {
                Fault::Usage(format!(
                    "--proposals 必须是 proposal 数组的 JSON：{err}"
                ))
            })?;
        dispatch.proposals = proposals;
    }
    let violations = dispatch.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "派发包未通过自检：{}",
            violations.join("；")
        )));
    }
    if let Some(output) = args.flag("dispatch-out") {
        crate::jsonio::write_json(output, &dispatch)?;
        eprintln!("[dispatch] {output}");
    }
    Ok(dispatch)
}

/// 内部没算出的输出（status 不是 `ok`），保持计算包声明顺序。
fn missing_outputs<'a>(
    computation: &'a Computation,
    evaluation: &Evaluation,
) -> Vec<&'a atlas_compute::ComputationOutput> {
    computation
        .outputs
        .iter()
        .filter(|declared| {
            evaluation
                .result
                .outputs
                .iter()
                .find(|item| item.id == declared.id)
                .map(|item| item.status != BackendStatus::Ok)
                .unwrap_or(true)
        })
        .collect()
}

/// 把一条缺失输出的测量身份翻译成后端能力匹配请求。
///
/// 输出的 `model` / `corpus` 字段引用的是计算包里的输入 id；这里把该输入的
/// uri / format / meta 回填进引用，后端声明里的 `uri_prefix` 等选择器才有真实
/// 依据可匹配，而不是只看一个裸 id。
fn coverage_request(
    output: &atlas_compute::ComputationOutput,
    computation: &Computation,
    backend_id: &str,
) -> BackendRequest {
    let input = |id: Option<&String>| {
        id.and_then(|id| computation.inputs.iter().find(|input| &input.id == id))
    };
    // 输出可以省略身份字段：这里用端口补齐后的身份去匹配后端能力。
    let identity = computation
        .output_identity(output)
        .unwrap_or_else(|| output.resolved_identity(None));
    let model_input = input(identity.model.as_ref());
    let corpus_input = input(identity.corpus.as_ref());
    let params = computation
        .nodes
        .iter()
        .find(|node| node.id == output.node)
        .map(|node| node.params.clone())
        .unwrap_or_default();

    BackendRequest {
        protocol: ComponentProtocol::default(),
        schema: SCHEMA_BACKEND_REQUEST.to_string(),
        backend: backend_id.to_string(),
        quantity: identity.quantity.clone().unwrap_or_default(),
        pathway: identity.pathway.clone(),
        model: ModelRef {
            id: identity.model.clone().unwrap_or_default(),
            uri: model_input.and_then(|input| input.uri.clone()),
            format: model_input.and_then(|input| input.format.clone()),
            meta: model_input
                .map(|input| input.meta.clone())
                .unwrap_or_default(),
        },
        corpus: identity.corpus.clone().map(|id| CorpusRef {
            id,
            uri: corpus_input.and_then(|input| input.uri.clone()),
            format: corpus_input.and_then(|input| input.format.clone()),
            language: None,
            meta: corpus_input
                .map(|input| input.meta.clone())
                .unwrap_or_default(),
        }),
        unit: Some(identity.unit.clone()),
        seed: None,
        steps: None,
        params,
        provenance: Default::default(),
        meta: Map::new(),
    }
}

/// 一个后端对当前缺失输出的覆盖结果。
///
/// `pub(super)`：分片执行（`compute::execution`）复用同一套能力匹配，拒绝
/// 在 CLI 里维护第二份覆盖判定。
pub(super) struct BackendCoverage {
    /// 该后端声明能算的缺失输出 id。
    pub(super) covers: Vec<String>,
    /// 算不了的输出与原因（id, reason）。
    pub(super) gaps: Vec<(String, String)>,
}

impl BackendCoverage {
    pub(super) fn is_full(&self) -> bool {
        self.gaps.is_empty()
    }

    pub(super) fn gaps_text(&self) -> String {
        self.gaps
            .iter()
            .map(|(id, reason)| format!("{id}：{reason}"))
            .collect::<Vec<_>>()
            .join("；")
    }

    fn gap_reason(&self, output_id: &str) -> Option<&str> {
        self.gaps
            .iter()
            .find(|(id, _)| id == output_id)
            .map(|(_, reason)| reason.as_str())
    }
}

/// 逐条缺失输出询问一个后端：能算的进 `covers`，不能的连原因进 `gaps`。
pub(super) fn backend_coverage(
    registry: &BackendRegistry,
    entry: &atlas_backend::BackendEntry,
    computation: &Computation,
    missing: &[&atlas_compute::ComputationOutput],
) -> BackendCoverage {
    let id = entry.manifest.id.as_str();
    let blocked = if entry.manifest.transport.kind.as_str() != "exec" {
        Some("transport 不是 exec，不能接收整包")
    } else if entry.manifest.available == Some(false) {
        Some("available=false")
    } else {
        None
    };
    let mut coverage = BackendCoverage {
        covers: Vec::new(),
        gaps: Vec::new(),
    };
    for output in missing {
        if let Some(reason) = blocked {
            coverage.gaps.push((output.id.clone(), reason.to_string()));
            continue;
        }
        let request = coverage_request(output, computation, id);
        match registry.covers(id, &request) {
            Ok(_) => coverage.covers.push(output.id.clone()),
            Err(reason) => coverage.gaps.push((output.id.clone(), reason)),
        }
    }
    coverage
}

/// `--backend auto`：按注册表里**真实声明的能力**选择唯一全覆盖后端。
///
/// 覆盖率只回答一个问题：这个后端是否声明能算当前所有缺失输出的
/// quantity / pathway / unit / 模型与语料约束。它不保证执行一定成功——
/// 外部仍可能报 needs_backend；届时合并结果会如实保留缺口。
/// 多个全覆盖后端都声明分片协议时走分片；否则按 id 稳定选择整包后端。
fn auto_select_backend(
    args: &Args,
    computation: &Computation,
    evaluation: &Evaluation,
) -> Result<Option<String>, Fault> {
    let missing = missing_outputs(computation, evaluation);
    if missing.is_empty() {
        return Err(Fault::Runtime(
            "内部求值已覆盖全部输出，`--backend auto` 没有需要派发的缺口".to_string(),
        ));
    }

    let dir = backend::registry_dir(args)?;
    let registry = backend::load_registry(&dir)?;
    let mut full = Vec::new();
    let mut notes = Vec::new();
    for entry in registry.entries() {
        let coverage = backend_coverage(&registry, entry, computation, &missing);
        if coverage.is_full() {
            full.push(entry.manifest.id.clone());
        } else {
            notes.push(format!("{}：{}", entry.manifest.id, coverage.gaps_text()));
        }
    }

    match full.as_slice() {
        [only] => {
            eprintln!(
                "[auto] 唯一全覆盖后端 `{only}`（覆盖 {} 条缺失输出）",
                missing.len()
            );
            Ok(Some(only.clone()))
        }
        [] => {
            eprintln!(
                "[auto] 没有后端覆盖全部 {} 条缺失输出，尝试逐片匹配：\n  {}",
                missing.len(),
                notes.join("\n  ")
            );
            Ok(None)
        }
        many => {
            let mut ids = many.to_vec();
            ids.sort();
            let shard_count = ids
                .iter()
                .filter(|id| registry.get(id).is_some_and(execution::supports_shards))
                .count();
            if shard_count >= 2 {
                eprintln!("[auto] 多个全覆盖后端声明支持分片，按稳定顺序分配");
                Ok(None)
            } else {
                let chosen = ids[0].clone();
                eprintln!(
                    "[auto] 多个全覆盖后端中按 id 选择 `{chosen}`；分片协议声明不足，使用整包"
                );
                Ok(Some(chosen))
            }
        }
    }
}

/// 注册目录可选：给了 `--dir` 或 `ATLAS_BACKENDS` 才解析。
fn optional_registry(args: &Args) -> Result<Option<BackendRegistry>, Fault> {
    let declared = args.flag("dir").is_some()
        || std::env::var("ATLAS_BACKENDS")
            .map(|dir| !dir.trim().is_empty())
            .unwrap_or(false);
    if !declared {
        return Ok(None);
    }
    Ok(Some(backend::load_registry(&backend::registry_dir(args)?)?))
}

/// `atlas compute explain`：只读报告，不执行外部。
fn explain(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["json"])?;
    let path = args.at(0, "计算包")?;
    let computation = read_computation(path)?;
    let violations = computation.violations();
    if !violations.is_empty() {
        println!("[fail] {}：{} 条违规", path, violations.len());
        for violation in &violations {
            println!("  - {violation}");
        }
        return Err(Fault::Runtime(format!(
            "{path} 不合格：{} 条违规",
            violations.len()
        )));
    }

    let evaluation = evaluate_with_values(&computation).map_err(Fault::Runtime)?;
    let missing = missing_outputs(&computation, &evaluation);
    let registry = optional_registry(&args)?;
    let mut per_output = Vec::new();
    let mut backend_rows = Vec::new();
    let mut full = Vec::new();

    if let Some(registry) = &registry {
        let coverages: Vec<(&atlas_backend::BackendEntry, BackendCoverage)> = registry
            .entries()
            .iter()
            .map(|entry| {
                (
                    entry,
                    backend_coverage(registry, entry, &computation, &missing),
                )
            })
            .collect();

        for output in &missing {
            let status = evaluation
                .result
                .outputs
                .iter()
                .find(|item| item.id == output.id);
            let mut candidates = Vec::new();
            let mut rejected = Vec::new();
            for (entry, coverage) in &coverages {
                let id = entry.manifest.id.as_str();
                if coverage.covers.iter().any(|item| item == &output.id) {
                    candidates.push(id.to_string());
                } else if let Some(reason) = coverage.gap_reason(&output.id) {
                    rejected.push(json!({"backend": id, "reason": reason}));
                }
            }
            // 输出可以省略身份字段：报告里给补齐后的生效值，不写 null。
            let identity = computation
                .output_identity(output)
                .unwrap_or_else(|| output.resolved_identity(None));
            per_output.push(json!({
                "id": output.id,
                "node": output.node,
                "quantity": identity.quantity,
                "pathway": identity.pathway,
                "unit": identity.unit,
                "internal_status": status.map(|item| item.status.as_str()).unwrap_or("missing"),
                "internal_reason": status.and_then(|item| item.reason.clone()),
                "candidates": candidates,
                "rejected": rejected,
            }));
        }

        for (entry, coverage) in &coverages {
            if coverage.is_full() && !missing.is_empty() {
                full.push(entry.manifest.id.clone());
            }
            backend_rows.push(json!({
                "backend": entry.manifest.id,
                "transport": entry.manifest.transport.kind.as_str(),
                "available": entry.manifest.available,
                "covers": coverage.covers,
                "gaps": coverage.gaps
                    .iter()
                    .map(|(id, reason)| format!("{id}：{reason}"))
                    .collect::<Vec<_>>(),
            }));
        }
    }

    let report = json!({
        "command": "compute explain",
        "computation": computation.id,
        "internal_status": evaluation.result.status.as_str(),
        "outputs_total": computation.outputs.len(),
        "missing": per_output,
        "backends": backend_rows,
        "full_coverage": full,
    });

    if args.switch("json") {
        let text =
            serde_json::to_string_pretty(&report).map_err(|err| Fault::Runtime(err.to_string()))?;
        println!("{text}");
        return Ok(());
    }

    println!(
        "[{}] {}：{} 条输出，{} 条内部缺失",
        evaluation.result.status.as_str(),
        path,
        computation.outputs.len(),
        missing.len()
    );
    if missing.is_empty() {
        println!("  内部已覆盖全部输出；无需外部执行器");
        return Ok(());
    }
    if registry.is_none() {
        println!("  未提供 --dir / ATLAS_BACKENDS：只看内部状态，无法列候选后端");
        return Ok(());
    }
    for item in &per_output {
        println!(
            "  {}（quantity={}，pathway={}，unit={}）",
            item["id"].as_str().unwrap_or(""),
            item["quantity"].as_str().unwrap_or(""),
            item["pathway"].as_str().unwrap_or(""),
            item["unit"].as_str().unwrap_or("")
        );
        println!(
            "    内部：{} — {}",
            item["internal_status"].as_str().unwrap_or("missing"),
            item["internal_reason"].as_str().unwrap_or("无原因")
        );
        let candidates = item["candidates"]
            .as_array()
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| item.as_str().map(str::to_string))
                    .collect::<Vec<_>>()
            })
            .unwrap_or_default();
        if candidates.is_empty() {
            println!("    候选：无");
        } else {
            println!("    候选：{}", candidates.join(", "));
        }
        if let Some(rejected) = item["rejected"].as_array() {
            for item in rejected {
                println!(
                    "    未接：{} — {}",
                    item["backend"].as_str().unwrap_or(""),
                    item["reason"].as_str().unwrap_or("")
                );
            }
        }
    }
    if !full.is_empty() {
        println!("  全覆盖后端：{}", full.join(", "));
    }
    Ok(())
}

/// 把整包交给外部 exec 执行器，并合并内外结果。
fn run_with_backend(
    args: &Args,
    computation: &Computation,
    evaluation: &Evaluation,
    dispatch: &ComputationDispatch,
    backend_id: &str,
) -> Result<ComputationResult, Fault> {
    if backend_id.trim().is_empty() {
        return Err(Fault::Usage(
            "--backend 是空字符串；必须给出注册目录里的后端 id".to_string(),
        ));
    }
    let dir = backend::registry_dir(args)?;
    let registry = backend::load_registry(&dir)?;
    let entry = registry.get(backend_id).ok_or_else(|| {
        Fault::Runtime(format!(
            "注册目录 `{}` 里没有后端 `{backend_id}`；可用：{}",
            dir.display(),
            registry
                .entries()
                .iter()
                .map(|item| item.manifest.id.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        ))
    })?;
    let transport = entry.manifest.transport.kind.as_str();
    if transport != "exec" {
        return Err(Fault::Runtime(format!(
            "后端 `{backend_id}` 的 transport 是 `{transport}`；整包算术目前只经 exec 传输（stdin 写 JSON、stdout 读一条 JSON）"
        )));
    }

    let payload = serde_json::to_vec(dispatch)
        .map_err(|err| Fault::Runtime(format!("派发包序列化失败：{err}")))?;
    let request_digest = ExecutionReceipt::request_digest(dispatch);
    let inputs_digest = ExecutionReceipt::resolved_inputs_digest(&dispatch.resolved);
    let run = execution::exec_backend(
        args,
        entry,
        &payload,
        None,
        &request_digest,
        &inputs_digest,
    )?;
    let external = &run.result;

    let dispatch = build_dispatch(computation, evaluation);
    let mut merged = merge(
        computation,
        evaluation,
        external,
        backend_id,
        &dispatch,
        Some(run.elapsed_ms),
    )
    .map_err(Fault::Runtime)?;
    record_cache(&mut merged, &run);

    let adopted = merged
        .meta
        .get("adopted_outputs")
        .and_then(|value| value.as_u64());
    eprintln!(
        "[backend] {} 执行完成（exit={}，{} ms，外部补上 {} 条输出{}）",
        backend_id,
        run.exit_code
            .map(|code| code.to_string())
            .unwrap_or_else(|| "-".to_string()),
        run.elapsed_ms,
        adopted.map_or_else(|| "未知（缺失）".to_string(), |count| count.to_string()),
        if run.cache_hit { "，cache hit" } else { "" }
    );
    Ok(merged)
}

/// 把一次执行的内容寻址缓存信息记进合并结果（用于审计）。
fn record_cache(result: &mut ComputationResult, run: &execution::BackendRun) {
    let Some(key) = run.cache_key.as_ref() else {
        return;
    };
    result.meta.insert(
        "cache_key".to_string(),
        serde_json::Value::String(key.clone()),
    );
    result.meta.insert(
        "cache_hit".to_string(),
        serde_json::Value::Bool(run.cache_hit),
    );
    result.provenance.meta.insert(
        "cache_key".to_string(),
        serde_json::Value::String(key.clone()),
    );
    result.provenance.meta.insert(
        "cache_hit".to_string(),
        serde_json::Value::Bool(run.cache_hit),
    );
}

fn emit(args: &Args, result: &ComputationResult) -> Result<(), Fault> {
    let violations = result.violations();
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "结果自检失败（这是 Atlas 的 bug）：{}",
            violations.join("；")
        )));
    }

    match args.flag("out") {
        Some(output) => {
            crate::jsonio::write_json(output, result)?;
            println!("[{}] {output}", result.status.as_str());
        }
        None => {
            let text = serde_json::to_string_pretty(result)
                .map_err(|err| Fault::Runtime(err.to_string()))?;
            println!("{text}");
        }
    }
    Ok(())
}

fn report_needs_backend(result: &ComputationResult) {
    if result.provenance.needs_backend.is_empty() {
        return;
    }
    eprintln!(
        "[needs_backend] {} 个节点需要外部执行器（整包算术可原样转交）：",
        result.provenance.needs_backend.len()
    );
    for item in &result.provenance.needs_backend {
        eprintln!(
            "  - {} op={} ports={}",
            item.node,
            item.op,
            item.ports.join(",")
        );
    }
}

fn head(text: &str, limit: usize) -> String {
    text.chars().take(limit).collect()
}
