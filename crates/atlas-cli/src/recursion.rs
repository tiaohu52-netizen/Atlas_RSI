//! `atlas recursion`：在 Atlas 里跑一轮递归范式。
//!
//! 读取版本化状态，调用轮次核，输出可由 `atlas check` 复算的报告。

use std::collections::BTreeMap;
use std::path::Path;

use atlas_assembly::TypedValue;
use serde_json::Value;

use crate::{Args, Fault};

const USAGE: &str = "\
用法:
  atlas recursion next <request.json> [--prior <previous-report.json>] [--out <report.json>]
  atlas recursion transition <prior-request.json> --receipts <receipts.json> [--report <round-report.json>]
        [--out <next-request.json>] [--transition-out <transition.json>]
  atlas recursion chain --reports <report1.json,report2.json,…> [--out <chain.json>]
  atlas recursion improve-kernel-audit <request.json> [--out <plan.json>]
  atlas recursion collect-evidence <request.json> [--out <collection.json>]

next 按请求的 schema 分派。request/1 产生 report/1，request/2 产生跨层 report/2。
从 v2 第 2 轮起，--prior 必须给上一轮完整 report/2，当前请求的 prior_report
必须等于该报告的 report_digest。轮次只产生具名缺口、提案和不动点证据。

transition 把第 k 轮的动作回执接成第 k+1 轮状态（atlas.state_transition/2）：
动作取自核重算的本轮报告（--report 可显式给生成环轮次的 report/2，缺省时核做
结构性重算，生成环动作会因无报告被拒），回执文件是 ActionReceipt2 数组
（done 必须带类型化产物且过各组件判定核自证，failed/skipped 带原因不带产物）。
next 必须等于 apply_transition_2 重算，违例即拒绝、不落盘。

chain 把若干份 report/2 拼成 atlas.foundry_recursion_chain/2：每轮内嵌完整报告，
摘要逐轮重算、prior_report 链向前绑定；断链即拒绝、不落盘。

improve-kernel-audit 的输入是 atlas.kernel_improve_request/1（内核改进提案 + 当前仪器自述 +
逐阶段证据 + 可选用户裁定），输出 atlas.kernel_improvement_plan/1：八阶段的声明/生效状态、
下一个该做的阶段、动作半环边界。它不执行任何阶段——差分/校准/门控/失效重验由各自
operation 产出证据后喂进来，批准与新 code_version 永远留给用户与外部执行器。

collect-evidence 的输入是 atlas.gate_evidence_request/1（改进提案 + 逐条上游产物本体：
foundry.axis_twins / equivalence.divergence / envelope.assess），输出
atlas.gate_evidence_collection/1：逐需求的 satisfied/refuted/missing 判定、未收集原因、
守恒计数与裁定预览。每条上游产物先过它自己 crate 的判定核自证，不自证一律降级 missing；
收集证据不是执行、不是批准（authority 恒 proposal），产物可直接喂 recursion.gate_proposal。

报告里的动作不在这里执行；执行后用 transition 把回执接成下一轮请求，并把
prior_report 指向上一份报告的 report_digest，就构成可审计的递归链。";

/// 子命令入口。
pub(crate) fn run(argv: &[String]) -> Result<(), Fault> {
    if crate::args::print_help(USAGE, argv) {
        return Ok(());
    }
    let Some(command) = argv.first() else {
        return Err(Fault::Usage(USAGE.to_string()));
    };
    match command.as_str() {
        "-h" | "--help" | "help" => {
            println!("{USAGE}");
            Ok(())
        }
        "next" => next(&argv[1..]),
        "transition" => transition_command(&argv[1..]),
        "chain" => chain_command(&argv[1..]),
        "improve-kernel-audit" => improve_kernel_command(&argv[1..]),
        "collect-evidence" => collect_evidence_command(&argv[1..]),
        other => Err(Fault::Usage(format!(
            "未知 recursion 子命令 `{other}`\n{USAGE}"
        ))),
    }
}

fn next(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage(USAGE.to_string()))?;
    let value: Value = crate::jsonio::read_json(Path::new(path))?;
    match value.get("schema").and_then(Value::as_str) {
        Some(atlas_recursion::SCHEMA_RECURSION_REQUEST_2) => {
            return next_v2(&args, value);
        }
        Some(atlas_recursion::SCHEMA_RECURSION_REQUEST) => {}
        schema => {
            return Err(Fault::Runtime(format!("不支持的递归请求 schema：{schema:?}")));
        }
    }
    if args.flag("prior").is_some() {
        return Err(Fault::Usage("--prior 用于 atlas.recursion_request/2".into()));
    }
    let request: atlas_recursion::RecursionRequest = serde_json::from_value(value).map_err(|error| {
        Fault::Runtime(format!(
            "无法按 atlas.recursion_request/1 解析 `{path}`：{error}"
        ))
    })?;
    let report = atlas_recursion::next_round(&request);
    let violations = atlas_recursion::recursion_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "轮次核自检失败（Atlas 缺陷，不是输入的错）：{}",
            violations.join("；")
        )));
    }
    let value =
        serde_json::to_value(&report).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &value),
        None => {
            let text = serde_json::to_string_pretty(&value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
            Ok(())
        }
    }?;
    eprintln!(
        "recursion round {}: 缺口 {}、动作 {}、converged={}",
        report.round,
        report.gaps.len(),
        report.actions.len(),
        report.convergence.converged
    );
    Ok(())
}

fn next_v2(args: &Args, mut request: Value) -> Result<(), Fault> {
    let mut request2: atlas_recursion::RecursionRequest2 = serde_json::from_value(request.clone())
        .map_err(|error| Fault::Runtime(format!("无法按 atlas.recursion_request/2 解析：{error}")))?;
    // 可信注入只在调用方真的带来了能力主张时发生：提供的 closure / measurement_basis_request
    // 会被重投影到当前 live Catalog 并附 attestation。两者皆缺时请求保持原样，由核如实产出
    // closure_missing / measurement_basis_missing 缺口——CLI 不替调用方编造能力面。
    let declares_r3 = request2.layers.iter().any(|layer| layer == atlas_recursion::LAYER_R3);
    if declares_r3 && (request2.closure.is_some() || request2.measurement_basis_request.is_some()) {
        let (catalog, approved) = crate::catalog::discover()?;
        let operations = crate::capability::operation_specs(&catalog)?;
        if let Some(closure) = request2.closure.as_ref() {
            let closure_request = atlas_capability::CapabilityClosureRequest {
                schema: atlas_capability::SCHEMA_CLOSURE_REQUEST.into(),
                available: closure.request.available.clone(),
                operations: operations.clone(),
                max_depth: closure.request.max_depth,
                max_nodes: closure.request.max_nodes,
            };
            request2.closure = Some(atlas_capability::capability_closure(&closure_request));
        }
        if let Some(basis) = request2.measurement_basis_request.as_ref() {
            request2.measurement_basis_request = Some(atlas_capability::MeasurementBasisRequest {
                schema: atlas_capability::SCHEMA_MEASUREMENT_BASIS_REQUEST.into(),
                candidates: basis.candidates.clone(),
                targets: request2.measurement_targets.clone(),
                operations: operations.clone(),
                exact_limit: basis.exact_limit,
            });
        }
        let context = crate::catalog::check_context(&catalog, &approved)?;
        request2.catalog_attestation = Some(context.attestation());
        request = serde_json::to_value(request2)
            .map_err(|error| Fault::Runtime(format!("无法序列化可信 R3 请求：{error}")))?;
    }
    let mut inputs = BTreeMap::from([(
        "request".into(),
        TypedValue {
            schema: atlas_recursion::SCHEMA_RECURSION_REQUEST_2.into(),
            value: request,
        },
    )]);
    if let Some(path) = args.flag("prior") {
        inputs.insert(
            "prior".into(),
            TypedValue {
                schema: atlas_recursion::SCHEMA_RECURSION_REPORT_2.into(),
                value: crate::jsonio::read_json(path)?,
            },
        );
    }
    let (catalog, _approved) = crate::catalog::discover()?;
    let result = catalog.invoke(atlas_recursion::OP_NEXT_ROUND_2, &inputs);
    let report = result.output.ok_or_else(|| {
        let issues = result.issues.iter().map(|issue| issue.message.as_str()).collect::<Vec<_>>();
        Fault::Runtime(format!("跨层递归失败：{}", issues.join("；")))
    })?;
    crate::jsonio::emit(args, &report.value)
}

fn improve_kernel_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage(USAGE.to_string()))?;
    let value = crate::jsonio::read_json(Path::new(path))?;
    let mut request: atlas_recursion::KernelImproveRequest =
        serde_json::from_value(value).map_err(|error| {
            Fault::Runtime(format!(
                "无法按 atlas.kernel_improve_request/1 解析 `{path}`：{error}"
            ))
        })?;
    verify_stage_evidence(&mut request)?;
    let plan = atlas_recursion::improve_kernel(request)
        .map_err(|error| Fault::Runtime(error.reason().to_string()))?;
    let violations = atlas_recursion::kernel_improvement_plan_violations(&plan);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "回路编排自检失败（Atlas 缺陷，不是输入的错）：{}",
            violations.join("；")
        )));
    }
    let value = serde_json::to_value(&plan).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &value),
        None => {
            let text = serde_json::to_string_pretty(&value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
            Ok(())
        }
    }?;
    let blocked = plan
        .stages
        .iter()
        .filter(|line| line.status == atlas_recursion::STAGE_BLOCKED)
        .count();
    eprintln!(
        "recursion improve-kernel-audit: complete={}、下一步 `{}`、被前序挡住 {} 个阶段、动作半环 {:?}",
        plan.complete, plan.next_stage, blocked, plan.action_boundary
    );
    Ok(())
}

fn collect_evidence_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage(USAGE.to_string()))?;
    let value = crate::jsonio::read_json(Path::new(path))?;
    let request: atlas_recursion::GateEvidenceRequest =
        serde_json::from_value(value).map_err(|error| {
            Fault::Runtime(format!(
                "无法按 atlas.gate_evidence_request/1 解析 `{path}`：{error}"
            ))
        })?;
    let collection = atlas_recursion::collect_gate_evidence(request)
        .map_err(|error| Fault::Runtime(error.reason().to_string()))?;
    let violations = atlas_recursion::gate_evidence_collection_violations(&collection);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "证据收集自检失败（Atlas 缺陷，不是输入的错）：{}",
            violations.join("；")
        )));
    }
    let value =
        serde_json::to_value(&collection).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &value),
        None => {
            let text = serde_json::to_string_pretty(&value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
            Ok(())
        }
    }?;
    let uncollected: Vec<&str> = collection
        .uncollected
        .iter()
        .map(|item| item.requirement.as_str())
        .collect();
    eprintln!(
        "recursion collect-evidence: 需求 {}、满足 {}、反驳 {}、缺失 {}、预览 `{}`、未收集 {:?}",
        collection.counts.requirements,
        collection.counts.satisfied,
        collection.counts.refuted,
        collection.counts.missing,
        collection.verdict_preview,
        uncollected
    );
    Ok(())
}

/// 把第 k 轮的动作回执接成第 k+1 轮状态（atlas.state_transition/2）。
fn transition_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args
        .positional
        .first()
        .ok_or_else(|| Fault::Usage(USAGE.to_string()))?;
    let value: Value = crate::jsonio::read_json(Path::new(path))?;
    if value.get("schema").and_then(Value::as_str) != Some(atlas_recursion::SCHEMA_RECURSION_REQUEST_2) {
        return Err(Fault::Runtime(
            "transition 的 prior 必须是 atlas.recursion_request/2（用 `atlas recursion next` 先算出本轮报告）"
                .into(),
        ));
    }
    let prior: atlas_recursion::RecursionRequest2 = serde_json::from_value(value).map_err(|error| {
        Fault::Runtime(format!("无法按 atlas.recursion_request/2 解析 `{path}`：{error}"))
    })?;

    // 本轮报告：显式提供（生成环轮次）或结构性重算。
    let report: atlas_recursion::RecursionReport2 = match args.flag("report") {
        Some(report_path) => {
            let report_value: Value = crate::jsonio::read_json(Path::new(&report_path))?;
            let report: atlas_recursion::RecursionReport2 = serde_json::from_value(report_value)
                .map_err(|error| {
                    Fault::Runtime(format!(
                        "无法按 atlas.recursion_report/2 解析 `{report_path}`：{error}"
                    ))
                })?;
            if serde_json::to_value(&report.request).map_err(|error| Fault::Runtime(error.to_string()))?
                != serde_json::to_value(&prior).map_err(|error| Fault::Runtime(error.to_string()))?
            {
                return Err(Fault::Runtime(
                    "内嵌 report.request 必须等于 prior（S_k）：报告与请求不是同一轮状态".into(),
                ));
            }
            report
        }
        None => atlas_recursion::next_round_2(None, &prior),
    };

    // 回执：数组或 {"receipts": […]}。
    let receipts_path = args.flag("receipts").ok_or_else(|| {
        Fault::Usage("transition 需要 --receipts <receipts.json>（ActionReceipt2 数组）".into())
    })?;
    let receipts_value: Value = crate::jsonio::read_json(Path::new(&receipts_path))?;
    let raw_receipts = if receipts_value.is_array() {
        receipts_value
    } else {
        receipts_value
            .get("receipts")
            .cloned()
            .ok_or_else(|| Fault::Usage("--receipts 必须是回执数组或 {{\"receipts\": […]}}".into()))?
    };
    let receipts: Vec<atlas_recursion::ActionReceipt2> =
        serde_json::from_value(raw_receipts).map_err(|error| {
            Fault::Runtime(format!("无法按 atlas.state_transition/2 的回执解析：{error}"))
        })?;

    let next = atlas_recursion::apply_transition_2(
        &prior,
        &report.actions,
        &receipts,
        &report.report_digest,
    );
    let transition = atlas_recursion::StateTransition2 {
        schema: atlas_recursion::SCHEMA_STATE_TRANSITION_2.into(),
        id: prior.id.clone(),
        round: prior.round + 1,
        prior,
        actions: report.actions.clone(),
        receipts,
        next,
        prior_report_digest: report.report_digest.clone(),
        report: Some(report),
    };
    let violations = atlas_recursion::transition_violations_2(&transition);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "跨层转移被拒（atlas 缺陷不是输入的错时请先查报告与回执）：{}",
            violations.join("；")
        )));
    }

    let transition_value =
        serde_json::to_value(&transition).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &transition.next)?,
        None => return Err(Fault::Usage("transition 需要 --out <next-request.json>".into())),
    }
    match args.flag("transition-out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &transition_value)?,
        None => {
            let text = serde_json::to_string_pretty(&transition_value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
        }
    }
    let done = transition
        .receipts
        .iter()
        .filter(|receipt| receipt.status == atlas_recursion::RECEIPT_DONE)
        .count();
    let failed = transition
        .receipts
        .iter()
        .filter(|receipt| receipt.status == atlas_recursion::RECEIPT_FAILED)
        .count();
    let skipped = transition
        .receipts
        .iter()
        .filter(|receipt| receipt.status == atlas_recursion::RECEIPT_SKIPPED)
        .count();
    eprintln!(
        "recursion transition {}→{}: 动作 {}、回执 done={done}/failed={failed}/skipped={skipped}、转移产物已过 transition_sound_2",
        transition.round - 1,
        transition.round,
        transition.actions.len()
    );
    Ok(())
}

/// 把若干份 report/2 拼成 atlas.foundry_recursion_chain/2（断链即拒绝）。
fn chain_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let reports_flag = args.flag("reports").ok_or_else(|| {
        Fault::Usage("chain 需要 --reports <report1.json,report2.json,…>".into())
    })?;
    let paths: Vec<&str> = reports_flag.split(',').map(str::trim).filter(|p| !p.is_empty()).collect();
    if paths.is_empty() {
        return Err(Fault::Usage("--reports 不能为空".into()));
    }
    let mut rounds = Vec::with_capacity(paths.len());
    for (index, path) in paths.iter().enumerate() {
        let value: Value = crate::jsonio::read_json(Path::new(path))?;
        let report: atlas_recursion::RecursionReport2 = serde_json::from_value(value)
            .map_err(|error| {
                Fault::Runtime(format!("无法按 atlas.recursion_report/2 解析 `{path}`：{error}"))
            })?;
        if report.round != (index as u64) + 1 {
            return Err(Fault::Runtime(format!(
                "`{path}` 的轮次是 {}，链要求第 {} 份报告的轮次是 {}（从 1 连续）",
                report.round,
                index + 1,
                index + 1
            )));
        }
        rounds.push(atlas_recursion::ChainRound2 {
            round: report.round,
            request: path.to_string(),
            report_ref: path.to_string(),
            request_digest: report.request_digest.clone(),
            report_digest: report.report_digest.clone(),
            next_state_digest: report.next_state_digest.clone(),
            gaps: report.gaps.iter().map(|gap| gap.kind.clone()).collect(),
            actions: report.actions.len() as u64,
            converged: report.convergence.converged,
            report: Some(report),
        });
    }
    let converged = rounds.iter().filter(|round| round.converged).count() as u64;
    let chain = atlas_recursion::RecursionChain2 {
        schema: atlas_recursion::SCHEMA_FOUNDRY_CHAIN_2.into(),
        generator: "atlas recursion chain".into(),
        generator_version: env!("CARGO_PKG_VERSION").into(),
        counts: atlas_recursion::ChainCounts { rounds: rounds.len() as u64, converged },
        chain_linked: true,
        rounds,
    };
    let violations = atlas_recursion::chain_violations_2(&chain);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "递归链断链或摘要不一致（不落盘）：{}",
            violations.join("；")
        )));
    }
    let value = serde_json::to_value(&chain).map_err(|error| Fault::Runtime(error.to_string()))?;
    match args.flag("out") {
        Some(out) => crate::jsonio::write_json(Path::new(out), &value)?,
        None => {
            let text = serde_json::to_string_pretty(&value)
                .map_err(|error| Fault::Runtime(error.to_string()))?;
            println!("{text}");
        }
    }
    eprintln!(
        "recursion chain: {} 轮、收敛 {} 轮、chain_linked=true（chain_sound_2 复算一致）",
        chain.counts.rounds, chain.counts.converged
    );
    Ok(())
}

/// StageEvidence 的 CLI 信任边界核验（与 `catalog::check_context` 同构）。
///
/// `improve_kernel` 的核按宪法不加载工件；**声明了 satisfied / refuted 的阶段证据**
/// 必须在 CLI 信任边界上对得上真实产物：`reference` 必须解析为存在的 JSON 产物，
/// 且通过三层闸（schema → lint → 产物反推）。任何一条对不上即 fail-closed 拒绝执行
/// 核算——不透明字符串不能冒充证据（审计队列：improve-kernel-audit opaque evidence）。
fn verify_stage_evidence(
    request: &mut atlas_recursion::KernelImproveRequest,
) -> Result<(), Fault> {
    for evidence in &mut request.evidence {
        if evidence.status != atlas_recursion::EVIDENCE_SATISFIED
            && evidence.status != atlas_recursion::EVIDENCE_REFUTED
        {
            continue;
        }
        let reference = evidence.reference.trim();
        if reference.is_empty() {
            return Err(Fault::Runtime(format!(
                "阶段 `{}` 声明了 {} 却没有证据指针；缺证据请如实声明 missing，不要冒充",
                evidence.stage, evidence.status
            )));
        }
        let artifact_path = Path::new(reference);
        let artifact: Value = crate::jsonio::read_json(artifact_path).map_err(|error| {
            Fault::Runtime(format!(
                "阶段 `{}` 的证据指针 `{reference}` 不可解析：{error}（satisfied/refuted 必须绑定真实产物）",
                evidence.stage
            ))
        })?;
        let report = atlas_check::check_artifact_auto(&artifact);
        if !report.ok {
            let details = report
                .checks
                .iter()
                .filter(|check| !check.ok)
                .map(|check| format!("{}: {}", check.name, check.details.join("; ")))
                .collect::<Vec<_>>()
                .join("；");
            return Err(Fault::Runtime(format!(
                "阶段 `{}` 的证据产物 `{reference}` 未通过三层闸：{details}",
                evidence.stage
            )));
        }
        // 证据绑定：把产物摘要钉进证据指针，使编排产物里的 satisfied 有据可查。
        let digest = format!("sha256:{}", {
            use sha2::{Digest, Sha256};
            hex::encode(Sha256::digest(serde_json::to_vec(&artifact).map_err(|error| {
                Fault::Runtime(error.to_string())
            })?))
        });
        if !evidence.reference.contains(&digest) {
            evidence.reference = format!("{reference}#artifact_digest={digest}");
        }
    }
    Ok(())
}
