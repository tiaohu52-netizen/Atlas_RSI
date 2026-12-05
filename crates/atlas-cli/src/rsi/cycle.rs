//! 循环子命令：一轮递归循环怎么跑。

use super::cooperation::closure_from;
use super::lab::build_loop_lab_dispatcher;
use super::*;

pub(super) fn loop_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &["auto-lab"])?;
    let lab_artifact = args.flag("lab-artifact").map(str::to_string);
    let lab_op = args.flag("lab-op").unwrap_or("auto").to_string();
    if !matches!(
        lab_op.as_str(),
        "auto" | "specimen" | "paper" | "transformer" | "discover"
    ) {
        return Err(Fault::Usage(format!(
            "--lab-op 必须是 auto|specimen|paper|transformer|discover，收到 `{lab_op}`"
        )));
    }
    let auto_lab = args.switch("auto-lab") || lab_artifact.is_some() || args.flag("lab-op").is_some();
    let store_path = args.flag("store").map(Path::new);
    let follow_up_rounds: u32 = opt_number(&args, "follow-up-rounds", 0u32);
    let promote_methods_path = args.flag("promote-methods").map(Path::new);

    let mut request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<RsiClosedLoopRequest, _>(Path::new(path))?
    } else {
        let mut req = RsiClosedLoopRequest::standard(
            opt_number(&args, "seed", 7u64),
            opt_number(&args, "rounds", 2u32),
            closure_from(&args)?,
        );
        if args.flag("difficulty").is_some() {
            req.difficulty = opt_number(&args, "difficulty", 2u32);
        }
        if args.flag("rsi-rounds").is_some() {
            req.rsi_rounds = opt_number(&args, "rsi-rounds", 2u32);
        }
        if args.flag("candidates").is_some() {
            req.candidates_per_round = opt_number(&args, "candidates", 4u32);
        }
        req
    };
    if auto_lab {
        request.auto_dispatch_lab = true;
    }

    let lab_dispatcher = if request.auto_dispatch_lab {
        Some(build_loop_lab_dispatcher(store_path, lab_artifact, lab_op))
    } else {
        None
    };

    let event_observer = Arc::new(atlas_recursion::rsi::EventLogObserver::default());
    let observers: Vec<Arc<dyn RsiObserver>> = vec![event_observer.clone()];
    let mut report = atlas_recursion::run_closed_loop_with_lab(
        &request,
        &observers,
        lab_dispatcher.as_ref(),
    )
    .map_err(|error| Fault::Runtime(format!("闭环 RSI 失败：{}", error.reason())))?;

    let mut collected_events: Vec<serde_json::Value> = event_observer
        .events()
        .into_iter()
        .map(serde_json::to_value)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| Fault::Runtime(format!("序列化 RSI 事件失败：{error}")))?;
    let mut all_discovered = report.discovered_formulas();

    let violations = closed_loop_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "闭环 RSI 复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }

    if follow_up_rounds > 0 {
        let mut deduper = atlas_recursion::rsi::RsiTriggerDeduper::default();
        let mut current_req = request.clone();
        for cycle in 1..=follow_up_rounds {
            let events = event_observer.events();
            let Some(completed) = events
                .iter()
                .rev()
                .find(|ev| ev.kind == atlas_recursion::rsi::RsiEventKind::LoopCompleted)
            else {
                break;
            };
            let reason = format!("follow_up_cycle:{cycle}:debts={}", report.catalog_debts_final);
            let next_seed = current_req.seed.wrapping_add(cycle as u64);
            let mut next_req = current_req.clone();
            next_req.seed = next_seed;
            next_req.initial_model = report.final_model.clone();
            for artifact in &report.lab_artifacts {
                if !next_req
                    .lab_artifacts
                    .iter()
                    .any(|existing| existing.digest == artifact.digest && existing.id == artifact.id)
                {
                    next_req.lab_artifacts.push(artifact.clone());
                }
                if !next_req.closure.available.contains(&artifact.schema) {
                    next_req.closure.available.push(artifact.schema.clone());
                }
            }
            next_req.closure.available.sort();
            next_req.closure.available.dedup();

            let req_digest = format!(
                "{}",
                atlas_digest::sha256_prefixed(
                    serde_json::to_vec(&next_req)
                        .map_err(|e| Fault::Runtime(e.to_string()))?
                        .as_slice()
                )
            );
            let Some(trigger) = deduper
                .propose_once(completed, "autonomous_continuation", reason, req_digest)
                .map_err(|e| Fault::Runtime(e.reason().to_string()))?
            else {
                break;
            };
            collected_events.push(
                serde_json::to_value(&trigger)
                    .map_err(|error| Fault::Runtime(format!("序列化触发提案失败：{error}")))?,
            );

            let cycle_observer = Arc::new(atlas_recursion::rsi::EventLogObserver::default());
            let cycle_observers: Vec<Arc<dyn RsiObserver>> = vec![cycle_observer.clone()];
            let next_report = atlas_recursion::run_closed_loop_with_lab(
                &next_req,
                &cycle_observers,
                lab_dispatcher.as_ref(),
            )
            .map_err(|error| Fault::Runtime(format!("续跑闭环 RSI 失败：{}", error.reason())))?;
            let next_violations = closed_loop_violations(&next_report);
            if !next_violations.is_empty() {
                return Err(Fault::Runtime(format!(
                    "续跑闭环 RSI 复算自检失败：{}",
                    next_violations.join("；")
                )));
            }
            for ev in cycle_observer.events() {
                collected_events.push(
                    serde_json::to_value(ev)
                        .map_err(|error| Fault::Runtime(format!("序列化续跑事件失败：{error}")))?,
                );
            }
            for f in next_report.discovered_formulas() {
                if !all_discovered.iter().any(|seen| seen.name == f.name) {
                    all_discovered.push(f);
                }
            }
            current_req = next_req;
            report = next_report;
        }
    }

    if let Some(path) = promote_methods_path {
        let borrowed: Vec<(&str, &str, &str)> = all_discovered
            .iter()
            .map(|f| {
                (
                    f.name.as_str(),
                    f.source.as_str(),
                    f.solves_kinds.first().map(String::as_str).unwrap_or(f.name.as_str()),
                )
            })
            .collect();
        let manifest = atlas_assembly::math_methods::discovered_formulas_manifest(&borrowed)
            .map_err(Fault::Runtime)?;
        crate::jsonio::write_json(path, &manifest)?;
    }

    if let Some(path) = args.flag("events-out") {
        let file = File::create(path)
            .map_err(|error| Fault::Runtime(format!("创建 RSI 事件文件失败：{error}")))?;
        let mut writer = BufWriter::new(file);
        for event in &collected_events {
            serde_json::to_writer(&mut writer, event)
                .map_err(|error| Fault::Runtime(format!("序列化 RSI 事件失败：{error}")))?;
            writer
                .write_all(b"\n")
                .map_err(|error| Fault::Runtime(format!("写入 RSI 事件失败：{error}")))?;
        }
        writer
            .flush()
            .map_err(|error| Fault::Runtime(format!("刷新 RSI 事件文件失败：{error}")))?;
    }

    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi loop: {} 轮闭环，初始目录债务 {}（入口 {}，结束 {}）；有效虚构挑战 {}，Atlas 采纳改进 {}，C6 燃烧任务 {}，认识论分层 {}，实验工件 {}（authority={}）",
        report.rounds.len(),
        report.initial_catalog_debt_tickets,
        report.catalog_entry_ports,
        report.catalog_debts_final,
        report.total_accepted_challenges,
        report.total_accepted_atlas_improvements,
        report.total_debt_burned,
        report.latest_epistemic_level,
        report.lab_artifacts.len(),
        report.authority,
    );
    Ok(())
}
