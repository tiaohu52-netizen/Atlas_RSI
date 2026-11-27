//! Compile a natural-language research goal + epistemic precision floor into a validated `TaskRequest`.

use std::collections::BTreeMap;
use std::path::Path;

use atlas_assembly::{InputValue, Invocation, TypedValue};
use atlas_compute::SCHEMA_COMPUTATION;
use serde_json::{json, Value};

use super::hooks::{HookAction, HookEventKind, HookSpec};
use super::task::{Action, StepCondition, StepRequest, TaskRequest, REQUEST_SCHEMA};
use super::validate;
use crate::{jsonio, Args, Fault};

const REPORT_SCHEMA: &str = "atlas.specimen_operator_report/1";

fn slugify(goal: &str) -> String {
    let mut out = String::new();
    for ch in goal.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if (ch == ' ' || ch == '-' || ch == '_') && !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
        if out.len() >= 32 {
            break;
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        "compiled-study".into()
    } else {
        format!("study-{trimmed}")
    }
}

fn worker_step(id: &str, reason: &str, op: &str, payload: Value) -> StepRequest {
    let mut request = match payload {
        Value::Object(map) => map,
        _ => serde_json::Map::new(),
    };
    request.insert("op".into(), Value::String(op.into()));
    let mut step = StepRequest::new(
        id,
        Action::Worker {
            request: Value::Object(request),
            options: BTreeMap::new(),
            bindings: BTreeMap::new(),
            output_schema: Some(REPORT_SCHEMA.into()),
        },
    );
    step.actor = Some("atlas.compile".into());
    step.reason = Some(reason.into());
    step
}

fn formula_step(id: &str, reason: &str, formula: &str, args: &[(&str, f64)]) -> StepRequest {
    let params: Vec<Value> = args
        .iter()
        .map(|(name, val)| json!({"id": name, "role": "artifact", "unit": "scalar", "value": val}))
        .collect();
    let node_args: Vec<Value> = args
        .iter()
        .map(|(name, _)| json!({"port": name, "input": name}))
        .collect();
    let doc = json!({
        "schema": SCHEMA_COMPUTATION,
        "id": format!("compiled-{id}"),
        "inputs": params,
        "nodes": [
            {
                "id": "eval",
                "op": format!("atlas.{formula}"),
                "level": "l2",
                "args": node_args,
                "outputs": [
                    {"name": "value", "identity": {"unit": "scalar", "estimator": "analytic"}}
                ]
            }
        ],
        "outputs": [
            {
                "id": "result",
                "node": "eval",
                "port": "value",
                "quantity": "formula_value",
                "unit": "scalar",
                "estimator": "analytic"
            }
        ]
    });
    let mut inputs = BTreeMap::new();
    inputs.insert(
        "computation".into(),
        InputValue::Inline {
            value: TypedValue {
                schema: SCHEMA_COMPUTATION.into(),
                value: doc,
            },
        },
    );
    let mut step = StepRequest::new(
        id,
        Action::Invoke {
            invocation: Invocation {
                id: None,
                operation: "compute.evaluate".into(),
                inputs,
            },
            variant: None,
        },
    );
    step.actor = Some("atlas.compile".into());
    step.reason = Some(reason.into());
    step
}

fn contains_any(haystack: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| haystack.contains(needle))
}

fn validate_evidence(raw: &str) -> Result<String, Fault> {
    let upper = raw.trim().to_ascii_uppercase();
    if matches!(upper.as_str(), "P0" | "P1" | "P2" | "P3" | "P4") {
        Ok(upper)
    } else {
        Err(Fault::Usage(format!(
            "--evidence 必须是 P0|P1|P2|P3|P4，收到 `{raw}`"
        )))
    }
}

pub(super) fn run(args: &Args, workspace: &Path) -> Result<(), Fault> {
    let goal = args
        .flag("goal")
        .or_else(|| args.positional.get(1).map(String::as_str))
        .ok_or_else(|| Fault::Usage("agent compile 需要 --goal <研究目标>".into()))?
        .trim();
    if goal.is_empty() {
        return Err(Fault::Usage("agent compile 的 --goal 不能为空".into()));
    }

    let evidence_floor = validate_evidence(args.flag("evidence").unwrap_or("P1"))?;
    let budget: u64 = args
        .flag("budget")
        .unwrap_or("4")
        .parse()
        .map_err(|_| Fault::Usage("--budget 必须是正整数".into()))?;
    if budget == 0 {
        return Err(Fault::Usage("--budget 必须 ≥ 1".into()));
    }
    let id = args.flag("id").map(str::to_string).unwrap_or_else(|| slugify(goal));
    let explicit_op = args.flag("operation").map(str::to_ascii_lowercase);
    let explicit_pipe = args.flag("pipeline").map(str::to_string);
    let lower = goal.to_ascii_lowercase();

    let mut steps: Vec<StepRequest> = Vec::new();
    let route_family;
    let mut gaps: Vec<String> = Vec::new();
    let max_step_precision;

    if explicit_op.as_deref() == Some("specimen_bridge")
        || contains_any(&lower, &["idempoten", "bridge", "groebner", "polynomial", "幂等", "桥接", "有理"])
    {
        route_family = "algebraic_p0_bridge";
        max_step_precision = "P0";
        steps.push(worker_step(
            "bridge_roundtrip_idempotency",
            "Verify P0 roundtrip identity and edit-operator idempotency certificates",
            "specimen_bridge",
            json!({
                "action": "idempotency_certificate",
                "operator": "clamp_corner",
                "samples": 4
            }),
        ));
    } else if explicit_op.as_deref() == Some("live_probe")
        || contains_any(&lower, &["diff", "leace", "rome", "int8", "probe", "live", "差分", "擦除", "编辑", "量化"])
    {
        route_family = "live_probe_and_diff_cert";
        max_step_precision = "P1";
        let mode = if contains_any(&lower, &["leace", "擦除"]) {
            "leace_audit"
        } else if contains_any(&lower, &["rome", "编辑"]) {
            "rome_propose"
        } else if contains_any(&lower, &["int8", "量化"]) {
            "outlier_int8_audit"
        } else {
            "diff_certify"
        };
        if mode == "diff_certify" {
            let mut primary = worker_step(
                "diff_certify_check",
                "Certify F1 affine + spectral output delta against logit gap",
                "live_probe",
                json!({
                    "action": "diff_certify",
                    "w_before": [[0.6, -0.2, 0.3], [0.2, 0.5, -0.4], [-0.3, 0.4, 0.5]],
                    "w_after": [[0.602, -0.2, 0.3], [0.2, 0.502, -0.4], [-0.3, 0.4, 0.502]],
                    "x": [0.5, -0.3, 0.4],
                    "eps": 0.01,
                    "logit_gap": 0.5
                }),
            );
            primary.continue_on_non_ready = true;
            steps.push(primary);
            if budget >= 2 {
                let mut fallback = worker_step(
                    "specimen_margin_fallback",
                    "Fallback to white-box Transformer specimen margin certification if diff_certify is undetermined",
                    "specimen_transformer",
                    json!({"action": "hybrid_certify", "prompt_tokens": [1, 2, 4], "eps": 1e-5, "steps": 2}),
                );
                fallback.depends_on.push("diff_certify_check".into());
                fallback.when = Some(StepCondition::Any {
                    conditions: vec![
                        StepCondition::PointerEquals {
                            step: "diff_certify_check".into(),
                            pointer: "/status".into(),
                            equals: json!("undetermined"),
                        },
                        StepCondition::StepStatus {
                            step: "diff_certify_check".into(),
                            status: "needs_component".into(),
                        },
                    ],
                });
                steps.push(fallback);
            }
        } else {
            gaps.push(format!(
                "已为 {mode} 挂载组合流水线；若需针对具体检查点层权重运行，请补充 live session 或实参 matrix 绑定"
            ));
            let pipeline = match mode {
                "leace_audit" => "rome_to_leace_erasure",
                _ => "rome_edit_to_int8_audit",
            };
            steps.push(worker_step(
                "paper_probe_compose",
                "Execute cross-paper diagnostic composition over reference surrogate tensors",
                "paper_gauntlet",
                json!({"action": "compose", "pipeline": pipeline}),
            ));
        }
    } else if explicit_op.as_deref() == Some("specimen_transformer")
        || contains_any(&lower, &["transformer", "hybrid", "moe", "kv", "rope", "zipf", "lifecycle", "自回归", "替身"])
    {
        route_family = "transformer_hybrid_specimen";
        max_step_precision = "P1";
        steps.push(worker_step(
            "transformer_kv_rollout",
            "Verify causal RoPE + RMSNorm autoregressive rollout & KV-cache parity",
            "specimen_transformer",
            json!({"action": "rollout", "prompt_tokens": [1, 3, 5], "steps": 3}),
        ));
        if budget >= 2 {
            let mut cert_step = worker_step(
                "transformer_hybrid_cert",
                "Certify discrete margin-to-flip invariance under continuous perturbation eps",
                "specimen_transformer",
                json!({"action": "hybrid_certify", "prompt_tokens": [1, 2, 4], "eps": 1e-5, "steps": 2}),
            );
            cert_step.depends_on.push("transformer_kv_rollout".into());
            steps.push(cert_step);
        }
        if budget >= 3 {
            let third = if contains_any(&lower, &["zipf", "长尾"]) {
                "zipf_probe"
            } else if contains_any(&lower, &["lifecycle", "生命周期", "遗忘"]) {
                "lifecycle"
            } else {
                "moe_route"
            };
            let mut diag_step = worker_step(
                &format!("transformer_{third}"),
                "Run structural Transformer MoE / lifecycle / distribution diagnostics",
                "specimen_transformer",
                json!({"action": third}),
            );
            diag_step.depends_on.push("transformer_hybrid_cert".into());
            steps.push(diag_step);
        }
    } else if explicit_op.as_deref() == Some("paper_gauntlet")
        || explicit_pipe.is_some()
        || contains_any(&lower, &["paper", "gauntlet", "scaling", "chinchilla", "dpo", "sae", "muon", "dp", "论文", "复现", "公式"])
    {
        route_family = "paper_gauntlet_and_formula";
        max_step_precision = "P0";
        steps.push(formula_step(
            "native_formula_anchor",
            "Evaluate compiled Rust .atlas scalar law via compute.evaluate",
            "paper_sae_welch_coherence_bound",
            &[("n_features", 10.0), ("dim", 6.0)],
        ));
        if budget >= 2 {
            let payload = if let Some(pipe) = explicit_pipe {
                json!({"action": "compose", "pipeline": pipe})
            } else if contains_any(&lower, &["sae", "superposition"]) {
                json!({"action": "compose", "pipeline": "superposition_to_sae_disentangle"})
            } else if contains_any(&lower, &["dpo", "rmsnorm"]) {
                json!({"action": "compose", "pipeline": "dpo_to_rmsnorm_stability"})
            } else if contains_any(&lower, &["chinchilla", "scaling", "lora"]) {
                json!({"action": "compose", "pipeline": "chinchilla_to_lora_budget"})
            } else if contains_any(&lower, &["dp", "collapse"]) {
                json!({"action": "compose", "pipeline": "dpsgd_to_neural_collapse"})
            } else {
                json!({"action": "native_parity"})
            };
            let mut exec_step = worker_step(
                "paper_gauntlet_exec",
                "Run cross-paper gauntlet & Rust formula parity check",
                "paper_gauntlet",
                payload,
            );
            exec_step.depends_on.push("native_formula_anchor".into());
            steps.push(exec_step);
        }
    } else {
        route_family = "general_specimen_starter";
        max_step_precision = "P0";
        steps.push(worker_step(
            "native_formula_parity",
            "Verify native Rust .atlas formula parity against Python law evaluators",
            "paper_gauntlet",
            json!({"action": "native_parity"}),
        ));
        if budget >= 2 {
            let mut probe_step = worker_step(
                "hybrid_margin_probe",
                "Run hybrid discrete x continuous Transformer margin probe",
                "specimen_transformer",
                json!({"action": "hybrid_certify", "prompt_tokens": [1, 2, 4], "eps": 1e-5, "steps": 2}),
            );
            probe_step.depends_on.push("native_formula_parity".into());
            steps.push(probe_step);
        }
        gaps.push("未识别特定真实检查点或外部数据路径；已编译原生对账与混成替身诊断起点".into());
    }

    steps.truncate(budget as usize);
    if evidence_floor == "P0" && max_step_precision != "P0" {
        gaps.push(format!(
            "请求要求最低证据级别 {evidence_floor}，而所选连续/实证算子最高提供 {max_step_precision} 证书；已如实保留精度层级不降格假称 P0"
        ));
    }

    let hooks = vec![
        HookSpec {
            event: HookEventKind::PreStep,
            target: None,
            match_status: None,
            action: HookAction::EmitTelemetry {
                channel: "workflow.lifecycle".into(),
                tag: Some(route_family.into()),
            },
        },
        HookSpec {
            event: HookEventKind::PostStep,
            target: None,
            match_status: None,
            action: HookAction::EmitTelemetry {
                channel: "workflow.lifecycle".into(),
                tag: Some(format!("{route_family}.done")),
            },
        },
    ];

    let task = TaskRequest {
        schema: REQUEST_SCHEMA.into(),
        id,
        goal: goal.into(),
        budget: budget.max(steps.len() as u64),
        workspace: Some(workspace.to_path_buf()),
        store: None,
        solve: None,
        auto_promote: false,
        hooks,
        steps,
    };

    let validation = validate::report(&task)?;
    if validation["valid"] != true {
        return Err(Fault::Runtime(format!(
            "内部编译产物未通过 agent validate 自检：{}",
            validation["issues"]
        )));
    }

    let report = json!({
        "route_family": route_family,
        "evidence_floor": evidence_floor,
        "step_count": task.steps.len(),
        "gaps": gaps,
        "validation": validation,
        "task": task,
    });
    if let Some(out_path) = args.flag("out") {
        jsonio::write_json(Path::new(out_path), &task)?;
        if args.switch("json") {
            let text = serde_json::to_string_pretty(&report)
                .map_err(|err| Fault::Runtime(format!("序列化失败：{err}")))?;
            println!("{text}");
        } else {
            println!(
                "compiled runnable task -> {out_path} ({route_family}, steps={}, valid=true)",
                task.steps.len()
            );
            for g in &gaps {
                println!("  gap: {g}");
            }
        }
        return Ok(());
    }

    jsonio::emit(args, &report)
}
