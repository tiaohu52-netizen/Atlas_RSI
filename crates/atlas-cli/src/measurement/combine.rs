//! `measurement combine`: explicit fan-in of same-schema consumer results.

use crate::jsonio::{emit, read_json};
use crate::{Args, Fault};
use atlas_session::measurement::{
    ensemble_violations, session_violations, EnsembleMember, MeasurementEnsemble, MeasurementRun,
    MeasurementSession, ENSEMBLE_POLICIES, SCHEMA_MEASUREMENT_ENSEMBLE,
};
use serde_json::Map;
use std::collections::BTreeSet;

use super::{ensure_extracted, sanitize};

pub(super) fn combine(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let session: MeasurementSession = read_json(args.required("session", "共享测量会话")?)?;
    let run: MeasurementRun = read_json(args.required("run", "measurement run 结果")?)?;
    let errors = session_violations(&session);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement session 不合约：{}",
            errors.join("；")
        )));
    }
    ensure_extracted(&session)?;
    if run.session != session.id {
        return Err(Fault::Runtime(format!(
            "run.session `{}` 与 session `{}` 不一致",
            run.session, session.id
        )));
    }
    let output_schema = match args.flag("schema") {
        Some(schema) => schema.to_string(),
        None => {
            let schemas: BTreeSet<&str> = run
                .steps
                .values()
                .map(|step| step.output_schema.as_str())
                .collect();
            if schemas.len() != 1 {
                return Err(Fault::Usage(
                    "run 里不止一种 output schema；请用 --schema 指定要组合的量".into(),
                ));
            }
            schemas.iter().next().expect("one schema").to_string()
        }
    };
    let policy = args.flag("policy").unwrap_or("record").to_string();
    if !ENSEMBLE_POLICIES.contains(&policy.as_str()) {
        return Err(Fault::Usage(format!(
            "--policy 必须是 {} 之一",
            ENSEMBLE_POLICIES.join("/")
        )));
    }
    let members: Vec<EnsembleMember> = run
        .steps
        .iter()
        .filter(|(_, step)| step.output_schema == output_schema)
        .map(|(id, step)| EnsembleMember {
            step: id.clone(),
            operation: step.operation.clone(),
            status: step.status.clone(),
            output_schema: step.output_schema.clone(),
            value: step.output.clone(),
        })
        .collect();
    if members.is_empty() {
        return Err(Fault::Runtime(format!(
            "run 里没有 output schema `{output_schema}` 的步骤"
        )));
    }
    let selected = if policy == "select" {
        Some(
            args.required("select", "select 策略必须点名一个 member step")?
                .to_string(),
        )
    } else {
        None
    };
    let value = selected
        .as_ref()
        .and_then(|id| members.iter().find(|member| &member.step == id))
        .and_then(|member| member.value.clone());
    let complete = members.iter().all(|member| member.status == "ready");
    let ensemble = MeasurementEnsemble {
        schema: SCHEMA_MEASUREMENT_ENSEMBLE.into(),
        id: format!("ensemble-{}", sanitize(&run.plan)),
        session: session.id.clone(),
        plan: run.plan.clone(),
        output_schema,
        policy,
        selected,
        value,
        members,
        complete,
        meta: Map::new(),
    };
    let errors = ensemble_violations(&ensemble);
    if !errors.is_empty() {
        return Err(Fault::Runtime(format!(
            "measurement ensemble 不合约：{}",
            errors.join("；")
        )));
    }
    emit(&args, &ensemble)
}
