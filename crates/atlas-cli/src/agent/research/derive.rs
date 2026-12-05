//! Compile observations and typed calculations into a plain, inspectable task program.
use super::*;
use crate::Args;
use std::process::Stdio;

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(in crate::agent) struct Request {
    id: String,
    goal: String,
    budget: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    workspace: Option<std::path::PathBuf>,
    #[serde(skip_serializing_if = "Option::is_none")]
    store: Option<std::path::PathBuf>,
    #[serde(default="empty_settings")]
    derive: Value,
}

fn empty_settings()->Value { json!({}) }

pub(in crate::agent) fn from_goal(args:&Args)->Result<Request,Fault>{
    use std::time::{SystemTime,UNIX_EPOCH};
    let goal=args.flag("goal").filter(|s|!s.trim().is_empty()).ok_or_else(||Fault::Usage("请给出研究目标".into()))?;
    let now=SystemTime::now().duration_since(UNIX_EPOCH).map_err(super::super::task::runtime)?;
    let id=args.flag("id").map(str::to_owned).unwrap_or_else(||format!("research-{}-{}",now.as_nanos(),std::process::id()));
    let budget=args.flag("budget").unwrap_or("64").parse::<u64>().map_err(|_|Fault::Usage("任务预算需要非负整数".into()))?;
    let mut settings=empty_settings();
    if let Some(value)=args.flag("source-calls"){
        settings["limits"]=json!({"source_calls":value.parse::<u64>().map_err(|_|Fault::Usage("--source-calls 需要非负整数".into()))?});
    }
    if let Some(value)=args.flag("max-subjects"){
        settings["max_subjects"]=json!(value.parse::<u64>().map_err(|_|Fault::Usage("--max-subjects 需要正整数".into()))?);
    }
    if let Some(collection)=args.flag("collection"){
        if args.flag("context").is_some(){return Err(Fault::Usage("请选择 --collection 或 --context".into()));}
        settings["current"]=json!({"collections":[collection]});
    }
    if let Some(path)=args.flag("context"){
        let cwd=std::env::current_dir().map_err(super::super::task::runtime)?;
        settings["current"]=json!(cwd.join(path));
    }
    Ok(Request{id,goal:goal.into(),budget,workspace:None,store:None,derive:settings})
}

pub(in crate::agent) fn plan(req: &Request, task_root:&std::path::Path) -> Result<Value, Fault> {
    let cwd = std::env::current_dir().map_err(super::super::task::runtime)?;
    let workspace = req.workspace.as_ref().map_or_else(
        || super::super::workspace_path(&cwd), |path| cwd.join(path)
    );
    // The catalog base is the request's workspace, so a relative ATLAS_MATH_METHODS /
    // ATLAS_COMPOSITIONS path names the same file the task runner will use
    // (agent::task::env_path) and the Python derive worker will read
    // (cwd=catalog_workspace), instead of the process working directory.
    let (catalog, _, _) = crate::catalog::discover_in(&workspace)?;
    let eligible = atlas_assembly::cooperate::eligible_operations(&catalog)
        .map_err(super::super::task::runtime)?;
    let mut request = json!({
        "op":"derive_program",
        "research":req,
        "catalog_workspace":workspace,
        "archive_root":super::super::work_root(&cwd),
        "task_root":task_root,
        "native_catalog": catalog.manifest(),
        "planner_eligible": eligible,
    });
    if req.derive.get("targets").is_none() && super::super::local_host::address(task_root).is_some() {
        request["current_host"]=json!(true);
    }
    let args = Args::parse(&[], &[])?;
    let mut wire = Vec::new();
    if let Err(error) = crate::worker::execute(&args, &request, &mut wire, Stdio::inherit()) {
        let detail = serde_json::Deserializer::from_slice(&wire).into_iter::<Value>()
            .filter_map(Result::ok)
            .find_map(|frame| frame.pointer("/error/message").and_then(Value::as_str).map(str::to_owned));
        return Err(detail.map_or(error, Fault::Runtime));
    }
    let mut done = None;
    for frame in serde_json::Deserializer::from_slice(&wire).into_iter::<Value>() {
        let frame = frame.map_err(super::super::task::runtime)?;
        if let Some(out) = frame.pointer("/done/output") {
            if done.is_some() || out["schema"] != "atlas.derivation_plan/1" {
                return Err(Fault::Runtime("invalid derivation compiler receipt".into()));
            }
            done = out.get("value").cloned();
        }
    }
    done.ok_or_else(|| Fault::Runtime("derivation compiler returned no plan".into()))
}

pub(super) fn program(req: Request, task_root:&std::path::Path) -> Result<TaskRequest, Fault> {
    let output = plan(&req, task_root)?;
    into_program(req,output)
}

fn into_program(req: Request,mut output:Value) -> Result<TaskRequest, Fault> {
    let report = &output["plan"];
    let status = report["status"].as_str().unwrap_or("unknown");
    let partial = req.derive.get("allow_partial").and_then(Value::as_bool) == Some(true)
        && report["targets"].as_object().is_some_and(|targets| !targets.is_empty());
    if status != "ready" && !(status == "partial" && partial) {
        return Err(Fault::Usage(format!(
            "derive {status}，未求得的目标 {}；用 atlas agent derive 查看路径与预算",
            report["unresolved"]
        )));
    }
    let result: TaskRequest = serde_json::from_value(output["program"].take())
        .map_err(super::super::task::runtime)?;
    if result.id != req.id || result.goal != req.goal || result.budget != req.budget
        || result.workspace != req.workspace || result.store != req.store {
        return Err(Fault::Runtime("derivation compiler changed the task boundary".into()));
    }
    Ok(result)
}

pub(in crate::agent) fn answer(args:&Args,tasks:&Tasks)->Result<(),Fault>{
    let req=from_goal(args)?;
    let output=plan(&req,&tasks.root)?;
    if output["plan"]["status"]!="ready"{
        crate::jsonio::emit(args,&output)?;
        return Err(Fault::Usage("目标尚缺可辨识的输入或方法，见 plan 的来源和缺项".into()));
    }
    if output["plan"]["can_finish_in_initial_budget"]==false {
        crate::jsonio::emit(args,&output)?;
        return Err(Fault::Usage("当前任务预算不足以完成选定研究，见 plan.required_task_steps".into()));
    }
    let task=tasks.create(into_program(req,output)?)?;
    if args.switch("background"){
        let task=super::run::background(tasks,&task.id,None,false,false,1)?;
        return crate::jsonio::emit(args,&task.view());
    }
    let task=super::run::execute(tasks,&task.id,None,false,false,false,1)?;
    if let Ok(result)=task.attempt("results",None).and_then(|attempt|attempt.value()){
        let answer=if args.switch("json"){json!({"task":task.id,"goal":task.goal,"result":result})}
                   else{json!({"task":task.id,"goal":task.goal,"values":result["values"]})};
        return crate::jsonio::emit(args,&answer);
    }
    crate::jsonio::emit(args,&task.view())?;
    Err(Fault::Runtime(format!("研究 {} 尚未产生完整结果，详见步骤回执",task.id)))
}
