use super::*;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(in crate::agent) struct Request {
    model: String,
    id: Option<String>,
    goal: Option<String>,
    device: Option<String>,
    /// Maximum observations, including the repeated reference.
    trials: Option<usize>,
    /// Optional settings for the measurement, including a pair of input examples.
    #[serde(default)]
    experiment: serde_json::Map<String, Value>,
}

impl Request {
    pub(super) fn from_args(args: &crate::Args, model: &str) -> Result<Self, Fault> {
        let trials = args.flag("trials").map(str::parse).transpose()
            .map_err(|_| Fault::Usage("--trials 需要非负整数".into()))?;
        Ok(Self { model: model.into(), id: args.flag("id").map(str::to_owned),
            goal: args.flag("goal").map(str::to_owned), device: args.flag("device").map(str::to_owned),
            trials, experiment: Default::default() })
    }

    pub(super) fn program(self, tasks: &Tasks) -> Result<TaskRequest, Fault> {
        if self.model.trim().is_empty() {
            return Err(Fault::Usage("缺少研究模型的位置或适配器声明".into()));
        }
        let model = if Path::new(&self.model).exists() {
            std::fs::canonicalize(&self.model).map_err(super::super::task::runtime)?
                .to_string_lossy().into_owned()
        } else {
            self.model
        };
        let id = self.id.unwrap_or_else(|| {
            let t = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
            format!("explore-{}-{}", t.as_nanos(), std::process::id())
        });
        let goal = self.goal.unwrap_or_else(|| "研究模型暴露的结构和输入输出，寻找能区分解释的观测".into());
        let request = json!({"op":"explore_model", "id":id, "model":model, "goal":goal,
            "trials":self.trials.unwrap_or(24), "experiment":self.experiment,
            "memory":tasks.root.join("research.sqlite3"), "specimen_dir":tasks.dir(&id).join("specimens")});
        let options = self.device.map(|d| BTreeMap::from([("device".into(), d)])).unwrap_or_default();
        let mut step = StepRequest::new(
            "explore",
            Action::Worker {request, options, bindings:BTreeMap::new(), output_schema:None},
        );
        step.actor = Some("Atlas".into());
        step.reason = Some("Choose the next observation using the preceding model responses".into());
        Ok(TaskRequest {schema:REQUEST_SCHEMA.into(), id, goal, budget:1, steps:vec![step],
                        workspace:None, store:None, solve:None, auto_promote:false, hooks:Vec::new()})
    }
}
