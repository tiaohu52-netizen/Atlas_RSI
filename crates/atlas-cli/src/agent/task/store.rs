//! 任务存储：任务目录、创建与队列操作。

use crate::agent::{evolution, validate};

use super::*;

pub(in crate::agent) struct Tasks {
    pub root: PathBuf,
}

impl Tasks {
    pub fn default_store(&self, workspace: &Path) -> PathBuf {
        env_path("ATLAS_STORE", workspace).unwrap_or_else(|| self.root.join("store"))
    }

    pub fn dir(&self, id: &str) -> PathBuf {
        self.root
            .join("tasks")
            .join(hex::encode(Sha256::digest(id.as_bytes())))
    }

    pub fn create(&self, request: TaskRequest) -> Result<Task, Fault> {
        self.create_with_cycle(request, None)
    }

    pub fn create_with_cycle(&self, request: TaskRequest, cycle:Option<evolution::CycleState>) -> Result<Task, Fault> {
        if request.schema != REQUEST_SCHEMA
            || request.id.trim().is_empty()
            || request.goal.trim().is_empty()
        {
            return Err(Fault::Usage(format!(
                "提交 {REQUEST_SCHEMA}，并填写 id 和 goal"
            )));
        }
        validate::ensure_valid(&request)?;
        let cwd = std::env::current_dir().map_err(runtime)?;
        let workspace = request
            .workspace
            .map_or_else(|| crate::agent::workspace_path(&cwd), |path| cwd.join(path));
        let store = request.store.map_or_else(
            || self.default_store(&workspace),
            |path| workspace.join(path),
        );
        let mut task = Task {
            schema: TASK_SCHEMA.into(),
            id: request.id,
            goal: request.goal,
            store,
            compositions: env_path(crate::catalog::COMPOSITIONS_ENV, &workspace),
            math_methods: env_path("ATLAS_MATH_METHODS", &workspace),
            workspace,
            budget: request.budget,
            used: 0,
            paused: false,
            auto_promote: request.auto_promote,
            hooks: request.hooks,
            hook_events_count: 0,
            evolution: None,
            steps: Vec::new(),
        };
        if let Some(request) = request.solve {
            let operation = "capability.cooperate";
            let mut solve_step = StepRequest::new(
                operation,
                Action::Invoke {
                    invocation: Invocation {
                        operation: operation.into(),
                        inputs: BTreeMap::from([(
                            "request".into(),
                            InputValue::Inline {
                                value: atlas_assembly::TypedValue {
                                    schema: SCHEMA_COOPERATION_REQUEST.into(),
                                    value: serde_json::to_value(request).map_err(runtime)?,
                                },
                            },
                        )]),
                        id: None,
                    },
                    variant: None,
                },
            );
            solve_step.actor = Some("atlas".into());
            solve_step.reason = Some(task.goal.clone());
            task.enqueue(solve_step)?;
        }
        for step in request.steps {
            task.enqueue(step)?;
        }
        task.evolution = cycle;
        let dir = self.dir(&task.id);
        fs::create_dir_all(&dir).map_err(runtime)?;
        let _guard = lock_state(&dir)?;
        let path = dir.join("task.json");
        if path.try_exists().map_err(runtime)? {
            return Err(Fault::Usage(format!("任务 {} 已存在", task.id)));
        }
        jsonio::write_json(path, &task)?;
        Ok(task)
    }

    pub fn show(&self, id: &str) -> Result<Task, Fault> {
        self.read_dir(&self.dir(id))
    }

    pub fn queue(&self, id: &str, request: StepRequest) -> Result<Task, Fault> {
        edit(&self.dir(id), |task| task.enqueue(request)).map(|(task, ())| task)
    }

    pub fn retry(&self, id: &str, step: &str, request: Option<StepRequest>) -> Result<Task, Fault> {
        self.show(id)?;
        edit(&self.dir(id), |task| task.retry(step, request)).map(|(task, ())| task)
    }

    pub fn pause(&self, id: &str, paused: bool) -> Result<Task, Fault> {
        edit(&self.dir(id), |task| {
            task.paused = paused;
            Ok(())
        })
        .map(|(task, ())| task)
    }

    pub fn list(&self) -> Result<Vec<Task>, Fault> {
        let base = self.root.join("tasks");
        let dirs = match fs::read_dir(base) {
            Ok(dirs) => dirs,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(runtime(error)),
        };
        let mut tasks = Vec::new();
        for entry in dirs {
            let dir = entry.map_err(runtime)?.path();
            if dir.join("task.json").try_exists().map_err(runtime)? {
                tasks.push(self.read_dir(&dir)?);
            }
        }
        tasks.sort_by(|left, right| left.id.cmp(&right.id));
        Ok(tasks)
    }

    fn read_dir(&self, dir: &Path) -> Result<Task, Fault> {
        let mut task: Task = jsonio::read_json(dir.join("task.json"))?;
        if task.running_attempt().is_some() {
            // A lock is held for the lifetime of the runner. An interrupted process
            // releases it even when the last durable record still says running.
            if let Some(_runner) = try_runner(dir)? {
                task = edit(dir, |task| {
                    task.interrupt();
                    Ok(())
                })?
                .0;
            }
        }
        Ok(task)
    }
}

fn env_path(name: &str, base: &Path) -> Option<PathBuf> {
    std::env::var_os(name)
        .filter(|value| !value.is_empty())
        .map(|value| base.join(value))
}
