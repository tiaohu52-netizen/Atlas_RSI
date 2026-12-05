//! 步骤判决：回执怎么变成步骤状态，一次执行的结果长什么样。

use super::*;

/// worker 回执 → 步骤状态。
///
/// 回执声明的状态是判决：没测到读数就不许显示成 ready。
/// 老回执（没有 status 字段）沿用旧行为，不改判。
pub(super) fn step_status(receipt: &worker_step::Receipt) -> StepStatus {
    let Some(word) = receipt.status.as_deref() else {
        return StepStatus::Ready;
    };
    match StepStatus::from_worker_status(word) {
        Some(StepStatus::Ready) => {
            if receipt.n_forward == Some(0) && receipt.output.is_none() {
                // 声明 ready 却一个读数也没有：这是没测出来，不是测好了。
                StepStatus::Undetermined
            } else {
                StepStatus::Ready
            }
        }
        Some(status) => status,
        // 词表外的状态：不认识就不许当成测好了。
        None => StepStatus::Undetermined,
    }
}

/// 未裁定步骤的摘要（步骤 id + 状态）。
pub(super) fn undecided_summary(task: &Task) -> String {
    task.undecided_steps()
        .iter()
        .map(|(step, status)| format!("{step}={}", status_label(*status)))
        .collect::<Vec<_>>()
        .join("、")
}

pub(super) struct Finish {
    pub(super) status: StepStatus,
    /// worker 回执声明的收尾状态（原词）：任务记录里留着，便于核对。
    pub(super) worker_status: Option<String>,
    pub(super) schema: Option<String>,
    pub(super) binding: Option<InputValue>,
    pub(super) issues: Vec<AssemblyIssue>,
    pub(super) error: Option<String>,
    pub(super) result: Option<OperationResult>,
}

impl Finish {
    pub(super) fn failed(error: Fault) -> Self {
        Finish {
            status: StepStatus::Error,
            worker_status: None,
            schema: None,
            binding: None,
            issues: Vec::new(),
            error: Some(error.to_string()),
            result: None,
        }
    }
}
