use super::*;

/// 构造一个最小答案，供本 crate 的比较测试复用。
pub(crate) fn answer(task: &str, form: &str, rule: &str, canonical: &str) -> TaskAnswer {
    TaskAnswer {
        schema: crate::SCHEMA_ANSWER.into(),
        task: task.into(),
        raw_output: canonical.into(),
        canonical: vec![canonical.into()],
        answer_form: form.into(),
        status: "ok".into(),
        ambiguity: None,
        normalization_rule: rule.into(),
        applied_steps: Vec::new(),
        reason: None,
        evidence: None,
    }
}
