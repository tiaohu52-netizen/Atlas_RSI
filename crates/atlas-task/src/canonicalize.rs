//! 规范化规则的执行。规则是数据；本模块只实现通用步骤，不含任务名分支。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::SCHEMA_ANSWER;

/// 别名组：一组表面形式映射到同一个规范答案。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Alias {
    /// 表面形式（多个写法可以并存）。
    pub surfaces: Vec<String>,
    /// 规范答案。
    pub canonical: String,
}

/// 调用方声明的规范化规则。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NormalizationRule {
    /// 规则 id；比较时两侧必须相同。
    pub id: String,
    /// 答案形态（choice / span / number / program / text / …，开放词表）。
    pub answer_form: String,
    /// 是否去除首尾空白。
    #[serde(default)]
    pub trim: bool,
    /// 是否折叠大小写。
    #[serde(default)]
    pub case_fold: bool,
    /// 是否把连续空白折叠为单个空格。
    #[serde(default)]
    pub collapse_whitespace: bool,
    /// 需要删除的字符（声明数据，不是内置标点表）。
    #[serde(default)]
    pub strip_chars: Vec<String>,
    /// 别名表。
    #[serde(default)]
    pub aliases: Vec<Alias>,
    /// 允许的答案集；空表示开放（不做闭集校验）。
    #[serde(default)]
    pub allowed: Vec<String>,
}

/// 规范化请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CanonicalizeRequest {
    /// 任务标识（比较时两侧必须相同）。
    pub task: String,
    /// 模型原始输出，逐字保留。
    pub raw_output: String,
    /// 规范化规则。
    pub rule: NormalizationRule,
    /// 调用方附加的证据（可选，原样回显）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Value>,
}

/// 歧义说明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Ambiguity {
    /// 所有合法候选（有序）。
    pub alternatives: Vec<String>,
    /// 为什么不能唯一确定。
    pub reason: String,
}

/// 规范化结果。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskAnswer {
    /// 契约标识。
    pub schema: String,
    /// 任务标识。
    pub task: String,
    /// 原始输出（永不丢失）。
    pub raw_output: String,
    /// 规范答案集合（`ok` 时通常单元素）。
    pub canonical: Vec<String>,
    /// 答案形态。
    pub answer_form: String,
    /// `ok` / `ambiguous` / `undetermined`。
    pub status: String,
    /// 歧义说明（`ambiguous` 时存在）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ambiguity: Option<Ambiguity>,
    /// 使用的规范化规则 id。
    pub normalization_rule: String,
    /// 实际执行的规范化步骤（有序）。
    pub applied_steps: Vec<String>,
    /// 无法规范化时的原因。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 调用方证据原样回显。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub evidence: Option<Value>,
}

impl CanonicalizeRequest {
    /// 只执行声明过的步骤；未声明的变换不做。
    fn normalize_text(&self, text: &str) -> String {
        let mut out = text.to_string();
        if self.rule.trim {
            out = out.trim().to_string();
        }
        for ch in &self.rule.strip_chars {
            out = out.replace(ch.as_str(), "");
        }
        if self.rule.collapse_whitespace {
            out = out.split_whitespace().collect::<Vec<_>>().join(" ");
        }
        if self.rule.case_fold {
            out = out.to_lowercase();
        }
        out
    }

    /// 步数清单用于证据；只列真正执行的步骤。
    fn steps(&self) -> Vec<String> {
        let mut steps = Vec::new();
        if self.rule.trim {
            steps.push("trim".into());
        }
        if !self.rule.strip_chars.is_empty() {
            steps.push(format!("strip_chars={}", self.rule.strip_chars.join("")));
        }
        if self.rule.collapse_whitespace {
            steps.push("collapse_whitespace".into());
        }
        if self.rule.case_fold {
            steps.push("case_fold".into());
        }
        steps
    }
}

fn answer(status: &str, canonical: Vec<String>, reason: Option<String>) -> TaskAnswer {
    TaskAnswer {
        schema: SCHEMA_ANSWER.into(),
        task: String::new(),
        raw_output: String::new(),
        canonical,
        answer_form: String::new(),
        status: status.into(),
        ambiguity: None,
        normalization_rule: String::new(),
        applied_steps: Vec::new(),
        reason,
        evidence: None,
    }
}

/// `task.canonicalize` 的实现体。
pub fn canonicalize(request: &CanonicalizeRequest) -> TaskAnswer {
    let mut base = TaskAnswer {
        task: request.task.clone(),
        raw_output: request.raw_output.clone(),
        answer_form: request.rule.answer_form.clone(),
        normalization_rule: request.rule.id.clone(),
        applied_steps: request.steps(),
        evidence: request.evidence.clone(),
        ..answer("ok", Vec::new(), None)
    };

    if request.rule.id.trim().is_empty() {
        return TaskAnswer {
            status: "undetermined".into(),
            reason: Some("规范化规则没有 id，无法在比较中声明同一规则".into()),
            ..base
        };
    }

    if request.rule.answer_form == "number" {
        return canonicalize_number(request, base);
    }

    let normalized = request.normalize_text(&request.raw_output);
    if normalized.is_empty() {
        return TaskAnswer {
            status: "undetermined".into(),
            reason: Some("规范化后为空，不能作为答案".into()),
            ..base
        };
    }

    let mut matched: Vec<String> = Vec::new();
    for alias in &request.rule.aliases {
        if alias
            .surfaces
            .iter()
            .any(|surface| request.normalize_text(surface) == normalized)
        {
            matched.push(alias.canonical.clone());
        }
    }
    matched.sort();
    matched.dedup();

    if matched.len() > 1 {
        return TaskAnswer {
            status: "ambiguous".into(),
            canonical: matched.clone(),
            ambiguity: Some(Ambiguity {
                alternatives: matched,
                reason: "规范化后的表面形式同时命中多个规范答案".into(),
            }),
            ..base
        };
    }
    if matched.len() == 1 {
        return TaskAnswer {
            canonical: matched,
            ..base
        };
    }

    if !request.rule.allowed.is_empty() {
        let normalized_allowed: Vec<String> = request
            .rule
            .allowed
            .iter()
            .map(|candidate| request.normalize_text(candidate))
            .collect();
        let hits: Vec<String> = request
            .rule
            .allowed
            .iter()
            .filter(|candidate| request.normalize_text(candidate) == normalized)
            .cloned()
            .collect();
        if hits.is_empty() {
            return TaskAnswer {
                status: "undetermined".into(),
                reason: Some(format!(
                    "`{normalized}` 不在调用方声明的答案集中（候选 {} 个）",
                    normalized_allowed.len()
                )),
                ..base
            };
        }
        let mut hits = hits;
        hits.sort();
        hits.dedup();
        if hits.len() > 1 {
            return TaskAnswer {
                status: "ambiguous".into(),
                canonical: hits.clone(),
                ambiguity: Some(Ambiguity {
                    alternatives: hits,
                    reason: "多个声明答案规范化后相同，保留全部".into(),
                }),
                ..base
            };
        }
        return TaskAnswer {
            canonical: hits,
            ..base
        };
    }

    TaskAnswer {
        canonical: vec![normalized],
        ..base
    }
}

/// 数值形态：只做解析与规范书写，不做取整或容差。
fn canonicalize_number(request: &CanonicalizeRequest, mut base: TaskAnswer) -> TaskAnswer {
    let text = request.raw_output.trim();
    match text.parse::<f64>() {
        Ok(value) if value.is_finite() => {
            let canonical = if value == 0.0 {
                "0".to_string()
            } else {
                format!("{value}")
            };
            base.canonical = vec![canonical];
            base
        }
        _ => TaskAnswer {
            status: "undetermined".into(),
            reason: Some(format!("`{text}` 不能解析为有限数值")),
            ..base
        },
    }
}

#[cfg(test)]
pub(crate) mod tests_support;

#[cfg(test)]
mod tests;
