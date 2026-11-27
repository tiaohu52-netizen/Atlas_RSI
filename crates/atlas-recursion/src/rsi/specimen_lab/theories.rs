//! 实验可以携带新理论的 `.atlas` 源码。它只能消费同一题面上已经公开的预报，
//! 没有真值、划分、族名或裁判句柄。缺观测时仍把该理论作为一次明确弃答保留。

use std::collections::BTreeSet;

use atlas_formula::{library, shipped_sources, Library, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::surface::{Answer, Hypothesis, Question};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TheoryDefinition {
    pub theory: String,
    pub target: String,
    pub formula: String,
    /// 输入顺序按公式签名；名字来自题面或同请求中排在前面的理论。
    pub arguments: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TheoryLibrary {
    #[serde(default)]
    pub sources: Vec<String>,
    pub definitions: Vec<TheoryDefinition>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TheoryUse {
    pub target: String,
    pub theory: String,
    pub formula: String,
    pub arguments: Vec<Answer>,
    pub evaluated: bool,
    pub prediction: Answer,
    pub missing: Vec<String>,
}

impl TheoryLibrary {
    /// 缺省用随带库的共享实例；用户公式只编入本次实验。
    pub(super) fn compile(&self) -> Result<Option<Library>, String> {
        let mut seen = BTreeSet::new();
        let extra = if self.sources.is_empty() {
            None
        } else {
            let mut sources = shipped_sources().to_vec();
            sources.extend(self.sources.iter().map(String::as_str));
            Some(Library::from_sources(&sources).map_err(|e| e.to_string())?)
        };
        let lib = extra.as_ref().unwrap_or_else(|| library());
        for d in &self.definitions {
            if d.theory.trim().is_empty()
                || d.target.trim().is_empty()
                || !seen.insert((&d.target, &d.theory))
            {
                return Err(format!(
                    "理论缺名、缺目标或重复：{} / {}",
                    d.target, d.theory
                ));
            }
            let f = lib
                .get(&d.formula)
                .ok_or_else(|| format!("理论引用未定义公式 {}", d.formula))?;
            if f.signature.params.len() != d.arguments.len() {
                return Err(format!(
                    "理论 {} 的参数个数与 {} 的签名不符",
                    d.theory, d.formula
                ));
            }
        }
        Ok(extra)
    }

    pub(super) fn predict(
        &self,
        lib: &Library,
        q: &mut Question,
    ) -> Result<Vec<TheoryUse>, String> {
        let mut uses = Vec::new();
        for d in self.definitions.iter().filter(|d| d.target == q.target) {
            if q.hypotheses.iter().any(|h| h.theory == d.theory) {
                return Err(format!("理论 {} 将覆盖题面上的既有预报", d.theory));
            }
            let mut missing = Vec::new();
            let mut arguments = Vec::new();
            let mut values = Vec::new();
            for name in &d.arguments {
                match q.hypotheses.iter().find(|h| &h.theory == name) {
                    Some(h) => {
                        arguments.push(h.prediction);
                        if let Answer::Value(v) = h.prediction {
                            values.push(Value::Scalar(v));
                        } else {
                            missing.push(format!("{name}: 无数值预报"));
                        }
                    }
                    None => missing.push(format!("{name}: 当前题面无此读数")),
                }
            }
            let evaluated = missing.is_empty();
            let prediction = if evaluated {
                match lib
                    .eval(&d.formula, &values)
                    .ok_or_else(|| format!("公式 {} 不在当前库中", d.formula))?
                {
                    Ok(Value::Scalar(v)) if v.is_finite() => Answer::Value(v),
                    Ok(_) => return Err(format!("理论 {} 的输出不是有限标量", d.theory)),
                    Err(e) => {
                        missing.push(e.to_string());
                        Answer::Abstain
                    }
                }
            } else {
                Answer::Abstain
            };
            q.hypotheses.push(Hypothesis {
                theory: d.theory.clone(),
                prediction,
            });
            uses.push(TheoryUse {
                target: d.target.clone(),
                theory: d.theory.clone(),
                formula: d.formula.clone(),
                arguments,
                evaluated,
                prediction,
                missing,
            });
        }
        Ok(uses)
    }
}

#[cfg(test)]
mod tests;
