use super::*;
use atlas_assembly::{InputValue, Invocation, TypedValue};
use atlas_recursion::rsi::loop_policy::{AUDIT, CAPTURE, POLICY};
use atlas_recursion::rsi::{RsiJumpRequest, SCHEMA_RSI_JUMP, SCHEMA_RSI_JUMP_REQUEST};
use serde_json::Value;
use std::collections::BTreeSet;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(in crate::agent) struct Campaign {
    pub(super) id: String,
    pub(super) goal: String,
    pub(super) budget: u64,
    rsi: LoopStudy,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct LoopStudy {
    model: String,
    device: String,
    cases: Vec<Example>,
    jump: RsiJumpRequest,
    rounds: usize,
    anchor_loss_limit: f64,
    min_correct_gain: usize,
    max_new_failures: usize,
    #[serde(default)]
    compile_measured_helper: bool,
}

#[derive(Serialize, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Example {
    id: String,
    group: String,
    source: String,
    split: String,
    prompt: String,
    measure: String,
    answers: Vec<String>,
    max_tokens: usize,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    tools: Vec<Value>,
}

fn previous(id: &str, schema: &str) -> InputValue {
    InputValue::Step {
        step: id.into(),
        pointer: String::new(),
        schema: schema.into(),
    }
}

fn step(id: &str, action: Action) -> StepRequest {
    let mut s = StepRequest::new(id, action);
    s.actor = Some("Atlas".into());
    s
}

impl Campaign {
    pub(super) fn steps(&self) -> Result<Vec<StepRequest>, Fault> {
        let s = &self.rsi;
        let mut ids = BTreeSet::new();
        let mut prompts = BTreeSet::new();
        let mut splits = BTreeSet::new();
        if s.rounds == 0
            || s.model.trim().is_empty()
            || s.device.trim().is_empty()
            || !s.anchor_loss_limit.is_finite()
            || s.anchor_loss_limit < 0.0
        {
            return Err(Fault::Usage("无效的驻留研究范围或资源".into()));
        }
        for c in &s.cases {
            if !ids.insert(&c.id)
                || !prompts.insert(c.prompt.trim())
                || c.prompt.trim().is_empty()
                || c.id.trim().is_empty()
                || c.source.trim().is_empty()
                || c.group.trim().is_empty()
                || c.answers.is_empty()
                || c.max_tokens == 0
            {
                return Err(Fault::Usage(
                    "基准题需唯一身份、独立题面、来源、答案和生成预算".into(),
                ));
            }
            splits.insert(c.split.as_str());
        }
        if splits != BTreeSet::from(["fit", "validation", "audit"]) {
            return Err(Fault::Usage("研究需要独立的拟合、验证和审计划分".into()));
        }
        let development: Vec<_> = s.cases.iter().filter(|c| c.split != "audit").collect();
        let audit: Vec<_> = s.cases.iter().filter(|c| c.split == "audit").collect();
        let device = BTreeMap::from([("device".into(), s.device.clone())]);
        let worker = |id, request, bindings, schema: &str| {
            step(
                id,
                Action::Worker {
                    request,
                    options: device.clone(),
                    bindings,
                    output_schema: Some(schema.into()),
                },
            )
        };
        Ok(vec![
            step(
                "jump",
                Action::Invoke {
                    invocation: Invocation {
                        id: None,
                        operation: "rsi.jump".into(),
                        inputs: BTreeMap::from([(
                            "request".into(),
                            InputValue::Inline {
                                value: TypedValue {
                                    schema: SCHEMA_RSI_JUMP_REQUEST.into(),
                                    value: json!(s.jump),
                                },
                            },
                        )]),
                    },
                    variant: None,
                },
            ),
            worker(
                "observe",
                json!({"op":"loop_capture","model":s.model,"cases":development,
                "compile_measured_helper":s.compile_measured_helper}),
                BTreeMap::new(),
                CAPTURE,
            ),
            worker(
                "iterate",
                json!({"op":"loop_policy","rounds":s.rounds,"anchor_loss_limit":s.anchor_loss_limit}),
                BTreeMap::from([
                    ("jump".into(), previous("jump", SCHEMA_RSI_JUMP)),
                    ("observations".into(), previous("observe", CAPTURE)),
                ]),
                POLICY,
            ),
            worker(
                "audit",
                json!({"op":"loop_audit","model":s.model,"cases":audit,
                "calibration":development[0],"compile_measured_helper":s.compile_measured_helper,
                "min_correct_gain":s.min_correct_gain,"max_new_failures":s.max_new_failures}),
                BTreeMap::from([("policy".into(), previous("iterate", POLICY))]),
                AUDIT,
            ),
        ])
    }
}
