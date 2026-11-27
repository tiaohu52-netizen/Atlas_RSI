//! Profile the actual compact decoder, select a physical loop transfer, and validate its executable form.
use super::{efficiency::CorpusStudy, *};
use atlas_assembly::InputValue;
use atlas_recursion::rsi::loop_efficiency::REPORT;
use serde_json::Value;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(in crate::agent) struct Research {
    pub(super) id: String,
    pub(super) goal: String,
    pub(super) budget: u64,
    handoff: Study,
    /// Each subsequent study starts from the preceding measured and reloaded child.
    #[serde(default)]
    next_handoffs: Vec<Study>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Study {
    development: CorpusStudy,
    audit: CorpusStudy,
    profile_protocol: Value,
    recurrence_protocol: Value,
    search_protocol: Value,
    export_protocol: Value,
    audit_protocol: Value,
    timing_protocol: Value,
}

impl Research {
    pub(super) fn steps(&self) -> Result<Vec<StepRequest>, Fault> {
        let mut steps = Vec::new();
        for (i, study) in std::iter::once(&self.handoff)
            .chain(&self.next_handoffs)
            .enumerate()
        {
            steps.extend(study.steps(i)?);
        }
        Ok(steps)
    }
}

fn name(round: usize, action: &str) -> String {
    if round == 0 {
        action.into()
    } else {
        format!("r{}.{}", round + 1, action)
    }
}

fn output(id: String) -> InputValue {
    InputValue::Step {
        step: id,
        pointer: String::new(),
        schema: REPORT.into(),
    }
}

impl Study {
    fn steps(&self, round: usize) -> Result<Vec<StepRequest>, Fault> {
        let s = self;
        if s.development.device != s.audit.device || s.development.model != s.audit.model {
            return Err(Fault::Usage(
                "交接拟合与验证需要相同的物理父模型及设备".into(),
            ));
        }
        let step = |id: &str, raw: &CorpusStudy, protocol: &Value, edges: &[(&str, &str)]| {
            let mut bindings: BTreeMap<_, _> = edges
                .iter()
                .map(|(field, upstream)| (field.to_string(), output(name(round, upstream))))
                .collect();
            if round > 0 {
                bindings.insert(
                    "parent_export".into(),
                    output(name(round - 1, "handoff_export")),
                );
                bindings.insert(
                    "parent_audit".into(),
                    output(name(round - 1, "checkpoint_reference")),
                );
            }
            let mut s = StepRequest::new(
                name(round, id),
                Action::Worker {
                    request: json!({"op":"loop_efficiency","action":id,"id":id,"study":raw,"protocol":protocol}),
                    options: BTreeMap::from([("device".into(), raw.device.clone())]),
                    bindings,
                    output_schema: Some(REPORT.into()),
                },
            );
            s.actor = Some("Atlas".into());
            s
        };
        let edges = [
            ("search_report", "handoff_search"),
            ("recurrence_report", "cached_recurrence"),
        ];
        Ok(vec![
            step("decode_profile", &s.development, &s.profile_protocol, &[]),
            step("handoff_search", &s.development, &s.search_protocol, &[]),
            step(
                "cached_recurrence",
                &s.development,
                &s.recurrence_protocol,
                &[("profile_report", "decode_profile")],
            ),
            step("handoff_export", &s.development, &s.export_protocol, &edges),
            step(
                "checkpoint_reference",
                &s.audit,
                &s.audit_protocol,
                &[("export_receipt", "handoff_export")],
            ),
            step("handoff_speed", &s.audit, &s.timing_protocol, &edges),
        ])
    }
}
