//! Compose measured loop acceleration, structural selection, independent audit and cached replay.
use super::*;
use atlas_assembly::InputValue;
use atlas_recursion::rsi::loop_efficiency::REPORT;
use serde_json::Value;

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub(in crate::agent) struct Research {
    pub(super) id: String,
    pub(super) goal: String,
    pub(super) budget: u64,
    efficiency: Study,
}

#[derive(Serialize, Deserialize, JsonSchema)]
pub(super) struct CorpusStudy {
    pub(super) model: String,
    pub(super) device: String,
    reference_corpus: Value,
    #[serde(flatten)]
    settings: BTreeMap<String, Value>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Study {
    selection: CorpusStudy,
    audit: CorpusStudy,
    kernel_protocol: Value,
    channel_protocol: Value,
    readout_protocol: Option<Value>,
    width_protocol: Option<Value>,
    previous_audit: Option<Value>,
    confirmation: Option<Confirmation>,
    timing_protocol: Value,
    destination: Option<String>,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Confirmation {
    study: CorpusStudy,
    protocol: Value,
}

impl Research {
    pub(super) fn steps(&self) -> Result<Vec<StepRequest>, Fault> {
        let s = &self.efficiency;
        if s.selection.model != s.audit.model || s.selection.device != s.audit.device {
            return Err(Fault::Usage("选择和独立审计需要同一模型与设备".into()));
        }
        let bound = |id: &str| InputValue::Step {
            step: id.into(),
            pointer: String::new(),
            schema: REPORT.into(),
        };
        let step = |action: &str, corpus: &CorpusStudy, protocol: &Value, deps: &[(&str, &str)]| {
            let mut request = json!({"id":action, "op":"loop_efficiency",
                "action":action, "study":corpus, "protocol":protocol});
            if action == "channel_audit" {
                request["selection_corpus"] = s.selection.reference_corpus.clone();
                if let Some(prior) = &s.previous_audit {
                    request["previous_audit"] = prior.clone();
                }
            }
            if action == "channel_export" {
                request["destination"] = json!(s.destination);
            }
            let mut s = StepRequest::new(
                action,
                Action::Worker {
                    request,
                    options: BTreeMap::from([("device".into(), corpus.device.clone())]),
                    bindings: deps
                        .iter()
                        .map(|(k, id)| (k.to_string(), bound(id)))
                        .collect(),
                    output_schema: Some(REPORT.into()),
                },
            );
            s.actor = Some("Atlas".into());
            s
        };
        let kernel = ("kernel_certificate", "routing_kernel");
        let mut steps = vec![
            step("routing_kernel", &s.selection, &s.kernel_protocol, &[]),
            step(
                "channel_search",
                &s.selection,
                &s.channel_protocol,
                &[kernel],
            ),
        ];
        let selected = if let Some(protocol) = &s.readout_protocol {
            steps.push(step(
                "readout_search",
                &s.selection,
                protocol,
                &[kernel, ("selection_report", "channel_search")],
            ));
            "readout_search"
        } else {
            "channel_search"
        };
        let selected = if let Some(protocol) = &s.width_protocol {
            steps.push(step(
                "width_refinement",
                &s.selection,
                protocol,
                &[kernel, ("selection_report", selected)],
            ));
            "width_refinement"
        } else {
            selected
        };
        let recipe = ("channel_recipe", selected);
        steps.push(step(
            "channel_audit",
            &s.audit,
            &s.channel_protocol,
            &[kernel, recipe],
        ));
        steps.push(step(
            "channel_speed",
            &s.audit,
            &s.timing_protocol,
            &[kernel, recipe],
        ));
        if s.destination.is_some() {
            steps.push(step(
                "channel_export",
                &s.audit,
                &s.channel_protocol,
                &[
                    kernel,
                    recipe,
                    ("audit_report", "channel_audit"),
                    ("speed_report", "channel_speed"),
                ],
            ));
        }
        if let Some(confirmation) = &s.confirmation {
            if s.destination.is_none() {
                return Err(Fault::Usage("磁盘检查点的确认需要提供新导出目录".into()));
            }
            steps.push(step(
                "checkpoint_reference",
                &confirmation.study,
                &confirmation.protocol,
                &[("export_receipt", "channel_export")],
            ));
        }
        Ok(steps)
    }
}
