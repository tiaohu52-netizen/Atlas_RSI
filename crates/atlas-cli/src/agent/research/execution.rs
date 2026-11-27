//! Select and independently confirm a cached execution program on the same physical weights.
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
    execution: Study,
}

#[derive(Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
struct Study {
    /// Optional direct payload readout of exact matrix-row sharing opportunities.
    storage_protocol: Option<Value>,
    development: CorpusStudy,
    audit: CorpusStudy,
    profile_protocol: Value,
    selection_protocol: Value,
    audit_protocol: Value,
    full_reference_protocol: Value,
    export_protocol: Option<Value>,
}

impl Research {
    pub(super) fn steps(&self) -> Result<Vec<StepRequest>, Fault> {
        let s = &self.execution;
        if s.development.device != s.audit.device || s.development.model != s.audit.model {
            return Err(Fault::Usage(
                "执行程序拟合与审计需要同一物理模型和设备".into(),
            ));
        }
        let worker = |id: &str,
                      action: &str,
                      study: &CorpusStudy,
                      protocol: &Value,
                      inputs: &[(&str, &str)]| {
            let bindings = inputs
                .iter()
                .map(|(key, from)| {
                    (
                        key.to_string(),
                        InputValue::Step {
                            step: from.to_string(),
                            pointer: String::new(),
                            schema: REPORT.into(),
                        },
                    )
                })
                .collect();
            let mut s = StepRequest::new(
                id,
                Action::Worker {
                    request: json!({"op":"loop_efficiency","id":id,"action":action,"study":study,"protocol":protocol}),
                    options: BTreeMap::from([("device".into(), study.device.clone())]),
                    bindings,
                    output_schema: Some(REPORT.into()),
                },
            );
            s.actor = Some("Atlas".into());
            s
        };
        let mut result = vec![
            worker(
                "decode_profile",
                "decode_profile",
                &s.development,
                &s.profile_protocol,
                &[],
            ),
            worker(
                "select",
                "decode_graph",
                &s.development,
                &s.selection_protocol,
                &[("profile_report", "decode_profile")],
            ),
            worker(
                "audit",
                "decode_graph",
                &s.audit,
                &s.audit_protocol,
                &[
                    ("profile_report", "decode_profile"),
                    ("selection_report", "select"),
                ],
            ),
            worker(
                "reference",
                "graph_reference",
                &s.audit,
                &s.full_reference_protocol,
                &[("audit_report", "audit")],
            ),
        ];
        if let Some(protocol) = &s.export_protocol {
            result.push(worker(
                "export",
                "execution_export",
                &s.audit,
                protocol,
                &[("audit_report", "audit"), ("reference_report", "reference")],
            ));
        }
        if let Some(protocol) = &s.storage_protocol {
            let mut scan = worker("weights", "weight_rows", &s.development, protocol, &[]);
            if let Action::Worker { options, .. } = &mut scan.action {
                options.remove("device");
            }
            result.insert(0, scan);
        }
        Ok(result)
    }
}
