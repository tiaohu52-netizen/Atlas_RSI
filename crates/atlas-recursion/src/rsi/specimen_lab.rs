//! 对同一可执行标本先提出单一答案，再比较独立观测。历史 `coevolution_report/1`
//! 的集合覆盖率另有含义；这里不重新解释它，也不把程序回放当作外部模型执行。

pub mod arena;
pub mod attention;
pub mod cooperative;
pub mod median;
pub mod retrieval;
pub mod routing;
pub mod surface;
pub mod theories;
pub mod transfer;

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use arena::{ArenaConfig, ArenaReport};
pub use cooperative::{
    attach_cooperations, discover_panel, request_for, validate_panel, CaseCooperation,
    CooperativeCaseRecord, CooperativeConfig, CooperativePanel, CooperativePrior,
    CooperativeRouteRecord, CooperativeSelectionRecord,
};
use surface::{BoundTrial, Split, Trial};
pub use transfer::{attach_observations, attach_predictions, Transfer, TransferReport};

pub const SCHEMA_SPECIMEN_LAB_REQUEST: &str = "atlas.specimen_lab_request/1";
pub const SCHEMA_SPECIMEN_LAB_REPORT: &str = "atlas.specimen_lab_report/1";

/// 本轮有执行器的配方，不是 Atlas 可表达的模型类型全集。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "family", content = "parameters", rename_all = "snake_case")]
pub enum Specimen {
    Attention(attention::AttentionCase),
    Routing(routing::RoutingCase),
    Median(median::MedianCase),
    Retrieval(retrieval::RetrievalCase),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sample {
    pub case_id: String,
    pub cohort: String,
    pub split: Split,
    pub specimen: Specimen,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabRequest {
    pub schema: String,
    pub cases: Vec<Sample>,
    pub arena: ArenaConfig,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theories: Option<theories::TheoryLibrary>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<Transfer>,
    /// Opt-in controlled routing experiment; absent retains the historical LabReport surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<CooperativePanel>,
    pub provenance: String,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "family", content = "evidence", rename_all = "snake_case")]
pub enum Observation {
    Attention(attention::AttentionReading),
    Routing(routing::RoutingReading),
    Median(median::MedianReading),
    Retrieval(retrieval::RetrievalReading),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Record {
    pub case_id: String,
    pub instance_digest: String,
    pub split: Split,
    pub observation: Observation,
    pub formula_uses: Vec<theories::TheoryUse>,
    /// 解盲后的题面、理论的候选预报与独立答案；策略调用只接收 Question。
    pub trials: Vec<Trial>,
    /// Present only for the opt-in controlled routing panel; omitted in legacy reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<CooperativeCaseRecord>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabReport {
    pub schema: String,
    pub request: LabRequest,
    pub records: Vec<Record>,
    pub arena: ArenaReport,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<TransferReport>,
    pub provenance: String,
    pub report_digest: String,
}

pub(super) fn digest<T: Serialize>(value: &T) -> Result<String, String> {
    let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    Ok(atlas_digest::sha256_prefixed(&bytes))
}

impl Specimen {
    fn condition_digest(&self) -> Result<String, String> {
        match self {
            Self::Attention(s) => s.condition_digest(),
            Self::Routing(s) => s.condition_digest(),
            Self::Median(s) => s.condition_digest(),
            Self::Retrieval(s) => s.condition_digest(),
        }
    }

    fn study(&self) -> Result<(Observation, Vec<Trial>), String> {
        match self {
            Self::Attention(s) => attention::study(s).map(|(r, t)| (Observation::Attention(r), t)),
            Self::Routing(s) => routing::study(s).map(|(r, t)| (Observation::Routing(r), t)),
            Self::Median(s) => median::study(s).map(|(r, t)| (Observation::Median(r), t)),
            Self::Retrieval(s) => retrieval::study(s).map(|(r, t)| (Observation::Retrieval(r), t)),
        }
    }
}

/// 重复的物理实验不能通过更改 case_id 或题组名字成为新的封存样本。
pub fn run(request: &LabRequest) -> Result<LabReport, String> {
    if request.schema != SCHEMA_SPECIMEN_LAB_REQUEST || request.provenance.trim().is_empty() {
        return Err("specimen lab 需要带版本的请求和出处".into());
    }
    let mut ids = BTreeSet::new();
    let mut partitions = BTreeMap::new();
    let mut prepared = request
        .cooperation
        .as_ref()
        .map(|panel| cooperative::prepare(request, panel))
        .transpose()?
        .unwrap_or_default();
    let mut records = Vec::new();
    let mut tasks = Vec::new();
    let compiled = request
        .theories
        .as_ref()
        .map(theories::TheoryLibrary::compile)
        .transpose()?
        .flatten();
    for sample in &request.cases {
        if sample.case_id.trim().is_empty()
            || !ids.insert(&sample.case_id)
            || sample.cohort.trim().is_empty()
        {
            return Err(format!("重复或空白的 case/cohort：{}", sample.case_id));
        }
        let instance_digest = sample.specimen.condition_digest()?;
        if let Some(previous) = partitions.insert(instance_digest.clone(), sample.split) {
            return Err(format!(
                "观察条件相同的标本重复入样：{} ({previous:?}/{:?})",
                sample.case_id, sample.split
            ));
        }
        let (observation, mut trials, cooperation) =
            if let (Some(_), Specimen::Routing(case)) = (&request.cooperation, &sample.specimen) {
                // Opt-in is fail-closed: never consult the historical built-in routing hypotheses.
                let p = prepared.remove(&sample.case_id).ok_or_else(|| {
                    format!("{}: missing prepared routing forecast", sample.case_id)
                })?;
                let (reading, trials) = routing::study_panel(case, p.question)
                    .map_err(|reason| format!("{}: {reason}", sample.case_id))?;
                (Observation::Routing(reading), trials, Some(p.record))
            } else {
                let (reading, trials) = sample
                    .specimen
                    .study()
                    .map_err(|reason| format!("{}: {reason}", sample.case_id))?;
                (reading, trials, None)
            };
        let mut formula_uses = Vec::new();
        for trial in &mut trials {
            if let Some(theories) = &request.theories {
                let lib = compiled
                    .as_ref()
                    .unwrap_or_else(|| atlas_formula::library());
                formula_uses.extend(theories.predict(lib, &mut trial.question)?);
            }
            tasks.push(BoundTrial {
                split: sample.split,
                cohort: sample.cohort.clone(),
                case_id: sample.case_id.clone(),
                instance_digest: instance_digest.clone(),
                trial: trial.clone(),
            });
        }
        records.push(Record {
            case_id: sample.case_id.clone(),
            instance_digest,
            split: sample.split,
            observation,
            formula_uses,
            trials,
            cooperation,
        });
    }
    let arena = arena::run_arena(&request.arena, &tasks)?;
    if request.cooperation.is_some() {
        cooperative::link_selections(&mut records, &arena)?;
    }
    let transfer = request
        .transfer
        .as_ref()
        .map(transfer::compare)
        .transpose()?;
    let mut report = LabReport {
        schema: SCHEMA_SPECIMEN_LAB_REPORT.into(),
        request: request.clone(),
        records,
        arena,
        transfer,
        provenance: request.provenance.clone(),
        report_digest: String::new(),
    };
    report.report_digest = digest(&report)?;
    Ok(report)
}

/// 只重放确定性标本与比较算法，并不声称能再次执行外部观测的模型。
pub fn violations(report: &LabReport) -> Vec<String> {
    match run(&report.request) {
        Ok(replay) if &replay == report => Vec::new(),
        Ok(_) => {
            vec!["specimen_lab 报告与请求重放不一致（标本、逐题、策略、外部配对或摘要）".into()]
        }
        Err(reason) => vec![reason],
    }
}

#[cfg(test)]
mod tests;
