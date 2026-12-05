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

/// 请求文件的版本化标识；构造请求时必须写入该值。
pub const SCHEMA_SPECIMEN_LAB_REQUEST: &str = "atlas.specimen_lab_request/1";
/// 报告文件的版本化标识；`run` 写出的报告固定携带该值。
pub const SCHEMA_SPECIMEN_LAB_REPORT: &str = "atlas.specimen_lab_report/1";

/// 本轮有执行器的配方，不是 Atlas 可表达的模型类型全集。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "family", content = "parameters", rename_all = "snake_case")]
pub enum Specimen {
    /// 带内置执行器的注意力配方。
    Attention(attention::AttentionCase),
    /// 路由配方；参与协作面板时必须提供已准备的问题。
    Routing(routing::RoutingCase),
    /// 中位数配方。
    Median(median::MedianCase),
    /// 末次写入键值记忆配方。
    Retrieval(retrieval::RetrievalCase),
}

/// 一件入样标本及其题组标签；同一请求内 `case_id` 唯一，标本条件不得重复入样。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Sample {
    /// 请求内唯一的样本标识；报告与试次按它引用样本。
    pub case_id: String,
    /// 题组标签，把样本归入同一条筛选规则；不得为空白。
    pub cohort: String,
    /// 样本所属数据分区；由竞技场与报告原样携带。
    pub split: Split,
    /// 该样本实际执行的配方。
    pub specimen: Specimen,
}

/// 一次实验的完整请求：样本清单、竞技场配置与可选的理论、迁移、协作扩展。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabRequest {
    /// 请求版本标识；`run` 只接受 `SCHEMA_SPECIMEN_LAB_REQUEST`。
    pub schema: String,
    /// 入样标本；两件样本的标本条件摘要必须不同。
    pub cases: Vec<Sample>,
    /// 竞技场配置；决定策略面板与预算。
    pub arena: ArenaConfig,
    /// 可选的公式库覆盖；缺席时退回内置公式库。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub theories: Option<theories::TheoryLibrary>,
    /// 可选的外部预测与观测配对；由迁移比较消费。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<Transfer>,
    /// Opt-in controlled routing experiment; absent retains the historical LabReport surface.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<CooperativePanel>,
    /// 出处标签；不得为空白，报告原样回填。
    pub provenance: String,
}

/// 一件标本的独立观测，与配方族一一对应。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "family", content = "evidence", rename_all = "snake_case")]
pub enum Observation {
    /// 注意力配方的观测读数。
    Attention(attention::AttentionReading),
    /// 路由配方的观测读数。
    Routing(routing::RoutingReading),
    /// 中位数配方的观测读数。
    Median(median::MedianReading),
    /// 末次写入键值记忆配方的观测读数。
    Retrieval(retrieval::RetrievalReading),
}

/// 一件样本的完整记录：观测、公式使用与逐题试次。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Record {
    /// 本记录对应的样本标识，与请求中的 `Sample::case_id` 相同。
    pub case_id: String,
    /// 标本条件摘要；请求内唯一，重复的条件即拒绝入样。
    pub instance_digest: String,
    /// 样本的数据分区，供竞技场按分区汇总。
    pub split: Split,
    /// 标本观测；配方族与 `Sample::specimen` 一致。
    pub observation: Observation,
    /// 理论库在本件样本各试次上实际用到的公式记录。
    pub formula_uses: Vec<theories::TheoryUse>,
    /// 解盲后的题面、理论的候选预报与独立答案；策略调用只接收 Question。
    pub trials: Vec<Trial>,
    /// Present only for the opt-in controlled routing panel; omitted in legacy reports.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cooperation: Option<CooperativeCaseRecord>,
}

/// 一次实验的报告：请求回显、逐件记录、竞技场与迁移结果。
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct LabReport {
    /// 报告版本标识；固定写入 `SCHEMA_SPECIMEN_LAB_REPORT`。
    pub schema: String,
    /// 产生本报告的请求副本；`violations` 以它重放。
    pub request: LabRequest,
    /// 逐件样本记录，顺序与 `request.cases` 一致。
    pub records: Vec<Record>,
    /// 竞技场报告；含策略面板的逐项选择结果。
    pub arena: ArenaReport,
    /// 外部预测与观测的比较结果；请求未声明迁移时缺席。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub transfer: Option<TransferReport>,
    /// 出处标签，从请求回填。
    pub provenance: String,
    /// 报告内容的摘要；构造完成后对报告自身计算。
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
