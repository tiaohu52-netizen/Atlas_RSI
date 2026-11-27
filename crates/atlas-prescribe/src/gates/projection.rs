//! 把 `atlas.projection_solution/1` 接成训练处方的结构前置门。
//!
//! 投影解回答「一组算子能不能在预算内覆盖目标角色」；处方回答「训练后选哪个
//! 方法」。两者不是同一个对象，因此这里只做两件事：
//! 1. 校验投影解与本次 probe/profile/目标确实绑定同一基座、同一语料、同一批目标档；
//! 2. 把投影状态转成处方可消费的摘要，并在结构层失败时禁止推荐。
//!
//! **不把 `structurally_covered` 当训练可达**：投影解没有 `reach_func /
//! reach_supp / matched null`，它只是允许进入训练前候选比较的必要条件。

use crate::plan::{EvidenceLevel, ProjectionAssessment};
use crate::projection::{CoverStatus, ProjectionSolution, SCHEMA_PROJECTION_SOLUTION};

use super::GateError;

/// 处方的身份绑定；从 probe/profile 抽出，避免测试构造整份产物。
pub(crate) struct PlanBinding<'a> {
    /// 模型 spec。
    pub model_id: &'a str,
    /// 权重短哈希。
    pub weight_hash: &'a str,
    /// 语料名。
    pub corpus_id: &'a str,
    /// 原始语料路径。
    pub corpus_path: &'a str,
    /// 原始语料文件指纹。
    pub corpus_fingerprint: &'a str,
    /// 用户目标档位。
    pub target_rungs: &'a [String],
}

/// 投影解对处方的约束结果。
#[derive(Debug)]
pub(crate) struct ProjectionCheck {
    /// 写进处方的摘要。
    pub assessment: ProjectionAssessment,
    /// 是否禁止给出单一推荐。
    pub blocks: bool,
    /// 结构层理由；来自解本身，不在这里重新解释。
    pub reasons: Vec<String>,
    /// 投影解声明的缺失测量。
    pub missing: Vec<String>,
}

/// 校验绑定并生成结构前置门。
pub(crate) fn check(
    solution: &ProjectionSolution,
    binding: &PlanBinding<'_>,
) -> Result<ProjectionCheck, GateError> {
    if solution.schema != SCHEMA_PROJECTION_SOLUTION {
        return Err(GateError::Projection(format!(
            "schema 应为 {SCHEMA_PROJECTION_SOLUTION}，实际 {}",
            solution.schema
        )));
    }
    if solution.base != binding.model_id {
        return Err(GateError::Projection(format!(
            "投影解基座 {} 与处方基座 {} 不一致",
            solution.base, binding.model_id
        )));
    }
    if let Some(hash) = &solution.base_weight_hash {
        if !hash.eq_ignore_ascii_case(binding.weight_hash) {
            return Err(GateError::Projection(format!(
                "投影解权重指纹 {hash} 与处方权重指纹 {} 不一致",
                binding.weight_hash
            )));
        }
    }
    if solution.data != binding.corpus_id && solution.data != binding.corpus_path {
        return Err(GateError::Projection(format!(
            "投影解语料 {} 既不是处方语料名 {} 也不是语料路径 {}",
            solution.data, binding.corpus_id, binding.corpus_path
        )));
    }
    if let Some(fingerprint) = &solution.data_fingerprint {
        if !same_hash(fingerprint, binding.corpus_fingerprint) {
            return Err(GateError::Projection(format!(
                "投影解语料指纹 {fingerprint} 与处方语料指纹 {} 不一致",
                binding.corpus_fingerprint
            )));
        }
    }
    for rung in &solution.requirement.target_rungs {
        if !binding.target_rungs.contains(rung) {
            return Err(GateError::Projection(format!(
                "投影解目标档 {rung} 不在处方目标档 {:?} 内",
                binding.target_rungs
            )));
        }
    }
    if solution.evidence_level == crate::projection::EvidenceLevel::PriorOnly {
        return Err(GateError::Projection(
            "投影解 evidence_level=prior_only 没有投影场，不能进入处方".to_string(),
        ));
    }

    let blocks = solution.status != CoverStatus::StructurallyCovered;
    let reasons = if solution.why.is_empty() {
        vec![status_reason(solution.status).to_string()]
    } else {
        solution.why.clone()
    };
    let assessment = ProjectionAssessment {
        run: solution.run.clone(),
        status: solution.status,
        evidence_level: evidence_level(solution.evidence_level),
        selected_operators: solution.selection.operators.clone(),
        coverage: solution.selection.coverage,
        cost: solution.selection.cost,
        fully_covered: solution.selection.fully_covered,
        basis: solution.measure.basis.clone(),
        target_roles: solution.measure.target_roles.clone(),
        pareto_alternatives: solution
            .pareto
            .iter()
            .map(|option| option.operators.clone())
            .collect(),
        missing_measurements: solution.missing_measurements.clone(),
        diagnostics: solution.diagnostics.clone(),
    };

    Ok(ProjectionCheck {
        assessment,
        blocks,
        reasons,
        missing: solution.missing_measurements.clone(),
    })
}

fn status_reason(status: CoverStatus) -> &'static str {
    match status {
        CoverStatus::StructurallyCovered => "结构覆盖通过；仍只到 structural_only，不冒充训练可达",
        CoverStatus::InsufficientCoverage => "候选集合只能覆盖部分目标能量",
        CoverStatus::StructurallyExcluded => "没有注册算子能碰到目标角色",
        CoverStatus::PathConflict => "选中算子与 A/B 路径冲突",
        CoverStatus::NeedsInteractionMeasurement => "多算子组合缺实测 ΔΔ",
        CoverStatus::Pareto => "多个覆盖/成本解互不支配",
    }
}

fn evidence_level(level: crate::projection::EvidenceLevel) -> EvidenceLevel {
    match level {
        crate::projection::EvidenceLevel::PriorOnly => EvidenceLevel::PriorOnly,
        crate::projection::EvidenceLevel::LocalProbe => EvidenceLevel::LocalProbe,
        crate::projection::EvidenceLevel::Corpus => EvidenceLevel::Corpus,
    }
}

fn same_hash(a: &str, b: &str) -> bool {
    a.trim_start_matches("sha256:")
        .eq_ignore_ascii_case(b.trim_start_matches("sha256:"))
}

#[cfg(test)]
mod tests;
