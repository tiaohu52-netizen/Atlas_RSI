use std::collections::{BTreeMap, BTreeSet};

use crate::error::LedgerError;
use crate::reliability::{Band, Reliability, ReliabilityType};

use super::build::{build, compute_data_scalars};
use super::types::{RoleArtifact, RoleCard, RoleStatus};

/// 把多次独立测量（逐 seed）聚合成一张带 `S(n, band)` 的角色卡账本。
///
/// 点估计 = 各 seed `R` 的均值；`band = 均值 ± 样本标准差（n−1）`。
/// `(g_z, g_f, G_vv)` 保留首个 seed 的测量值，逐 seed `R` 写入 `role_samples`；
/// 需要复核时以 `replicas` 列出的输入文件为准。
pub fn aggregate(inputs: &[RoleArtifact]) -> Result<RoleArtifact, LedgerError> {
    if inputs.is_empty() {
        return Err(LedgerError::invalid("replicates", "至少需要一个输入"));
    }
    let mut built = Vec::with_capacity(inputs.len());
    for input in inputs {
        built.push(build(input.clone())?);
    }
    if built.len() == 1 {
        return Ok(built.remove(0));
    }
    let base = &built[0];
    let base_keys: BTreeSet<String> = base.cards.iter().map(|card| card.id.clone()).collect();
    let base_missing: BTreeSet<(String, String, String)> = base
        .missing
        .iter()
        .map(|m| (m.data.clone(), m.task.clone(), m.variable.clone()))
        .collect();
    for other in &built[1..] {
        if other.model != base.model || other.corpus != base.corpus {
            return Err(LedgerError::Incompatible(
                "replicates 的 model/corpus 不一致".to_string(),
            ));
        }
        if other.cond_threshold != base.cond_threshold
            || other.linearization_radius != base.linearization_radius
            || other.projection != base.projection
        {
            return Err(LedgerError::Incompatible(
                "replicates 的 cond_threshold / radius / projection 不一致".to_string(),
            ));
        }
        let keys: BTreeSet<String> = other.cards.iter().map(|card| card.id.clone()).collect();
        if keys != base_keys {
            return Err(LedgerError::Incompatible(
                "replicates 的三元组集合不一致".to_string(),
            ));
        }
        let missing: BTreeSet<(String, String, String)> = other
            .missing
            .iter()
            .map(|m| (m.data.clone(), m.task.clone(), m.variable.clone()))
            .collect();
        if missing != base_missing {
            return Err(LedgerError::Incompatible(
                "replicates 的缺失三元组集合不一致".to_string(),
            ));
        }
    }

    let mut by_key: BTreeMap<String, Vec<&RoleCard>> = BTreeMap::new();
    for artifact in &built {
        for card in &artifact.cards {
            by_key.entry(card.id.clone()).or_default().push(card);
        }
    }

    let mut cards = Vec::with_capacity(base.cards.len());
    for card in &base.cards {
        let reps = by_key.get(&card.id).expect("build 已校验三元组集合一致");
        let computed: Vec<&&RoleCard> = reps
            .iter()
            .filter(|rep| matches!(rep.status, RoleStatus::Computed | RoleStatus::CondExceeded))
            .collect();
        if computed.len() != reps.len() {
            if reps.iter().any(|rep| rep.status != card.status) {
                return Err(LedgerError::Incompatible(format!(
                    "{} 的 replicates 状态不一致",
                    card.id
                )));
            }
            cards.push(card.clone());
            continue;
        }
        let roles: Vec<f64> = reps
            .iter()
            .map(|rep| {
                rep.role.ok_or_else(|| {
                    LedgerError::invalid("role", format!("{} 的 replicates 缺 R", card.id))
                })
            })
            .collect::<Result<_, _>>()?;
        let n = roles.len();
        let mean = roles.iter().sum::<f64>() / n as f64;
        let sd =
            (roles.iter().map(|role| (role - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt();
        let band = Band {
            lo: mean - sd,
            hi: mean + sd,
        };
        band.validate()?;

        if reps
            .iter()
            .any(|rep| rep.influence_profile.len() != card.influence_profile.len())
        {
            return Err(LedgerError::Incompatible(format!(
                "{} 的 influence_profile 长度不一致",
                card.id
            )));
        }
        let influence_profile: Vec<f64> = (0..card.influence_profile.len())
            .map(|i| reps.iter().map(|rep| rep.influence_profile[i]).sum::<f64>() / n as f64)
            .collect();
        let loss = reps.iter().map(|rep| rep.loss).sum::<f64>() / n as f64;
        let cond_g = reps.iter().filter_map(|rep| rep.cond_g).reduce(f64::max);
        let mut status = RoleStatus::Computed;
        let mut note = None;
        let mut reliability = Reliability {
            kind: ReliabilityType::S,
            radius: card.radius,
            n: Some(n),
            band: Some(band),
            cond_g,
        };
        if let Some(cond) = cond_g {
            if cond > base.cond_threshold {
                status = RoleStatus::CondExceeded;
                reliability.kind = ReliabilityType::U;
                note = Some(format!(
                    "cond(G)={cond:.3e} 超过阈值 {:.3e}",
                    base.cond_threshold
                ));
            }
        }
        let (scalar, projection) = match &base.projection {
            Some(projection) => match (
                projection.task_weights.get(&card.task).copied(),
                projection.variable_weights.get(&card.variable).copied(),
            ) {
                (Some(wt), Some(wv)) => (Some(wt * wv * mean), Some(projection.name.clone())),
                _ => (None, None),
            },
            None => (None, None),
        };
        let aggregate_note = format!(
            "role 为 {} 个 seed 的均值；g_z/g_f/G_vv 为首个 seed 的测量值",
            n
        );
        let note = Some(match note {
            Some(reason) => format!("{reason}；{aggregate_note}"),
            None => aggregate_note,
        });
        let mut out = card.clone();
        out.role = Some(mean);
        out.role_samples = roles;
        out.loss = loss;
        out.influence_profile = influence_profile;
        out.novelty = mean_option(reps.iter().map(|rep| rep.novelty));
        out.redundancy = mean_option(reps.iter().map(|rep| rep.redundancy));
        out.cond_g = cond_g;
        out.reliability = reliability;
        out.status = status;
        out.note = note;
        out.scalar = scalar;
        out.projection = projection;
        cards.push(out);
    }

    let mut result = base.clone();
    result.cards = cards;
    result.missing = base.missing.clone();
    result.data_scalars = compute_data_scalars(&result, &result.cards);
    Ok(result)
}
fn mean_option(values: impl Iterator<Item = Option<f64>>) -> Option<f64> {
    let values: Vec<f64> = values.collect::<Option<Vec<_>>>()?;
    if values.is_empty() {
        None
    } else {
        Some(values.iter().sum::<f64>() / values.len() as f64)
    }
}
