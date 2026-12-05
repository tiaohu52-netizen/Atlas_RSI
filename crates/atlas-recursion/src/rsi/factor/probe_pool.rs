//! 探针池汇聚：把五个信号域的探针按固定顺序汇成候选探针池与具名信号表。

use super::*;

mod context;
mod emergence;
mod specimen_lab;
mod storage;
mod topology_train;
mod virtual_model;

/// 汇聚五条真实 Atlas 信号，产出候选探针池与具名信号表。
///
/// 五条信号分别来自：虚构模型声明的四个独立干预轴（`median_rule`、`family+width`、
/// `spectral_spread`、`sim.steps`，均为出题载体）；[`crate::rsi::emergence`] 同一族
/// 同一指标上的被选定律与常数零模型；[`crate::rsi::storage`] 同一张量上的两个压缩方案；
/// [`crate::rsi::topology_train`] 同一架构上的两个学习率；[`crate::rsi::specimen_lab`]
/// 同一 target 上由 sealed 题面真值裁决的两个竞争理论。后四类只作为上下文信号。
/// 所有运行都由 `seed` 确定性派生，矩阵规模受限（≤5×5）。缺失字段以 `None` +
/// 具名状态保留，不补零。
pub fn gather_factor_probes(
    seed: u64,
    model: &VirtualModelSpec,
    ledger: &DebtLedger,
    proposals: &RsiProposals,
    policy: &Policy,
    history: &[FactorAuditRecord],
) -> Result<(Vec<FactorProbe>, BTreeMap<String, SignalReading>), RsiError> {
    let mut probes: Vec<FactorProbe> = Vec::new();
    let mut signals: BTreeMap<String, SignalReading> = BTreeMap::new();

    virtual_model::collect(seed, model, &mut probes, &mut signals)?;
    emergence::collect(seed, &mut probes, &mut signals)?;
    storage::collect(&mut probes, &mut signals)?;
    topology_train::collect(seed, &mut probes, &mut signals)?;
    specimen_lab::collect(&mut probes, &mut signals)?;
    context::collect(model, ledger, proposals, policy, history, &probes, &mut signals)?;

    Ok((probes, signals))
}
