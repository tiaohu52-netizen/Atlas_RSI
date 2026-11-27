//! 匹配 null 的协议校验。
//!
//! 设计见 TRAINING_PLAN §4.2 / §5.5：可辨识性要求 null 与方法**同源**——
//! 同算子类、同预算、最大熵随机内容、数据无关、多 seed、训练前冻结。
//! 只有均值和标准差而没有协议的 band，无法确认这些条件，只能当作
//! “未测到匹配 null”，不能用来给正判决。
//!
//! 本模块只校验声明，不训练、不重算 band；协议里的 `frozen_at` 是自报字段，
//! 训练开始时间不在测量契约里，时序本身无法在这里验证。

use super::measure::MeasurementArgs;
use super::types::NullBand;

/// 协议与处理臂是否同源；不同源时返回具体原因。
pub fn check(
    band: &NullBand,
    operator: &str,
    model: &str,
    corpus: &str,
    args: &MeasurementArgs,
) -> Result<(), String> {
    let protocol = band
        .protocol
        .as_ref()
        .ok_or_else(|| "null band 缺 protocol，无法确认与处理臂同源".to_string())?;

    if protocol.operator != operator {
        return Err(format!(
            "null 算子 {} 与处理臂 {operator} 不同",
            protocol.operator
        ));
    }
    let null_model = protocol
        .model
        .as_deref()
        .ok_or_else(|| "null band 未绑定模型，无法证明与处理臂同源".to_string())?;
    if null_model != model {
        return Err(format!("null 模型 {null_model} 与处理臂 {model} 不同"));
    }
    let null_corpus = protocol
        .corpus
        .as_deref()
        .ok_or_else(|| "null band 未绑定语料，无法证明与处理臂同源".to_string())?;
    if null_corpus != corpus {
        return Err(format!("null 语料 {null_corpus} 与处理臂 {corpus} 不同"));
    }
    let steps = args
        .steps
        .ok_or_else(|| "测量缺 args.steps，无法核对 null 预算".to_string())?;
    if protocol.steps != steps {
        return Err(format!(
            "null steps {} 与处理臂 {steps} 不同",
            protocol.steps
        ));
    }
    let lr = args
        .lr
        .ok_or_else(|| "测量缺 args.lr，无法核对 null 预算".to_string())?;
    if !protocol.lr.is_finite() || (protocol.lr - lr).abs() > 1e-12 {
        return Err(format!("null lr {} 与处理臂 {lr} 不同", protocol.lr));
    }
    if let (Some(null_rank), Some(arm_rank)) = (protocol.rank, args.rank) {
        if null_rank != arm_rank {
            return Err(format!("null rank {null_rank} 与处理臂 {arm_rank} 不同"));
        }
    }
    if protocol.content.trim().is_empty() {
        return Err("null protocol 缺随机内容口径".to_string());
    }
    if !protocol.independent_of_data {
        return Err("null 内容依赖训练数据，不是匹配 null".to_string());
    }
    if protocol.frozen_at.trim().is_empty() {
        return Err("null protocol 缺 frozen_at，无法确认训练前冻结".to_string());
    }
    if protocol.seeds.len() < 2 {
        return Err(format!(
            "null 只有 {} 个 seed，至少需要 2 个才能估计方差",
            protocol.seeds.len()
        ));
    }
    let mut unique = protocol.seeds.clone();
    unique.sort_unstable();
    unique.dedup();
    if unique.len() != protocol.seeds.len() {
        return Err("null protocol 的 seeds 有重复".to_string());
    }
    if band.n != protocol.seeds.len() {
        return Err(format!(
            "null band n={} 与 seeds 数 {} 不一致",
            band.n,
            protocol.seeds.len()
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests;
