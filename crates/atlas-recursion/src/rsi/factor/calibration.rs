//! F3 校准提示：从安慰剂维度与历史盲点记录中提取下一轮的优先级调整权重。

use super::*;

/// 从虚构模型校准中提取脆弱点提示。用于下一轮因子选择的优先级调整。
///
/// 返回 `(脆弱维度, 权重增益)`，其中权重增益表示该维度应获得的相对优先级提升。
/// 若无先验校准数据，返回空。
pub(super) fn extract_calibration_hints(
    model: &VirtualModelSpec,
    history: &[FactorAuditRecord],
) -> Result<Vec<(String, f64)>, RsiError> {
    let mut hints = Vec::new();

    // 若为 F3 校准模型，从安慰剂维度推导脆弱点
    if model.role == ROLE_F3_CALIBRATION && !model.placebo_axes.is_empty() {
        // V1（布线级）脆弱 → median_rule 相关轴容易误判
        // V2（权重级）脆弱 → sim.steps（训练通道）容易误判
        for axis in &model.placebo_axes {
            if axis.kind == "structural_zero" {
                hints.push(("virtual_model.role_calibration".into(), 0.3));
                hints.push(("virtual_model.median_rule".into(), 0.2));
            } else if axis.kind == "weight_zero" {
                hints.push(("virtual_model.sim_steps".into(), 0.4));
            } else if axis.kind == "resolution_bounded" {
                hints.push(("virtual_model.dynamic.hidden".into(), 0.2));
                hints.push(("virtual_model.dynamic.sim_steps".into(), 0.2));
            }
        }
    }

    // 从历史盲点记录中学习：被检测到代理伤害的维度应减权
    let mut blind_factors = BTreeMap::new();
    for record in history {
        if record.blind_spot_detected {
            *blind_factors.entry(record.factor_id.clone()).or_insert(0.0) +=
                record.proxy_harm_penalty;
        }
    }
    for (factor_id, harm) in blind_factors {
        hints.push((factor_id, -harm.min(1.0)));
    }

    let mut merged = BTreeMap::new();
    for (factor_id, contribution) in hints {
        *merged.entry(factor_id).or_insert(0.0) += contribution;
    }
    Ok(merged.into_iter().collect())
}
