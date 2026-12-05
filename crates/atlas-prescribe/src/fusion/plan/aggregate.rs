use std::collections::BTreeMap;

use crate::verdict::FieldArtifact;

use super::{Aggregated, CellAcc};

pub(crate) fn aggregate(field: &FieldArtifact) -> Result<Aggregated, String> {
    let mut cells: BTreeMap<(i32, String), CellAcc> = BTreeMap::new();
    let mut total = 0.0;
    let mut response_total = 0.0;
    for module in &field.modules {
        // 只排除结构性不产生目标能量的 norm/head；其它角色（包括模型自报的
        // 新角色）一律按自己的桶进入规划，不在代码里维护角色白名单。
        if matches!(module.role.as_str(), "norm" | "head") || module.weight_numel <= 0.0 {
            continue;
        }
        let layer = module
            .layer
            .ok_or_else(|| format!("模块 {} 缺 layer，不能做区域规划", module.module))?;
        let target = module.target_rms_weight.powi(2) * module.weight_numel;
        if target <= 0.0 {
            continue;
        }
        let response = module
            .response_rms_weight
            .ok_or_else(|| {
                format!(
                    "模块 {} 缺 response_rms_weight：响应能量未测，不能按 0 计入 response_share",
                    module.module
                )
            })?
            .powi(2)
            * module.weight_numel;
        let cell = cells.entry((layer, module.role.clone())).or_default();
        cell.target += target;
        cell.response += response;
        total += target;
        response_total += response;
        if module.reach_lora != 0 {
            cell.reach_num += target;
        }
        if let Some(cos) = module.cos_response_path {
            cell.cos_num += response * cos;
            cell.cos_weight += response;
        }
    }
    if cells.is_empty() || total <= 0.0 {
        return Err("没有可用的非 norm/head 区域能量".to_string());
    }
    Ok(Aggregated {
        cells,
        total,
        response_total,
    })
}

pub(crate) fn covered_energy(agg: &Aggregated) -> f64 {
    agg.cells.values().map(|c| c.target * c.reach()).sum()
}

pub(crate) fn big_n_layers(field: &FieldArtifact) -> i32 {
    field
        .modules
        .iter()
        .filter_map(|m| m.layer)
        .filter(|l| *l >= 0)
        .max()
        .map(|l| l + 1)
        .unwrap_or(0)
}

/// tap -> (role -> 累计目标份额, 累计路径 cos)
pub(crate) fn supply_by_tap(
    agg: &Aggregated,
    n_layers: i32,
) -> BTreeMap<i32, (BTreeMap<String, f64>, Option<f64>)> {
    let mut out = BTreeMap::new();
    for tap in 0..n_layers {
        let mut by_role: BTreeMap<String, f64> = BTreeMap::new();
        let mut cum_total = 0.0;
        let mut cos_num = 0.0;
        let mut cos_weight = 0.0;
        for ((layer, role), cell) in &agg.cells {
            if *layer < 0 || *layer > tap {
                continue;
            }
            cum_total += cell.target;
            *by_role.entry(role.clone()).or_insert(0.0) += cell.target;
            cos_num += cell.cos_num;
            cos_weight += cell.cos_weight;
        }
        if cum_total > 0.0 {
            for value in by_role.values_mut() {
                *value /= cum_total;
            }
        }
        let cos = if cos_weight > 0.0 {
            Some(cos_num / cos_weight)
        } else {
            None
        };
        out.insert(tap, (by_role, cos));
    }
    out
}
