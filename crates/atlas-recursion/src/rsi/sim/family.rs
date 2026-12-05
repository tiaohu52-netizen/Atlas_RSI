use std::collections::BTreeSet;

use crate::rsi::tasks::{
    RsiModelSpec, RsiTask, RsiTaskFamily, RsiTensor, TASK_BOTTOM_EIGEN, TASK_MEAN_ABS,
    TASK_MEDIAN_EIGEN, TASK_TOP_EIGEN,
};

use super::model::{SimConfig, SimModel};
use super::numeric::reference_truth;

/// 观测张量角色：词嵌入（非对称，`mean_abs`）。
const ROLE_EMBED: &str = "embed_tokens";

/// 观测张量角色：第一层权重的参数增量（非对称，`mean_abs`）。
const ROLE_DELTA: &str = "mlp.delta";

/// 观测张量角色：第一层权重的梯度（非对称，`mean_abs`）。
const ROLE_GRAD: &str = "mlp.grad";

/// 观测张量角色：激活协方差（对称，谱任务）。
const ROLE_ACT_COV: &str = "mlp.act_cov";

/// 观测张量角色：第一层权重的 Gram（对称，谱任务）。
const ROLE_PARAM_GRAM: &str = "mlp.param_gram";

/// 观测张量角色：梯度的 Gram（对称，谱任务）。
const ROLE_GRAD_GRAM: &str = "mlp.grad_gram";

/// 每个训练步产出的观测张量数。
const SIM_ROLES: usize = 6;

/// 生成一个合成模型任务族。
///
/// 训练一个独立的 BF16 模型（种子由 `seed` 决定），把逐步快照变成任务：
/// 非对称张量走 `mean_abs`，对称张量走 4 种谱任务。张量名带步号与种子，
/// 因此跨族不重叠；训练步数按 `size` 放大，保证每个族都能取到 `size` 个不同张量。
pub(crate) fn sim_family(
    seed: u64,
    difficulty: u32,
    size: usize,
    forbidden: &BTreeSet<String>,
) -> RsiTaskFamily {
    let needed = (size + forbidden.len() + SIM_ROLES - 1) / SIM_ROLES;
    let config = SimConfig {
        seed,
        steps: SimConfig::default().steps.max(needed.max(1) as u32),
        init_scale: 0.35 * (1.0 + 0.25 * difficulty as f64),
        ..SimConfig::default()
    };
    let mut model = SimModel::new(config.clone()).expect("默认合成模型配置合法");
    let training = model.train();

    let mut tasks: Vec<RsiTask> = Vec::with_capacity(size);
    'outer: for snapshot in &training.snapshots {
        let step = snapshot.step;
        let prefix = format!("model@{seed:016x}.step{step:03}");
        let width = config.hidden;
        let candidates: [(&str, &str, usize, usize, &[f64]); SIM_ROLES] = [
            (
                TASK_MEAN_ABS,
                ROLE_EMBED,
                config.vocab,
                width,
                &snapshot.embedding,
            ),
            (TASK_MEAN_ABS, ROLE_DELTA, width, width, &snapshot.delta_w1),
            (TASK_MEAN_ABS, ROLE_GRAD, width, width, &snapshot.grad_w1),
            (TASK_TOP_EIGEN, ROLE_ACT_COV, width, width, &snapshot.act_cov),
            (
                TASK_BOTTOM_EIGEN,
                ROLE_PARAM_GRAM,
                width,
                width,
                &snapshot.param_gram,
            ),
            (
                TASK_MEDIAN_EIGEN,
                ROLE_GRAD_GRAM,
                width,
                width,
                &snapshot.grad_gram,
            ),
        ];
        for (kind, role, rows, columns, data) in candidates {
            let name = format!("{prefix}.{role}.weight");
            if forbidden.contains(&name) {
                continue;
            }
            let truth = reference_truth(kind, rows, columns, data);
            tasks.push(RsiTask {
                id: format!("{kind}@{name}"),
                kind: kind.into(),
                tensor: RsiTensor {
                    name,
                    rows,
                    cols: columns,
                    data: data.to_vec(),
                },
                truth,
            });
            if tasks.len() == size {
                break 'outer;
            }
        }
    }
    assert_eq!(
        tasks.len(),
        size,
        "合成模型族的训练步数不足以产出 {size} 个不同张量"
    );
    RsiTaskFamily {
        seed,
        difficulty,
        model: RsiModelSpec {
            seed,
            d_model: config.hidden,
            layers: 3,
        },
        tasks,
    }
}
