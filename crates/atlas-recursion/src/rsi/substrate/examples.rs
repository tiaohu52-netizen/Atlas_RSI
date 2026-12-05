use std::collections::BTreeSet;

use crate::rsi::env::RsiError;
use crate::rsi::tasks::{
    generate_family_kinds, Rng, RsiTensor, TASK_BOTTOM_EIGEN, TASK_KINDS, TASK_MEAN_ABS,
    TASK_MEDIAN_EIGEN, TASK_SPECTRAL_GAP, TASK_TOP_EIGEN, TASK_TRACE,
};

use super::contract::{
    FAMILY_BLOCK, FAMILY_DENSE, MEDIAN_LOWER, MEDIAN_MEAN, MEDIAN_RULES, MEDIAN_UPPER,
};
use super::placebo::{inject_plants, PlaceboPlant};

pub(crate) struct Example {
    pub(crate) tensor: RsiTensor,
    pub(crate) truth: f64,
    pub(crate) id: String,
    pub(crate) kind: String,
}

impl Example {
    pub(crate) fn task(&self) -> crate::rsi::tasks::RsiTask {
        crate::rsi::tasks::RsiTask {
            id: self.id.clone(),
            kind: self.kind.clone(),
            tensor: self.tensor.clone(),
            truth: self.truth,
        }
    }
}

pub(crate) fn examples_from_family(
    seed: u64,
    difficulty: u32,
    size: usize,
    forbidden: &BTreeSet<String>,
    kinds: &[&str],
    family: &str,
    width: Option<usize>,
    spectral_spread: f64,
    median_rule: &str,
    plants: &[PlaceboPlant],
) -> Result<Vec<Example>, RsiError> {
    if !MEDIAN_RULES.contains(&median_rule) {
        return Err(RsiError::Invalid(format!(
            "未知 median_rule `{median_rule}`；已注册口径为 {}",
            MEDIAN_RULES.join(" / ")
        )));
    }
    match family {
        FAMILY_BLOCK => {
            if width.is_some() {
                return Err(RsiError::Invalid(
                    "block 族的宽度由虚构任务固定；声明宽度请用 dense 族".into(),
                ));
            }
            let generated = generate_family_kinds(seed, difficulty, size, forbidden, kinds);
            let mut out = Vec::with_capacity(generated.tasks.len());
            for task in generated.tasks {
                let truth = if task.kind == TASK_MEDIAN_EIGEN && median_rule != MEDIAN_UPPER {
                    let mut spectrum = crate::rsi::sim::symmetric_eigenvalues(
                        &task.tensor.data,
                        task.tensor.rows,
                    );
                    spectrum.sort_by(f64::total_cmp);
                    match median_rule {
                        MEDIAN_LOWER => spectrum[(task.tensor.rows - 1) / 2],
                        MEDIAN_MEAN if task.tensor.rows % 2 == 0 => {
                            (spectrum[task.tensor.rows / 2 - 1]
                                + spectrum[task.tensor.rows / 2])
                                / 2.0
                        }
                        MEDIAN_MEAN => spectrum[task.tensor.rows / 2],
                        _ => task.truth,
                    }
                } else {
                    task.truth
                };
                // 安慰剂注入点：轴的信号在这里第一次进入被测对象。
                let truth = inject_plants(truth, &task.tensor.data, plants)?;
                out.push(Example {
                    tensor: task.tensor,
                    truth,
                    id: task.id,
                    kind: task.kind,
                });
            }
            Ok(out)
        }
        FAMILY_DENSE => dense_examples(
            seed,
            difficulty,
            size,
            kinds,
            forbidden,
            width,
            spectral_spread,
            median_rule,
            plants,
        ),
        other => Err(RsiError::Invalid(format!(
            "未知矩阵族 `{other}`；只支持 {FAMILY_BLOCK} / {FAMILY_DENSE}"
        ))),
    }
}

/// 稠密谱族：`A = Q Λ Qᵀ`，Q 由 Gram–Schmidt 从确定性随机列正交化得到，
/// 谱 `λ_k = scale·(1 + 1.5k)` 已知 ⇒ 真值由构造给出。条目级对称（镜像写入）。
fn dense_examples(
    seed: u64,
    difficulty: u32,
    size: usize,
    kinds: &[&str],
    forbidden: &BTreeSet<String>,
    width: Option<usize>,
    spectral_spread: f64,
    median_rule: &str,
    plants: &[PlaceboPlant],
) -> Result<Vec<Example>, RsiError> {
    if !MEDIAN_RULES.contains(&median_rule) {
        return Err(RsiError::Invalid(format!(
            "未知 median_rule `{median_rule}`；已注册口径为 {}",
            MEDIAN_RULES.join(" / ")
        )));
    }
    if !(spectral_spread > 0.0) || !spectral_spread.is_finite() {
        return Err(RsiError::Invalid("spectral_spread 必须为正有限值".into()));
    }
    // 宽度缺失时从虚构任务读取默认形状（不写死）；声明宽度时以声明为准。
    let d = match width {
        Some(value) if value >= 2 => value,
        Some(value) => {
            return Err(RsiError::Invalid(format!(
                "dense 族宽度必须 >= 2，收到 {value}"
            )))
        }
        None => {
            let base = generate_family_kinds(seed, difficulty, 1, forbidden, &[kinds[0]]);
            base.tasks
                .first()
                .map(|task| task.tensor.rows)
                .ok_or_else(|| RsiError::Invalid("稠密族需要非空的基准张量形状".into()))?
        }
    };
    if d == 0 {
        return Err(RsiError::Invalid("稠密族需要非空的基准张量形状".into()));
    }
    let mut rng = Rng::new(seed | 1);
    let mut examples = Vec::with_capacity(size);
    for index in 0..size {
        let kind = kinds[index % kinds.len()];
        let mut q = vec![0.0f64; d * d];
        for column in 0..d {
            let mut v: Vec<f64> = (0..d)
                .map(|_| rng.below(2001) as f64 / 1000.0 - 1.0)
                .collect();
            for previous in 0..column {
                let dot: f64 = (0..d).map(|row| v[row] * q[row * d + previous]).sum();
                for row in 0..d {
                    v[row] -= dot * q[row * d + previous];
                }
            }
            let norm = v.iter().map(|value| value * value).sum::<f64>().sqrt();
            let denom = if norm > 1e-12 { norm } else { 1.0 };
            for row in 0..d {
                q[row * d + column] = v[row] / denom;
            }
        }
        let scale = 1.0 + f64::from(difficulty) + (index % 3) as f64 * 0.25;
        let lambdas: Vec<f64> = (0..d)
            .map(|k| scale * (1.0 + spectral_spread * k as f64))
            .collect();
        let mut data = vec![0.0f64; d * d];
        for row in 0..d {
            for column in row..d {
                let mut total = 0.0;
                for k in 0..d {
                    total += q[row * d + k] * lambdas[k] * q[column * d + k];
                }
                data[row * d + column] = total;
                data[column * d + row] = total;
            }
        }
        let truth = match kind {
            TASK_TOP_EIGEN => lambdas[0].max(lambdas[d - 1]),
            TASK_BOTTOM_EIGEN => lambdas[0].min(lambdas[d - 1]),
            TASK_MEDIAN_EIGEN => {
                let mut spectrum = lambdas.clone();
                spectrum.sort_by(f64::total_cmp);
                match median_rule {
                    MEDIAN_UPPER => spectrum[d / 2],
                    MEDIAN_LOWER => spectrum[(d - 1) / 2],
                    MEDIAN_MEAN if d % 2 == 0 => {
                        (spectrum[d / 2 - 1] + spectrum[d / 2]) / 2.0
                    }
                    MEDIAN_MEAN => spectrum[d / 2],
                    other => {
                        return Err(RsiError::Invalid(format!(
                            "未知 median_rule `{other}`"
                        )))
                    }
                }
            }
            TASK_SPECTRAL_GAP => (lambdas[d - 1] - lambdas[0]).abs(),
            TASK_TRACE => lambdas.iter().sum(),
            TASK_MEAN_ABS => {
                data.iter().map(|value| value.abs()).sum::<f64>() / (d * d) as f64
            }
            other => {
                return Err(RsiError::Invalid(format!(
                    "稠密族不支持任务种类 `{other}`"
                )))
            }
        };
        let name = format!("dense@{seed:016x}.{index:03}.{kind}.weight");
        if forbidden.contains(&name) {
            continue;
        }
        // 安慰剂注入点：轴的信号在这里第一次进入被测对象。
        let truth = inject_plants(truth, &data, plants)?;
        examples.push(Example {
            tensor: RsiTensor {
                name,
                rows: d,
                cols: d,
                data,
            },
            truth,
            id: format!("{kind}@dense@{seed:016x}.{index:03}"),
            kind: kind.into(),
        });
    }
    Ok(examples)
}

/// 二次型真值：`y = Σ A[i][j] x[i] x[j] / d²`（A 对称、条目均匀在 ±1）。
/// 输入矩阵沿用请求声明的虚构族（块结构或稠密谱），保证与 in-grammar 臂同分布。
pub(super) fn quadratic_examples(
    seed: u64,
    difficulty: u32,
    size: usize,
    width_seed: u64,
    family: &str,
    width: Option<usize>,
    spectral_spread: f64,
    median_rule: &str,
    plants: &[PlaceboPlant],
) -> Result<Vec<Example>, RsiError> {
    let base = examples_from_family(
        seed,
        difficulty,
        size,
        &BTreeSet::new(),
        &[TASK_KINDS[0]],
        family,
        width,
        spectral_spread,
        median_rule,
        plants,
    )?;
    let d = base
        .first()
        .map(|example| example.tensor.rows)
        .ok_or_else(|| RsiError::Invalid("多维基例集合为空".into()))?;
    let mut matrix_rng = Rng::new(width_seed | 1);
    let mut a = vec![0.0f64; d * d];
    for i in 0..d {
        for j in i..d {
            let value = matrix_rng.below(2001) as f64 / 1000.0 - 1.0;
            a[i * d + j] = value;
            a[j * d + i] = value;
        }
    }
    let mut out = Vec::with_capacity(base.len());
    for example in base {
        let x = &example.tensor.data;
        let mut total = 0.0;
        for i in 0..d {
            for j in 0..d {
                total += a[i * d + j] * x[i] * x[j];
            }
        }
        // 安慰剂注入点：二次型的真值也是被测对象的一部分。
        let truth = total / (d * d) as f64;
        let truth = inject_plants(truth, &example.tensor.data, plants)?;
        out.push(Example {
            tensor: example.tensor,
            truth,
            id: example.id,
            kind: "quadratic_form".into(),
        });
    }
    Ok(out)
}

/// 按请求声明的常数缩放真值：整个 arm 用同一个常数（目标函数 = 常数 × 原语函数）。
pub(super) fn apply_grid_scale(examples: &mut [Example], scale: f64) {
    for example in examples.iter_mut() {
        example.truth *= scale;
    }
}
