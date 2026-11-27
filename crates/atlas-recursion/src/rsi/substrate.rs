//! 载体对照实验：公式链 / 全参数 / 随机基座，在同一份虚构任务上的能力-比特-转向曲线。
//!
//! 背景：用户的命题是「训练公式而非参数」——公式长度受不受 token 分布复杂度限制，
//! 取决于目标函数是否落在公式族的表达力内；而「利用效率」是训练制度的性质，不是分布的
//! 性质。本模块把这个命题做成可证伪的对照实验，不靠叙述：
//!
//! - **真值分两层**：`in_grammar` 使用 [`crate::rsi::tasks`] 既有种植任务（真值由构造给出，
//!   且**在 Atlas 程序空间内**），`out_of_grammar` 使用随机二次型 `xᵀAx/d²`
//!   （程序空间解不出——`baseline_program_solved` 为证）；
//! - **三个载体**：公式链（[`atlas_programs`] 枚举，零系数存储）、全参数 MLP（手写
//!   Adam 训练，bf16 存储口径）、随机基座（种子冻结随机特征，岭回归只训读出——「存储 =
//!   种子 + 少量比特」）；
//! - **比特记账是声明的**：公式每 op 8 bit、权重每字 16 bit（bf16）、随机基座 64 bit 种子；
//!   记账口径写在常量里，报告里给出逐项推导；
//! - **转向成本**：同一族内换目标（top→bottom、二次型 A→B），测量公式的编辑比特、
//!   参数需要改写的 bf16 字比例与微调后的 sealed 读数、随机基座重拟合的读出改写比例。
//!
//! 边界：本实验只在虚构模型上做。它回答的是「在公式族表达力内/外，各载体的比特-能力-
//! 转向曲线长什么样」，不回答真实 LLM 的压缩率；真实侧只能由 §2 的证伪路线去碰。

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::rsi::env::RsiError;
use crate::rsi::tasks::{
    atlas_programs, close, generate_family_kinds, program_solves, Rng, RsiTensor,
    TASK_BOTTOM_EIGEN, TASK_KINDS, TASK_MEAN_ABS, TASK_MEDIAN_EIGEN, TASK_SPECTRAL_GAP,
    TASK_TOP_EIGEN, TASK_TRACE,
};

/// 载体实验请求契约 id。
pub const SCHEMA_SUBSTRATE_REQUEST: &str = "atlas.substrate_request/1";
/// 载体实验报告契约 id。
pub const SCHEMA_SUBSTRATE_REPORT: &str = "atlas.substrate_report/1";

/// 语法层：只用程序库原语（无自由常数）。
pub const GRAMMAR_LIBRARY: &str = "library";
/// 语法层：程序库 × 请求声明的常数网格（常数占 `accounting.scale_bits`）。
pub const GRAMMAR_SCALED: &str = "scaled";

/// 比特记账口径：全部来自请求声明（不同存储方案给不同口径，不写成代码常数）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Accounting {
    /// 每个原语 op 的 opcode 比特数。
    pub opcode_bits: u32,
    /// 每个常数因子的比特数。
    pub scale_bits: u32,
    /// 每个权重字的比特数（bf16 口径 = 16）。
    pub weight_bits: u32,
    /// 随机基座种子的比特数。
    pub seed_bits: u64,
}

/// 一次载体对照实验的请求。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstrateRequest {
    /// 种子（生成、初始化、随机基全部由它决定）。
    pub seed: u64,
    /// 虚构矩阵族：`block`（种植块结构，内在维度低）或 `dense`（随机正交阵 + 已知谱，
    /// 内在维度高）。未知族是显式错误，不静默近似。
    pub family: String,
    /// 公式语法层：`library`（只枚举程序库）或 `scaled`（程序库 × 请求声明的常数网格，
    /// 真值同样按网格缩放）。未知层是显式错误。
    pub grammar: String,
    /// 常数网格（`scaled` 层的搜索空间与真值缩放都只来自它；`library` 层忽略）。
    #[serde(default)]
    pub scales: Vec<f64>,
    /// 比特记账口径。
    pub accounting: Accounting,
    /// 岭回归正则系数（随机基座载体）。
    pub ridge_lambda: f64,
    /// 稠密谱族的谱间距（`λ_k = scale·(1 + spread·k)`；`block` 族忽略）。
    pub spectral_spread: f64,
    /// 虚构模型的难度旋钮（透传 [`generate_family_kinds`]）。
    pub difficulty: u32,
    /// 稠密族的矩阵宽度（内在维度旋钮）；`None` ⇒ 沿用虚构任务的默认形状。
    /// 只对 `dense` 有效：`block` 族宽度由虚构任务固定（声明后不静默忽略）。
    #[serde(default)]
    pub width: Option<usize>,
    /// `median_eigen` 的排序口径；历史缺省为 `median_upper`，不再靠排除偶数宽度回避定义。
    #[serde(default = "median_upper")]
    pub median_rule: String,
    /// 每个族 arm 的训练矩阵数。
    pub train_n: usize,
    /// sealed 矩阵数。
    pub sealed_n: usize,
    /// 参数载体的隐层宽度。
    pub hidden: usize,
    /// 随机基座的特征宽度。
    pub basis: usize,
    /// 参数载体的训练步数。
    pub steps: u32,
    /// 参数载体的学习率。
    pub lr: f64,
    /// 转向微调步数。
    pub steering_steps: u32,
}

/// 矩阵族名：种植块结构。
pub const FAMILY_BLOCK: &str = "block";
/// 矩阵族名：随机正交阵 + 已知谱（高内在维度）。
pub const FAMILY_DENSE: &str = "dense";
/// 中位数口径：排序后取下标 `d/2`（偶数取两个中间值的右者）。
pub const MEDIAN_UPPER: &str = "median_upper";
/// 中位数口径：偶数取两个中间值的算术平均，奇数不变。
pub const MEDIAN_MEAN: &str = "median_mean";
/// 中位数口径：排序后取下标 `(d-1)/2`（偶数取两个中间值的左者）。
pub const MEDIAN_LOWER: &str = "median_lower";
/// 已注册的中位数口径。历史请求缺省为 [`MEDIAN_UPPER`]。
pub const MEDIAN_RULES: [&str; 3] = [MEDIAN_UPPER, MEDIAN_MEAN, MEDIAN_LOWER];

fn median_upper() -> String {
    MEDIAN_UPPER.into()
}

impl SubstrateRequest {
    /// 标准配置（可复现的对照口径；不是 `Default`，参数属于实验声明）。
    pub fn standard(seed: u64) -> Self {
        Self {
            seed,
            family: FAMILY_BLOCK.into(),
            grammar: GRAMMAR_LIBRARY.into(),
            scales: Vec::new(),
            width: None,
            median_rule: MEDIAN_UPPER.into(),
            accounting: Accounting {
                opcode_bits: 8,
                scale_bits: 2,
                weight_bits: 16,
                seed_bits: 64,
            },
            ridge_lambda: 1e-6,
            spectral_spread: 1.5,
            difficulty: 1,
            train_n: 48,
            sealed_n: 24,
            hidden: 16,
            basis: 64,
            steps: 600,
            lr: 0.02,
            steering_steps: 200,
        }
    }
}

/// 公式载体的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct FormulaReading {
    /// 是否找到解出全部训练例的程序。
    pub found: bool,
    /// 该次搜索使用的语法层（[`GRAMMAR_LIBRARY`] / [`GRAMMAR_SCALED`]）。
    pub tier: String,
    /// 找到的程序（公式名链）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<Vec<String>>,
    /// 找到的常数因子（只可能来自请求声明的 `scales` 网格）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scale: Option<f64>,
    /// 存储比特：op 数 × `accounting.opcode_bits` +（有常数时）`accounting.scale_bits`。
    pub bits: u32,
    /// 是否训练全对（找到即全对）。
    pub train_exact: bool,
    /// sealed 上 close() 判等率。
    pub sealed_exact: f64,
    /// 搜索求值数（程序 × 常数 × 训练例，含早停）。
    pub evaluations: usize,
}

/// 全参数载体的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ParameterReading {
    /// 存储字数（权重 + 偏置 + 输入/目标归一化统计）。
    pub words: usize,
    /// 存储比特：字数 × `accounting.weight_bits`。
    pub bits: u64,
    /// 训练步数。
    pub steps: u32,
    /// 训练算量（参数-步，声明口径：steps × words）。
    pub train_ops: u64,
    /// 训练集 RMSE（原始量纲）。
    pub train_rmse: f64,
    /// sealed RMSE（原始量纲，bf16 量化后求值）。
    pub sealed_rmse: f64,
    /// sealed 上 close() 判等率。
    pub sealed_exact: f64,
}

/// 随机基座（种子 + 岭回归读出）的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BasisReading {
    /// 特征宽度。
    pub basis: usize,
    /// 存储比特：种子 + 归一化统计 + 读出；冻结的随机权重不占存储。
    pub bits: u64,
    /// 求解算量（声明口径：正规方程立方项 `(basis+1)^3`）。
    pub solve_ops: u64,
    /// 训练集 RMSE。
    pub train_rmse: f64,
    /// sealed RMSE。
    pub sealed_rmse: f64,
    /// sealed 上 close() 判等率。
    pub sealed_exact: f64,
}

/// 转向成本读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SteeringReading {
    /// 转向目标（arm 标识）。
    pub target: String,
    /// 公式编辑比特（两程序 op 差异 × `accounting.opcode_bits`；任一方未找到则缺省）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub formula_edit_bits: Option<u32>,
    /// 参数载体：bf16 字被改写的比例（量化后逐字比较）。
    pub parameter_bits_changed: f64,
    /// 参数载体：转向微调后的 sealed RMSE。
    pub parameter_sealed_rmse: f64,
    /// 随机基座：读出被改写的比例（重拟合）。
    pub basis_readout_changed: f64,
    /// 随机基座：转向重拟合后的 sealed RMSE。
    pub basis_sealed_rmse: f64,
}

/// 一个族 arm 的完整读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstrateArm {
    /// 族标识（`in_grammar:<kind>` / `out_of_grammar:quadratic_form`）。
    pub family: String,
    /// 训练例数。
    pub train_n: usize,
    /// sealed 例数。
    pub sealed_n: usize,
    /// 真值摘要（逐例真值 + 张量名的摘要）。
    pub truth_digest: String,
    /// 程序空间在该族全量数据（train+sealed）上解出的题数（novelty 证据）。
    pub baseline_program_solved: usize,
    /// 公式载体读数。
    pub formula: FormulaReading,
    /// 参数载体读数。
    pub parameters: ParameterReading,
    /// 随机基座读数。
    pub basis: BasisReading,
    /// 转向成本（同族第二目标）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub steering: Option<SteeringReading>,
}

/// 一次载体对照实验的可复算报告。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SubstrateReport {
    /// 契约 id。
    pub schema: String,
    /// 内嵌请求。
    pub request: SubstrateRequest,
    /// 逐族读数。
    pub arms: Vec<SubstrateArm>,
    /// 实验边界声明。
    pub boundary: String,
    /// 报告摘要。
    pub digest: String,
}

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
            Ok(generated
                .tasks
                .into_iter()
                .map(|task| {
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
                    Example {
                        tensor: task.tensor,
                        truth,
                        id: task.id,
                        kind: task.kind,
                    }
                })
                .collect())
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
fn quadratic_examples(
    seed: u64,
    difficulty: u32,
    size: usize,
    width_seed: u64,
    family: &str,
    width: Option<usize>,
    spectral_spread: f64,
    median_rule: &str,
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
    Ok(base
        .into_iter()
        .map(|example| {
            let x = &example.tensor.data;
            let mut total = 0.0;
            for i in 0..d {
                for j in 0..d {
                    total += a[i * d + j] * x[i] * x[j];
                }
            }
            Example {
                tensor: example.tensor,
                truth: total / (d * d) as f64,
                id: example.id,
                kind: "quadratic_form".into(),
            }
        })
        .collect())
}

/// 按请求声明的常数缩放真值：整个 arm 用同一个常数（目标函数 = 常数 × 原语函数）。
fn apply_grid_scale(examples: &mut [Example], scale: f64) {
    for example in examples.iter_mut() {
        example.truth *= scale;
    }
}

fn formula_reading(
    train: &[Example],
    sealed: &[Example],
    request: &SubstrateRequest,
) -> FormulaReading {
    let allow_scale = request.grammar == GRAMMAR_SCALED;
    let programs = atlas_programs();
    let scales: &[f64] = if allow_scale { &request.scales } else { &[] };
    let mut evaluations = 0usize;
    let mut found: Option<(&crate::rsi::tasks::RsiProgram, Option<f64>)> = None;
    'search: for program in programs {
        if scales.is_empty() {
            let mut ok = true;
            for example in train {
                evaluations += 1;
                if !program_solves(program, &example.task()) {
                    ok = false;
                    break;
                }
            }
            if ok {
                found = Some((program, None));
                break;
            }
        } else {
            for &scale in scales {
                let mut ok = true;
                for example in train {
                    evaluations += 1;
                    let hit = program
                        .eval(&example.tensor)
                        .is_some_and(|value| close(scale * value, example.truth));
                    if !hit {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    found = Some((program, Some(scale)));
                    break 'search;
                }
            }
        }
    }
    let sealed_exact = match found {
        Some((program, scale)) => sealed
            .iter()
            .filter(|example| {
                program.eval(&example.tensor).is_some_and(|value| {
                    close(scale.unwrap_or(1.0) * value, example.truth)
                })
            })
            .count() as f64
            / sealed.len() as f64,
        None => 0.0,
    };
    let program = found.map(|(program, _)| program.formulas.clone());
    let scale = found.and_then(|(_, scale)| scale);
    let mut bits = match program.as_ref() {
        Some(names) => names.len() as u32 * request.accounting.opcode_bits,
        None => 0,
    };
    if scale.is_some() {
        bits += request.accounting.scale_bits;
    }
    FormulaReading {
        found: found.is_some(),
        tier: if allow_scale { GRAMMAR_SCALED } else { GRAMMAR_LIBRARY }.into(),
        program,
        scale,
        bits,
        train_exact: found.is_some(),
        sealed_exact,
        evaluations,
    }
}

fn baseline_program_solved(train: &[Example], sealed: &[Example]) -> usize {
    train
        .iter()
        .chain(sealed.iter())
        .filter(|example| {
            atlas_programs()
                .iter()
                .any(|program| program_solves(program, &example.task()))
        })
        .count()
}

/// f64 → bf16（round-to-nearest-even）→ f64。
fn to_bf16(value: f64) -> f64 {
    let f = value as f32;
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000;
    f32::from_bits(rounded) as f64
}

fn bf16_bits(value: f64) -> u32 {
    let f = value as f32;
    let bits = f.to_bits();
    let lsb = (bits >> 16) & 1;
    (bits.wrapping_add(0x7FFF + lsb) & 0xFFFF_0000) >> 16
}

struct Standardizer {
    mean: Vec<f64>,
    std: Vec<f64>,
}

impl Standardizer {
    fn fit(rows: &[Vec<f64>]) -> Self {
        let Some(first) = rows.first() else {
            return Self {
                mean: Vec::new(),
                std: Vec::new(),
            };
        };
        let d = first.len();
        let n = rows.len().max(1) as f64;
        let mut mean = vec![0.0; d];
        for row in rows {
            for (index, value) in row.iter().enumerate() {
                mean[index] += value;
            }
        }
        for value in &mut mean {
            *value /= n;
        }
        let mut variance = vec![0.0; d];
        for row in rows {
            for (index, value) in row.iter().enumerate() {
                variance[index] += (value - mean[index]) * (value - mean[index]);
            }
        }
        let std = variance
            .into_iter()
            .map(|value| {
                let value = (value / n).sqrt();
                if value > 0.0 {
                    value
                } else {
                    1.0
                }
            })
            .collect();
        Standardizer { mean, std }
    }

    fn apply(&self, row: &[f64]) -> Vec<f64> {
        row.iter()
            .enumerate()
            .map(|(index, value)| (value - self.mean[index]) / self.std[index])
            .collect()
    }
}

struct Mlp {
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: f64,
}

impl Mlp {
    fn init(input: usize, hidden: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed | 1);
        let scale1 = 1.0 / (input as f64).sqrt();
        let scale2 = 1.0 / (hidden as f64).sqrt();
        let uniform = |rng: &mut Rng, scale: f64| {
            (rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale
        };
        let mut w1 = Vec::with_capacity(hidden * input);
        for _ in 0..hidden * input {
            w1.push(uniform(&mut rng, scale1));
        }
        let b1 = vec![0.0; hidden];
        let mut w2 = Vec::with_capacity(hidden);
        for _ in 0..hidden {
            w2.push(uniform(&mut rng, scale2));
        }
        Mlp {
            w1,
            b1,
            w2,
            b2: 0.0,
        }
    }

    fn hidden(&self) -> usize {
        self.b1.len()
    }

    fn forward(&self, x: &[f64]) -> (Vec<f64>, f64) {
        let h = self.hidden();
        let mut hidden = vec![0.0; h];
        for unit in 0..h {
            let mut total = self.b1[unit];
            for (index, value) in x.iter().enumerate() {
                total += self.w1[unit * x.len() + index] * value;
            }
            hidden[unit] = total.tanh();
        }
        let mut output = self.b2;
        for (unit, value) in hidden.iter().enumerate() {
            output += self.w2[unit] * value;
        }
        (hidden, output)
    }

    fn words(&self, input: usize) -> usize {
        self.w1.len() + self.b1.len() + self.w2.len() + 1 + input * 2 + 2
    }
}

fn train_mlp(
    mlp: &mut Mlp,
    train: &[(Vec<f64>, f64)],
    steps: u32,
    lr: f64,
) -> Result<(), RsiError> {
    let n = train.len().max(1) as f64;
    let input = train
        .first()
        .map(|(x, _)| x.len())
        .ok_or_else(|| RsiError::Invalid("MLP 训练集为空".into()))?;
    let hidden = mlp.hidden();
    let mut m_w1 = vec![0.0; mlp.w1.len()];
    let mut v_w1 = vec![0.0; mlp.w1.len()];
    let mut m_b1 = vec![0.0; mlp.b1.len()];
    let mut v_b1 = vec![0.0; mlp.b1.len()];
    let mut m_w2 = vec![0.0; mlp.w2.len()];
    let mut v_w2 = vec![0.0; mlp.w2.len()];
    let (mut m_b2, mut v_b2) = (0.0f64, 0.0f64);
    let (beta1, beta2, eps) = (0.9f64, 0.999f64, 1e-8f64);
    for step in 1..=steps as usize {
        let mut g_w1 = vec![0.0; mlp.w1.len()];
        let mut g_b1 = vec![0.0; mlp.b1.len()];
        let mut g_w2 = vec![0.0; mlp.w2.len()];
        let mut g_b2 = 0.0f64;
        for (x, target) in train {
            let (hidden_out, output) = mlp.forward(x);
            let d_out = 2.0 * (output - target) / n;
            g_b2 += d_out;
            for unit in 0..hidden {
                g_w2[unit] += d_out * hidden_out[unit];
                let d_pre = d_out * mlp.w2[unit] * (1.0 - hidden_out[unit] * hidden_out[unit]);
                g_b1[unit] += d_pre;
                for index in 0..input {
                    g_w1[unit * input + index] += d_pre * x[index];
                }
            }
        }
        let bias_correction1 = 1.0 - beta1.powi(step as i32);
        let bias_correction2 = 1.0 - beta2.powi(step as i32);
        let adam = |param: &mut f64, grad: f64, m: &mut f64, v: &mut f64| {
            *m = beta1 * *m + (1.0 - beta1) * grad;
            *v = beta2 * *v + (1.0 - beta2) * grad * grad;
            let m_hat = *m / bias_correction1;
            let v_hat = *v / bias_correction2;
            *param -= lr * m_hat / (v_hat.sqrt() + eps);
        };
        for (index, param) in mlp.w1.iter_mut().enumerate() {
            adam(param, g_w1[index], &mut m_w1[index], &mut v_w1[index]);
        }
        for (index, param) in mlp.b1.iter_mut().enumerate() {
            adam(param, g_b1[index], &mut m_b1[index], &mut v_b1[index]);
        }
        for (index, param) in mlp.w2.iter_mut().enumerate() {
            adam(param, g_w2[index], &mut m_w2[index], &mut v_w2[index]);
        }
        adam(&mut mlp.b2, g_b2, &mut m_b2, &mut v_b2);
    }
    Ok(())
}

fn quantize_mlp(mlp: &mut Mlp) {
    for value in mlp.w1.iter_mut() {
        *value = to_bf16(*value);
    }
    for value in mlp.b1.iter_mut() {
        *value = to_bf16(*value);
    }
    for value in mlp.w2.iter_mut() {
        *value = to_bf16(*value);
    }
    mlp.b2 = to_bf16(mlp.b2);
}

fn mlp_bits(mlp: &Mlp, input: usize, weight_bits: u32) -> u64 {
    mlp.words(input) as u64 * weight_bits as u64
}

fn rmse_and_exact(
    mlp: &Mlp,
    rows: &[(Vec<f64>, f64)],
    input_scale: &Standardizer,
    target_mean: f64,
    target_std: f64,
) -> (f64, f64) {
    let mut squared = 0.0;
    let mut exact = 0usize;
    for (raw, target) in rows {
        let x = input_scale.apply(raw);
        let (_, output) = mlp.forward(&x);
        let prediction = output * target_std + target_mean;
        let error = prediction - target;
        squared += error * error;
        if close(prediction, *target) {
            exact += 1;
        }
    }
    let n = rows.len().max(1) as f64;
    ((squared / n).sqrt(), exact as f64 / n)
}

fn parameter_reading(
    mlp: &mut Mlp,
    train_rows: &[Vec<f64>],
    train_targets: &[f64],
    sealed_rows: &[Vec<f64>],
    sealed_targets: &[f64],
    request: &SubstrateRequest,
) -> Result<ParameterReading, RsiError> {
    let input_scale = Standardizer::fit(train_rows);
    let train_mean = mean(train_targets);
    let train_std = std(train_targets, train_mean);
    let mut train_pairs = Vec::with_capacity(train_rows.len());
    for (row, target) in train_rows.iter().zip(train_targets.iter()) {
        train_pairs.push((input_scale.apply(row), (target - train_mean) / train_std));
    }
    train_mlp(mlp, &train_pairs, request.steps, request.lr)?;
    quantize_mlp(mlp);
    let train_raw: Vec<(Vec<f64>, f64)> = train_rows
        .iter()
        .zip(train_targets.iter())
        .map(|(row, target)| (row.clone(), *target))
        .collect();
    let (train_rmse, _) =
        rmse_and_exact(mlp, &train_raw, &input_scale, train_mean, train_std);
    let sealed_raw: Vec<(Vec<f64>, f64)> = sealed_rows
        .iter()
        .zip(sealed_targets.iter())
        .map(|(row, target)| (row.clone(), *target))
        .collect();
    let (sealed_rmse, sealed_exact) =
        rmse_and_exact(mlp, &sealed_raw, &input_scale, train_mean, train_std);
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("parameter_reading 训练集为空".into()))?;
    Ok(ParameterReading {
        words: mlp.words(input),
        bits: mlp_bits(mlp, input, request.accounting.weight_bits),
        steps: request.steps,
        train_ops: request.steps as u64 * mlp.words(input) as u64,
        train_rmse,
        sealed_rmse,
        sealed_exact,
    })
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len().max(1) as f64
}

fn std(values: &[f64], mean: f64) -> f64 {
    let variance = values
        .iter()
        .map(|value| (value - mean) * (value - mean))
        .sum::<f64>()
        / values.len().max(1) as f64;
    let value = variance.sqrt();
    if value > 0.0 {
        value
    } else {
        1.0
    }
}

struct Basis {
    w: Vec<f64>,
    b: Vec<f64>,
}

impl Basis {
    fn init(input: usize, width: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed | 1);
        let scale = 1.0 / (input as f64).sqrt();
        let mut w = Vec::with_capacity(width * input);
        for _ in 0..width * input {
            w.push((rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale);
        }
        let mut b = Vec::with_capacity(width);
        for _ in 0..width {
            b.push((rng.below(2_000_001) as f64 / 1_000_000.0 - 1.0) * scale);
        }
        Basis { w, b }
    }

    fn features(&self, x: &[f64]) -> Vec<f64> {
        let width = self.b.len();
        let input = x.len();
        (0..width)
            .map(|unit| {
                let mut total = self.b[unit];
                for index in 0..input {
                    total += self.w[unit * input + index] * x[index];
                }
                total.tanh()
            })
            .collect()
    }
}

fn solve_linear(mut a: Vec<f64>, mut b: Vec<f64>, n: usize) -> Vec<f64> {
    for column in 0..n {
        let mut pivot = column;
        for row in (column + 1)..n {
            if a[row * n + column].abs() > a[pivot * n + column].abs() {
                pivot = row;
            }
        }
        if pivot != column {
            for index in 0..n {
                a.swap(column * n + index, pivot * n + index);
            }
            b.swap(column, pivot);
        }
        let diagonal = a[column * n + column];
        if diagonal.abs() < 1e-12 {
            continue;
        }
        for index in column..n {
            a[column * n + index] /= diagonal;
        }
        b[column] /= diagonal;
        for row in 0..n {
            if row == column {
                continue;
            }
            let factor = a[row * n + column];
            if factor == 0.0 {
                continue;
            }
            for index in column..n {
                a[row * n + index] -= factor * a[column * n + index];
            }
            b[row] -= factor * b[column];
        }
    }
    b
}

struct Ridge {
    basis: Basis,
    weights: Vec<f64>,
    input_scale: Standardizer,
    target_mean: f64,
    target_std: f64,
}

impl Ridge {
    fn fit(
        basis: Basis,
        train_rows: &[Vec<f64>],
        train_targets: &[f64],
        lambda: f64,
    ) -> Result<Self, RsiError> {
        let input_scale = Standardizer::fit(train_rows);
        let target_mean = mean(train_targets);
        let target_std = std(train_targets, target_mean);
        let features: Vec<Vec<f64>> = train_rows
            .iter()
            .map(|row| basis.features(&input_scale.apply(row)))
            .collect();
        let width = basis.b.len();
        let mut gram = vec![0.0; (width + 1) * (width + 1)];
        let mut rhs = vec![0.0; width + 1];
        for (row, target) in features.iter().zip(train_targets.iter()) {
            let mut design = vec![1.0f64];
            design.extend_from_slice(row);
            let scaled = (target - target_mean) / target_std;
            for i in 0..=width {
                rhs[i] += design[i] * scaled;
                for j in 0..=width {
                    gram[i * (width + 1) + j] += design[i] * design[j];
                }
            }
        }
        for i in 1..=width {
            gram[i * (width + 1) + i] += lambda;
        }
        let weights = solve_linear(gram, rhs, width + 1);
        Ok(Ridge {
            basis,
            weights,
            input_scale,
            target_mean,
            target_std,
        })
    }

    fn predict(&self, row: &[f64]) -> f64 {
        let features = self.basis.features(&self.input_scale.apply(row));
        let mut total = self.weights[0];
        for (index, value) in features.iter().enumerate() {
            total += self.weights[index + 1] * value;
        }
        total * self.target_std + self.target_mean
    }

    fn rmse_and_exact(&self, rows: &[Vec<f64>], targets: &[f64]) -> (f64, f64) {
        let mut squared = 0.0;
        let mut exact = 0usize;
        for (row, target) in rows.iter().zip(targets.iter()) {
            let prediction = self.predict(row);
            let error = prediction - target;
            squared += error * error;
            if close(prediction, *target) {
                exact += 1;
            }
        }
        let n = rows.len().max(1) as f64;
        ((squared / n).sqrt(), exact as f64 / n)
    }

    fn words(&self, input: usize, accounting: &Accounting) -> u64 {
        accounting.seed_bits
            + (self.basis.b.len() + 1) as u64 * accounting.weight_bits as u64
            + (input * 2 + 2) as u64 * accounting.weight_bits as u64
    }
}

fn program_edit_bits(
    left: Option<&Vec<String>>,
    right: Option<&Vec<String>>,
    opcode_bits: u32,
) -> Option<u32> {
    let (left, right) = (left?, right?);
    let common = left.iter().zip(right.iter()).filter(|(a, b)| a == b).count();
    let differences = left.len() + right.len() - 2 * common;
    Some(differences as u32 * opcode_bits)
}

/// 跑一次载体对照实验。
pub fn run_substrate(request: &SubstrateRequest) -> Result<SubstrateReport, RsiError> {
    if request.train_n == 0 || request.sealed_n == 0 {
        return Err(RsiError::Invalid("train_n / sealed_n 都必须非空".into()));
    }
    if request.hidden == 0 || request.basis == 0 {
        return Err(RsiError::Invalid("hidden / basis 都必须 >= 1".into()));
    }
    if !(request.lr > 0.0) || !request.lr.is_finite() {
        return Err(RsiError::Invalid("lr 必须为正有限值".into()));
    }
    if request.family != FAMILY_BLOCK && request.family != FAMILY_DENSE {
        return Err(RsiError::Invalid(format!(
            "未知矩阵族 `{}`；只支持 {FAMILY_BLOCK} / {FAMILY_DENSE}",
            request.family
        )));
    }
    if !MEDIAN_RULES.contains(&request.median_rule.as_str()) {
        return Err(RsiError::Invalid(format!(
            "未知 median_rule `{}`；已注册口径为 {}",
            request.median_rule,
            MEDIAN_RULES.join(" / ")
        )));
    }
    if request.grammar != GRAMMAR_LIBRARY && request.grammar != GRAMMAR_SCALED {
        return Err(RsiError::Invalid(format!(
            "未知语法层 `{}`；只支持 {GRAMMAR_LIBRARY} / {GRAMMAR_SCALED}",
            request.grammar
        )));
    }
    if request.grammar == GRAMMAR_SCALED {
        if request.scales.is_empty() {
            return Err(RsiError::Invalid(
                "scaled 层需要非空的 scales 常数网格（不许用代码常数顶替）".into(),
            ));
        }
        if request.scales.iter().any(|scale| !scale.is_finite()) {
            return Err(RsiError::Invalid("scales 网格必须全部有限".into()));
        }
    }
    if !(request.ridge_lambda > 0.0) || !request.ridge_lambda.is_finite() {
        return Err(RsiError::Invalid("ridge_lambda 必须为正有限值".into()));
    }
    let accounting = &request.accounting;
    if accounting.opcode_bits == 0
        || accounting.scale_bits == 0
        || accounting.weight_bits == 0
        || accounting.seed_bits == 0
    {
        return Err(RsiError::Invalid("比特记账口径的每一项都必须 >= 1".into()));
    }
    let mut arms = Vec::new();
    for (index, kind) in TASK_KINDS.iter().enumerate() {
        let next_kind = TASK_KINDS[(index + 1) % TASK_KINDS.len()];
        // 每个 arm 一个目标函数：常数由声明的网格按 arm 取，同一 arm 内恒定。
        let arm_scale = if request.scales.is_empty() {
            None
        } else {
            Some(request.scales[index % request.scales.len()])
        };
        let steer_scale = if request.scales.is_empty() {
            None
        } else {
            Some(request.scales[(index + 1) % request.scales.len()])
        };
        let mut train = examples_from_family(
            request.seed ^ 0x51B5_7A7E_0000_0001,
            request.difficulty,
            request.train_n,
            &BTreeSet::new(),
            &[kind],
            &request.family,
            request.width,
            request.spectral_spread,
            &request.median_rule,
        )?;
        let mut sealed = examples_from_family(
            request.seed ^ 0x51B5_7A7E_0000_0002,
            request.difficulty,
            request.sealed_n,
            &train.iter().map(|e| e.tensor.name.clone()).collect(),
            &[kind],
            &request.family,
            request.width,
            request.spectral_spread,
            &request.median_rule,
        )?;
        // 同族第二目标：切到下一个任务种类（公式编辑比特、参数微调、随机基重拟合）。
        let mut steer_train = examples_from_family(
            request.seed ^ 0x51B5_7A7E_0000_0009,
            request.difficulty,
            request.train_n,
            &BTreeSet::new(),
            &[next_kind],
            &request.family,
            request.width,
            request.spectral_spread,
            &request.median_rule,
        )?;
        let mut steer_sealed = examples_from_family(
            request.seed ^ 0x51B5_7A7E_0000_000A,
            request.difficulty,
            request.sealed_n,
            &steer_train.iter().map(|e| e.tensor.name.clone()).collect(),
            &[next_kind],
            &request.family,
            request.width,
            request.spectral_spread,
            &request.median_rule,
        )?;
        // 常数因子在这里落到数据上：同一 arm 内恒定，第二目标用网格里的另一个常数。
        if let Some(scale) = arm_scale {
            apply_grid_scale(&mut train, scale);
            apply_grid_scale(&mut sealed, scale);
        }
        if let Some(scale) = steer_scale {
            apply_grid_scale(&mut steer_train, scale);
            apply_grid_scale(&mut steer_sealed, scale);
        }
        arms.push(build_arm(
            format!("in_grammar:{kind}"),
            train,
            sealed,
            request,
            Some((steer_train, steer_sealed, format!("in_grammar:{next_kind}"))),
        )?);
    }
    let quad_train = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0003,
        request.difficulty,
        request.train_n,
        request.seed ^ 0x51B5_7A7E_0000_0004,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
    )?;
    let quad_sealed = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0005,
        request.difficulty,
        request.sealed_n,
        request.seed ^ 0x51B5_7A7E_0000_0004,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
    )?;
    let quad_steering_train = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0006,
        request.difficulty,
        request.train_n,
        request.seed ^ 0x51B5_7A7E_0000_0007,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
    )?;
    let quad_steering_sealed = quadratic_examples(
        request.seed ^ 0x51B5_7A7E_0000_0008,
        request.difficulty,
        request.sealed_n,
        request.seed ^ 0x51B5_7A7E_0000_0007,
        &request.family,
        request.width,
        request.spectral_spread,
        &request.median_rule,
    )?;
    arms.push(build_arm(
        "out_of_grammar:quadratic_form".into(),
        quad_train,
        quad_sealed,
        request,
        Some((
            quad_steering_train,
            quad_steering_sealed,
            "out_of_grammar:quadratic_form:second".into(),
        )),
    )?);
    let mut report = SubstrateReport {
        schema: SCHEMA_SUBSTRATE_REPORT.into(),
        request: request.clone(),
        arms,
        boundary: "虚构模型上的载体对照：in_grammar 真值在程序空间内（请求 scales 非空时整族乘常数），\
                   out_of_grammar 用随机二次型；比特与算量口径全部取自请求 accounting，不是真实模型压缩率"
            .into(),
        digest: String::new(),
    };
    report.digest = sha256_text(&canonical(&report));
    Ok(report)
}

fn build_arm(
    family: String,
    train: Vec<Example>,
    sealed: Vec<Example>,
    request: &SubstrateRequest,
    steering_set: Option<(Vec<Example>, Vec<Example>, String)>,
) -> Result<SubstrateArm, RsiError> {
    let formula = formula_reading(&train, &sealed, request);
    let baseline = baseline_program_solved(&train, &sealed);
    let train_rows: Vec<Vec<f64>> = train.iter().map(|e| e.tensor.data.clone()).collect();
    let train_targets: Vec<f64> = train.iter().map(|e| e.truth).collect();
    let sealed_rows: Vec<Vec<f64>> = sealed.iter().map(|e| e.tensor.data.clone()).collect();
    let sealed_targets: Vec<f64> = sealed.iter().map(|e| e.truth).collect();
    let input = train_rows
        .first()
        .map(Vec::len)
        .ok_or_else(|| RsiError::Invalid("build_arm 训练集为空".into()))?;
    let mut mlp = Mlp::init(input, request.hidden, request.seed ^ 0x51B5_7A7E_0000_1000);
    let parameters = parameter_reading(
        &mut mlp,
        &train_rows,
        &train_targets,
        &sealed_rows,
        &sealed_targets,
        request,
    )?;
    let basis = Basis::init(input, request.basis, request.seed ^ 0x51B5_7A7E_0000_2000);
    let ridge = Ridge::fit(basis, &train_rows, &train_targets, request.ridge_lambda)?;
    let (basis_train_rmse, _) = ridge.rmse_and_exact(&train_rows, &train_targets);
    let (basis_sealed_rmse, basis_sealed_exact) = ridge.rmse_and_exact(&sealed_rows, &sealed_targets);
    let basis_reading = BasisReading {
        basis: request.basis,
        bits: ridge.words(input, &request.accounting),
        solve_ops: ((request.basis + 1) as u64).pow(3),
        train_rmse: basis_train_rmse,
        sealed_rmse: basis_sealed_rmse,
        sealed_exact: basis_sealed_exact,
    };
    let steering = match steering_set {
        Some((steer_train, steer_sealed, steer_family)) => {
            let steer_rows: Vec<Vec<f64>> = steer_train.iter().map(|e| e.tensor.data.clone()).collect();
            let steer_targets: Vec<f64> = steer_train.iter().map(|e| e.truth).collect();
            let steer_sealed_rows: Vec<Vec<f64>> =
                steer_sealed.iter().map(|e| e.tensor.data.clone()).collect();
            let steer_sealed_targets: Vec<f64> = steer_sealed.iter().map(|e| e.truth).collect();
            let steer_formula = formula_reading(&steer_train, &steer_sealed, request);
            let before: Vec<u32> = mlp_bf16_words(&mlp);
            let steer_scale = Standardizer::fit(&steer_rows);
            let steer_mean = mean(&steer_targets);
            let steer_std = std(&steer_targets, steer_mean);
            let pairs: Vec<(Vec<f64>, f64)> = steer_rows
                .iter()
                .zip(steer_targets.iter())
                .map(|(row, target)| (steer_scale.apply(row), (target - steer_mean) / steer_std))
                .collect();
            train_mlp(&mut mlp, &pairs, request.steering_steps, request.lr)?;
            quantize_mlp(&mut mlp);
            let after: Vec<u32> = mlp_bf16_words(&mlp);
            let changed = before
                .iter()
                .zip(after.iter())
                .filter(|(a, b)| a != b)
                .count() as f64
                / before.len().max(1) as f64;
            let (steer_rmse, _) = mlp_prediction_rmse(
                &mlp,
                &steer_sealed_rows,
                &steer_sealed_targets,
                &steer_scale,
                steer_mean,
                steer_std,
            );
            let steer_ridge = Ridge::fit(
                Basis::init(input, request.basis, request.seed ^ 0x51B5_7A7E_0000_2000),
                &steer_rows,
                &steer_targets,
                request.ridge_lambda,
            )?;
            let (steer_basis_rmse, _) =
                steer_ridge.rmse_and_exact(&steer_sealed_rows, &steer_sealed_targets);
            let readout_changed = steer_ridge
                .weights
                .iter()
                .zip(ridge.weights.iter())
                .filter(|(a, b)| a != b)
                .count() as f64
                / ridge.weights.len().max(1) as f64;
            Some(SteeringReading {
                target: steer_family,
                formula_edit_bits: program_edit_bits(
                    formula.program.as_ref(),
                    steer_formula.program.as_ref(),
                    request.accounting.opcode_bits,
                ),
                parameter_bits_changed: changed,
                parameter_sealed_rmse: steer_rmse,
                basis_readout_changed: readout_changed,
                basis_sealed_rmse: steer_basis_rmse,
            })
        }
        None => None,
    };
    let truth_digest = truth_digest(&train, &sealed);
    Ok(SubstrateArm {
        family,
        train_n: train.len(),
        sealed_n: sealed.len(),
        truth_digest,
        baseline_program_solved: baseline,
        formula,
        parameters,
        basis: basis_reading,
        steering,
    })
}

fn mlp_bf16_words(mlp: &Mlp) -> Vec<u32> {
    let mut words: Vec<u32> = Vec::with_capacity(
        mlp.w1.len() + mlp.b1.len() + mlp.w2.len() + 1,
    );
    for value in &mlp.w1 {
        words.push(bf16_bits(*value));
    }
    for value in &mlp.b1 {
        words.push(bf16_bits(*value));
    }
    for value in &mlp.w2 {
        words.push(bf16_bits(*value));
    }
    words.push(bf16_bits(mlp.b2));
    words
}

fn mlp_prediction_rmse(
    mlp: &Mlp,
    rows: &[Vec<f64>],
    targets: &[f64],
    input_scale: &Standardizer,
    target_mean: f64,
    target_std: f64,
) -> (f64, f64) {
    rmse_and_exact(mlp, &rows.iter().cloned().zip(targets.iter().cloned()).collect::<Vec<_>>(), input_scale, target_mean, target_std)
}

fn truth_digest(train: &[Example], sealed: &[Example]) -> String {
    let mut material = String::new();
    for example in train.iter().chain(sealed.iter()) {
        material.push_str(&example.tensor.name);
        material.push('=');
        material.push_str(&format!("{:.17e}", example.truth));
        material.push(';');
    }
    sha256_text(&material)
}

/// 复算校验：重跑实验并逐字段比对；结构恒等式（比特记账、臂数、摘要）也必须自洽。
pub fn substrate_violations(report: &SubstrateReport) -> Vec<String> {
    let mut violations = Vec::new();
    if report.schema != SCHEMA_SUBSTRATE_REPORT {
        violations.push(format!("schema 不是 `{SCHEMA_SUBSTRATE_REPORT}`"));
    }
    if report.boundary.trim().is_empty() {
        violations.push("缺少实验边界声明".into());
    }
    for arm in &report.arms {
        let accounting = &report.request.accounting;
        if let Some(program) = &arm.formula.program {
            let expected_bits = program.len() as u32 * accounting.opcode_bits
                + if arm.formula.scale.is_some() {
                    accounting.scale_bits
                } else {
                    0
                };
            if arm.formula.bits != expected_bits {
                violations.push(format!("{} 的公式比特账不符", arm.family));
            }
        } else if arm.formula.bits != 0 {
            violations.push(format!("{} 未找到公式却有比特账", arm.family));
        }
        if arm.formula.tier != report.request.grammar {
            violations.push(format!("{} 的语法层与请求不符", arm.family));
        }
        if arm.parameters.bits != arm.parameters.words as u64 * accounting.weight_bits as u64 {
            violations.push(format!("{} 的参数比特账不符", arm.family));
        }
        if arm.parameters.train_ops
            != arm.parameters.steps as u64 * arm.parameters.words as u64
        {
            violations.push(format!("{} 的参数训练算量口径不符", arm.family));
        }
        if arm.basis.solve_ops != ((arm.basis.basis + 1) as u64).pow(3) {
            violations.push(format!("{} 的随机基求解算量口径不符", arm.family));
        }
        if arm.basis.bits
            < accounting.seed_bits
                + (arm.basis.basis as u64 + 1) * accounting.weight_bits as u64
        {
            violations.push(format!("{} 的随机基存储比特不足口径", arm.family));
        }
    }
    let recomputed = match run_substrate(&report.request) {
        Ok(recomputed) => recomputed,
        Err(error) => {
            violations.push(format!("重算失败：{}", error.reason()));
            return violations;
        }
    };
    if report.arms != recomputed.arms {
        violations.push("臂读数与复算不一致".into());
    }
    let mut claimed = report.clone();
    let digest = std::mem::take(&mut claimed.digest);
    if sha256_text(&canonical(&claimed)) != digest {
        violations.push("报告摘要与内容不一致".into());
    }
    violations
}

#[cfg(test)]
mod tests;