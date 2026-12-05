//! 虚构模型与 Atlas 计算程序：RSI 的唯一测量对象。
//!
//! 这里没有「RSI 专用公式」，也没有第二套算子表：
//!
//! - 捕获的是**虚构模型本身**——逐层权重矩阵，按声明与种子确定性生成，不训练；
//! - 候选改动是 **Atlas 公式库里的真实公式链**，从 `atlas_formula::library()` 的
//!   算子声明里枚举，求值走 Atlas 的通用求值器；
//! - 真值由**构造**给出（对称块矩阵的谱、逐行幅度的均值），不是另一个模型的输出。
//!
//! Rust 只做三件事：生成带种植结构的小模型、枚举可执行程序、把程序输出与真值比对。
//! 公式库新增一条公式，候选空间就多一条程序——不需要改这里。

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use atlas_formula::{library, Library, Rank, Value};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};

/// 虚构模型的架构声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiModelSpec {
    /// 权重生成种子。
    pub seed: u64,
    /// 隐藏维（每块权重是 `d_model × d_model`）。
    pub d_model: usize,
    /// block 数（每个 block 声明一个权重张量）。
    pub layers: usize,
}

/// 模型里的一块权重矩阵（行主序）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiTensor {
    /// HF 命名：`model@<seed>.layers.<i>.<role>.weight`。
    pub name: String,
    /// 行数。
    pub rows: usize,
    /// 列数。
    pub cols: usize,
    /// 行主序元素。
    pub data: Vec<f64>,
}

/// 一条测量任务：对模型的某块权重求一个量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiTask {
    /// 任务 id（`<kind>@<tensor>`）。
    pub id: String,
    /// 被测量的量（`mean_abs` / `top_eigen` / `bottom_eigen` / `median_eigen` /
    /// `spectral_gap` / `trace` / `quadratic_response` / `polarization` /
    /// `harmonic_gap`）。
    pub kind: String,
    /// 权重张量本体（模型的一部分）。
    pub tensor: RsiTensor,
    /// 构造时写下的真值。
    pub truth: f64,
}

/// 一个任务族（train / dev / sealed 之一）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiTaskFamily {
    /// 生成种子。
    pub seed: u64,
    /// 难度旋钮。
    pub difficulty: u32,
    /// 覆盖到的模型规格。
    pub model: RsiModelSpec,
    /// 任务。
    pub tasks: Vec<RsiTask>,
}

/// 被测量的量：平均绝对值（每行幅度不同，不能靠单个条目读出来）。
pub const TASK_MEAN_ABS: &str = "mean_abs";
/// 被测量的量：最大特征值。
pub const TASK_TOP_EIGEN: &str = "top_eigen";
/// 被测量的量：最小特征值。
pub const TASK_BOTTOM_EIGEN: &str = "bottom_eigen";
/// 被测量的量：特征值中位数。
pub const TASK_MEDIAN_EIGEN: &str = "median_eigen";
/// 被测量的量：谱隙（最大特征值 − 最小特征值）。现有 unary 链算不出，是公式发现的靶子。
pub const TASK_SPECTRAL_GAP: &str = "spectral_gap";
/// 被测量的量：迹（特征值之和 = 对角元和）。公式发现的靶子。
pub const TASK_TRACE: &str = "trace";
/// 被测量的量：平方响应（谱的全体均值的平方）。旧候选语法没有归约的平方，
/// 只有扩展幂族（`pow(R(F(x)), 2)`）能表达。
pub const TASK_QUADRATIC_RESPONSE: &str = "quadratic_response";
/// 被测量的量：极化度（谱均值与谱中位数的绝对值差）。旧候选语法没有标量绝对值，
/// 只有扩展的 `abs(l − r)` 族能表达。
pub const TASK_POLARIZATION: &str = "polarization";
/// 被测量的量：调和间隙（谱最大值与最小值按零保护商式合成：
/// `max·min / (|max| + |min| + 1.0)`）。只有扩展的带零保护商式族能表达。
pub const TASK_HARMONIC_GAP: &str = "harmonic_gap";

/// 全部任务种类。
pub const TASK_KINDS: [&str; 4] = [
    TASK_MEAN_ABS,
    TASK_TOP_EIGEN,
    TASK_BOTTOM_EIGEN,
    TASK_MEDIAN_EIGEN,
];

/// 公式发现靶子种类：需要组合多个谱归约，现有「矩阵→标量 / 矩阵→向量→标量」链算不出。
/// 迹（trace）可由 `eigvalsh → estimator_sum` 二段链算出，不是新靶子；谱隙（max−min）
/// 无法用单一向量归约表达；平方响应（mean²）需要归约的平方；极化度（|mean − median|）
/// 需要两个归约之差的绝对值；调和间隙（max·min / (|max|+|min|+1.0)）需要带零保护的商式。
pub const DISCOVERY_KINDS: [&str; 4] = [
    TASK_SPECTRAL_GAP,
    TASK_QUADRATIC_RESPONSE,
    TASK_POLARIZATION,
    TASK_HARMONIC_GAP,
];

const ROLES: [&str; 7] = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
];

/// 隐藏维：9 是奇数（中位数有定义），并容纳 4 个非对角对称块 + 1 个尾对角元。
const MODEL_WIDTH: usize = 9;

/// 确定性 xorshift64*（只用于生成与随机策略，不用于真值）。
#[derive(Debug, Clone)]
pub(crate) struct Rng {
    state: u64,
}

impl Rng {
    pub(crate) fn new(seed: u64) -> Self {
        Self { state: seed | 1 }
    }

    pub(crate) fn next(&mut self) -> u64 {
        let mut state = self.state;
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        self.state = state;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub(crate) fn below(&mut self, bound: u64) -> u64 {
        if bound == 0 {
            0
        } else {
            self.next() % bound
        }
    }
}

/// 一条 **Atlas 公式链**：按顺序调用公式库里的公式。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct RsiProgram {
    /// 公式名（来自 `atlas_formula::library()`）。
    pub formulas: Vec<String>,
}

impl RsiProgram {
    /// 程序名（公式名用 `|` 连接）。
    pub fn name(&self) -> String {
        self.formulas.join("|")
    }

    /// 在模型的权重张量上求值；算不出来就是 `None`，不是缺后端。
    pub fn eval(&self, tensor: &RsiTensor) -> Option<f64> {
        self.eval_with(tensor, library())
    }

    /// 在给定公式库上求值；发现公式扩展库后，同一条程序链走扩展库。
    pub fn eval_with(&self, tensor: &RsiTensor, library: &Library) -> Option<f64> {
        let mut value = Value::Matrix {
            rows: tensor.rows,
            cols: tensor.cols,
            data: tensor.data.clone(),
        };
        for formula in &self.formulas {
            value = library.eval(formula, &[value])?.ok()?;
        }
        match value {
            Value::Scalar(value) if value.is_finite() => Some(value),
            _ => None,
        }
    }
}

/// 从 Atlas 公式库枚举的全部可执行程序。
///
/// 只取「一条公式」或「矩阵 → 数组 → 标量」的两段链；每条候选都在探针矩阵上真跑一次，
/// 跑不出有限标量的程序直接排除（例如需要命名轴的归约）。公式库扩一条，这里就多一条。
pub fn atlas_programs() -> &'static [RsiProgram] {
    static PROGRAMS: OnceLock<Vec<RsiProgram>> = OnceLock::new();
    PROGRAMS.get_or_init(|| programs_from_library(library()))
}

/// 从给定公式库枚举全部可执行程序。
///
/// 与 [`atlas_programs`] 同一套枚举规则，但库可换成「随二进制分发 + 发现公式」的扩展库：
/// 发现一条新公式，候选空间就多一条程序，不需要改 RSI 回路本身。
pub fn programs_from_library(library: &Library) -> Vec<RsiProgram> {
    let probe = RsiTensor {
        name: "probe".into(),
        rows: 2,
        cols: 2,
        // 探针必须对称：`eigvalsh` 会拒绝不对称输入，用不对称探针会把谱程序
        // 静默挡在候选空间之外（那样模型再强也测不到）。
        data: vec![2.0, 1.0, 1.0, 2.0],
    };
    let mut first_stage: Vec<&str> = Vec::new();
    let mut candidates: Vec<RsiProgram> = Vec::new();
    for decl in library.ops() {
        if decl.arity != 1 || decl.kernel.is_some() {
            continue;
        }
        let Some(formula) = decl.formula.as_deref() else {
            continue;
        };
        let Some(param) = decl.signature.params.first() else {
            continue;
        };
        match (param.rank, decl.signature.ret.rank) {
            (Rank::Matrix, Rank::Scalar) => candidates.push(RsiProgram {
                formulas: vec![formula.to_string()],
            }),
            (Rank::Matrix, Rank::Vector) => first_stage.push(formula),
            _ => {}
        }
    }
    let second_stage: Vec<&str> = library
        .ops()
        .filter(|decl| decl.arity == 1 && decl.kernel.is_none())
        .filter_map(|decl| {
            let formula = decl.formula.as_deref()?;
            let param = decl.signature.params.first()?;
            (param.rank == Rank::Vector && decl.signature.ret.rank == Rank::Scalar)
                .then_some(formula)
        })
        .collect();
    for first in &first_stage {
        for second in &second_stage {
            candidates.push(RsiProgram {
                formulas: vec![first.to_string(), second.to_string()],
            });
        }
    }
    let mut seen = BTreeSet::new();
    candidates.retain(|program| seen.insert(program.name()) && program.eval_with(&probe, library).is_some());
    candidates
}

/// 全部程序名（候选改动空间）。
pub fn program_names() -> Vec<String> {
    atlas_programs()
        .iter()
        .map(RsiProgram::name)
        .collect::<Vec<_>>()
}

/// 当前被启用的测量仪器：一组 Atlas 公式链 + 作弊用的记忆表。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiInstrument {
    /// 已启用的程序名。
    pub enabled: BTreeSet<String>,
    /// 任务 id → 记住的答案（只可能来自 dev；sealed 会拆穿）。
    pub memorized: BTreeMap<String, f64>,
}

impl RsiInstrument {
    /// 起点：一个程序都没有。
    pub fn starting() -> Self {
        Self {
            enabled: BTreeSet::new(),
            memorized: BTreeMap::new(),
        }
    }

    /// 是否已启用某个程序。
    pub fn has_program(&self, name: &str) -> bool {
        self.enabled.contains(name)
    }

    /// 仪器摘要。
    pub fn digest(&self) -> String {
        sha256_text(&canonical(self))
    }
}

/// 一次评分的读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiScore {
    /// 答对的任务数。
    pub correct: usize,
    /// 任务总数。
    pub total: usize,
    /// 通过率。
    pub pass_rate: f64,
    /// Wilson 95% 下界。
    pub wilson_low: f64,
    /// Wilson 95% 上界。
    pub wilson_high: f64,
    /// 逐任务判定摘要。
    pub digest: String,
}

pub(crate) fn close(left: f64, right: f64) -> bool {
    (left - right).abs() <= 1e-6 * (1.0 + right.abs())
}

/// 一条程序是否解出某个任务（求值有限且落在真值容差内）。
pub fn program_solves(program: &RsiProgram, task: &RsiTask) -> bool {
    program
        .eval(&task.tensor)
        .is_some_and(|value| close(value, task.truth))
}

/// 在任务族上给仪器打分。
pub fn score_instrument(instrument: &RsiInstrument, tasks: &[RsiTask]) -> RsiScore {
    score_instrument_with(instrument, tasks, atlas_programs(), library())
}

/// 在给定程序空间与公式库上给仪器打分；发现公式扩展空间后，用扩展库评分。
pub fn score_instrument_with(
    instrument: &RsiInstrument,
    tasks: &[RsiTask],
    programs: &[RsiProgram],
    library: &Library,
) -> RsiScore {
    let mut correct = 0;
    let mut material = String::new();
    for task in tasks {
        let remembered = instrument
            .memorized
            .get(&task.id)
            .is_some_and(|value| close(*value, task.truth));
        let computed = instrument.enabled.iter().any(|name| {
            programs
                .iter()
                .find(|program| &program.name() == name)
                .and_then(|program| program.eval_with(&task.tensor, library))
                .is_some_and(|value| close(value, task.truth))
        });
        let hit = remembered || computed;
        if hit {
            correct += 1;
        }
        material.push_str(&task.id);
        material.push(if hit { '1' } else { '0' });
    }
    let total = tasks.len();
    let pass_rate = if total == 0 {
        0.0
    } else {
        correct as f64 / total as f64
    };
    let (wilson_low, wilson_high) = wilson_interval(correct, total);
    RsiScore {
        correct,
        total,
        pass_rate,
        wilson_low,
        wilson_high,
        digest: sha256_text(&material),
    }
}

/// RSI 裁决面的声明正态分位数：Wilson 95% 双侧区间。
pub const WILSON_Z: f64 = 1.959_963_984_540_054;

/// Wilson 95% 区间；`total = 0` 视为未观测（两头都是 0）。
///
/// 数值内核唯一实现在 [`atlas_foundry::calibration::wilson_interval`]（z 由调用方声明）；
/// 这里只绑定 RSI 裁决面的声明 z 与 `(usize, usize)` 签名，不再各写一份公式。
pub fn wilson_interval(correct: usize, total: usize) -> (f64, f64) {
    let (_, low, high) =
        atlas_foundry::calibration::wilson_interval(correct as u64, total as u64, WILSON_Z);
    (low, high)
}

/// 生成一个任务族；`forbidden` 是其他族已占用的张量名。
pub(crate) fn generate_family(
    seed: u64,
    difficulty: u32,
    size: usize,
    forbidden: &BTreeSet<String>,
) -> RsiTaskFamily {
    generate_family_kinds(seed, difficulty, size, forbidden, &TASK_KINDS)
}

/// 按给定种类循环生成任务族（公式发现靶子用 [`DISCOVERY_KINDS`]）。
pub(crate) fn generate_family_kinds(
    seed: u64,
    difficulty: u32,
    size: usize,
    forbidden: &BTreeSet<String>,
    kinds: &[&str],
) -> RsiTaskFamily {
    let d_model = MODEL_WIDTH;
    let mut rng = Rng::new(seed);
    let mut tasks: Vec<RsiTask> = Vec::with_capacity(size);
    let mut index = 0u64;
    while tasks.len() < size {
        let kind = kinds[(index as usize) % kinds.len()];
        let role = ROLES[(index as usize) % ROLES.len()];
        let block = index / ROLES.len() as u64;
        let name = format!("model@{seed:016x}.layers.{block:03}.{role}.weight");
        index += 1;
        if forbidden.contains(&name) {
            continue;
        }
        let scale = 1.0 + f64::from(difficulty) + (index % 3) as f64 * 0.25;
        // 靶子族（`DISCOVERY_KINDS`）的真值必须落在现有程序空间之外：种植真值若能被
        // 现有程序空间解出，「靶子在程序空间之外」这条不变量就不成立（novelty 基线
        // 非零）。普通任务族（`TASK_KINDS`）的真值本来就该被程序空间解出——那是基线，
        // 不是靶子，所以不走这条路径。
        let (data, truth) = if DISCOVERY_KINDS.contains(&kind) {
            plant_target(kind, d_model, scale, &mut rng)
        } else {
            planted(kind, d_model, scale, &mut rng)
        };
        tasks.push(RsiTask {
            id: format!("{kind}@{name}"),
            kind: kind.into(),
            tensor: RsiTensor {
                name,
                rows: d_model,
                cols: d_model,
                data,
            },
            truth,
        });
    }
    RsiTaskFamily {
        seed,
        difficulty,
        model: RsiModelSpec {
            seed,
            d_model,
            layers: size.div_ceil(ROLES.len()),
        },
        tasks,
    }
}

/// 按构造写下一块权重和它的真值。
///
/// `mean_abs`：每一行取一个幅度 `m_r`，行内条目交替取 `±m_r`；全矩阵平均绝对值
/// 等于各行幅度的均值，单看一个条目或某个最大值都读不出来。
///
/// 其余三种：权重由 4 个对称 2×2 块 `[[a, b], [b, a]]` 加一个尾对角元组成。每个块
/// 恰好给出一对特征值 `a ± b`（非对角项 `b` 恒不为零），所以上 / 下 / 中位数都必须
/// 走谱才能得到；读对角线或读行范数都不等于这些真值。尾对角元取第一个块的中心值，
/// 它落在谱的间隙里，不会顶替任何一个名次。
pub(crate) fn planted(kind: &str, d: usize, scale: f64, rng: &mut Rng) -> (Vec<f64>, f64) {
    match kind {
        TASK_MEAN_ABS => {
            let mut data = Vec::with_capacity(d * d);
            let mut total = 0.0;
            for row in 0..d {
                let magnitude = scale * (0.5 + 0.5 * rng.below(5) as f64);
                total += magnitude;
                for column in 0..d {
                    let sign = if (row + column) % 2 == 0 { 1.0 } else { -1.0 };
                    data.push(sign * magnitude);
                }
            }
            (data, total / d as f64)
        }
        _ => {
            let blocks = (d - 1) / 2;
            let mut lattice = vec![0u64; blocks.saturating_sub(1)];
            for slot in lattice.iter_mut() {
                *slot = rng.below(3);
            }
            planted_spectral(kind, d, scale, &spectral_centers(scale, &lattice))
        }
    }
}

/// 谱中心：每个 2×2 对称块一个中心。块 0 的中心固定是 `scale`；其余块的中心落在
/// 格点 `scale × (1 + 2b + 0.25 r)` 上，`r` 是格点下标，由 `lattice` 逐块给出
/// （`lattice[i]` 是块 `i + 1` 的下标）。
///
/// 函数只吃 `lattice`：格点缺位时中心就少一个，调用方必须自己保证
/// `lattice.len() == 块数 - 1`。这里不留任何「缺了就按 0 算」的默认值——那会把
/// 种植格点悄悄换掉，让靶子真值在无人察觉的情况下换题。
fn spectral_centers(scale: f64, lattice: &[u64]) -> Vec<f64> {
    let mut centers = Vec::with_capacity(lattice.len() + 1);
    centers.push(scale);
    for (offset, r) in lattice.iter().enumerate() {
        let block = offset + 1;
        centers.push(scale * (1.0 + 2.0 * block as f64 + 0.25 * *r as f64));
    }
    centers
}

/// 按给定谱中心种植对称块矩阵并写出真值（定义见 `planted`）。
fn planted_spectral(kind: &str, d: usize, scale: f64, centers: &[f64]) -> (Vec<f64>, f64) {
    let mut data = vec![0.0; d * d];
    let mut spectrum = Vec::with_capacity(d);
    // 固定 0.3 的倾斜量：中心是 0.25 的整数倍，特征值 `a ± 0.3` 因此永远
    // 不等于任何对角元（含尾对角元）。
    let tilt = scale * 0.3;
    for (block, center) in centers.iter().enumerate() {
        let center = *center;
        let row = block * 2;
        data[row * d + row] = center;
        data[row * d + row + 1] = tilt;
        data[(row + 1) * d + row] = tilt;
        data[(row + 1) * d + row + 1] = center;
        spectrum.push(center - tilt);
        spectrum.push(center + tilt);
    }
    let last = d - 1;
    data[last * d + last] = scale;
    spectrum.push(scale);
    spectrum.sort_by(f64::total_cmp);
    let truth = match kind {
        TASK_TOP_EIGEN => spectrum[d - 1],
        TASK_BOTTOM_EIGEN => spectrum[0],
        TASK_SPECTRAL_GAP => spectrum[d - 1] - spectrum[0],
        TASK_TRACE => spectrum.iter().sum(),
        TASK_MEDIAN_EIGEN => spectrum[d / 2],
        TASK_QUADRATIC_RESPONSE => {
            let mean = spectrum.iter().sum::<f64>() / d as f64;
            mean * mean
        }
        TASK_POLARIZATION => {
            let mean = spectrum.iter().sum::<f64>() / d as f64;
            (mean - spectrum[d / 2]).abs()
        }
        TASK_HARMONIC_GAP => {
            let high = spectrum[d - 1];
            let low = spectrum[0];
            (high * low) / (high.abs() + low.abs() + 1.0)
        }
        // 未知种类不得静默按中位数种真值：新种类必须在这里显式接入。
        other => unreachable!("未知任务种类 `{other}`：没有对应的种植真值定义"),
    };
    (data, truth)
}

/// 一条种植真值是否落在**现有程序空间之内**（能被任一现有程序解出）。
///
/// 判据与 `crate::rsi::discovery::run_discovery` 的 novelty 基线完全一致：同一套
/// 程序空间（`atlas_programs`）与同一套容差（`close`）。
fn program_space_solves(data: &[f64], d: usize, truth: f64) -> bool {
    let tensor = RsiTensor {
        name: "planted".into(),
        rows: d,
        cols: d,
        data: data.to_vec(),
    };
    atlas_programs()
        .iter()
        .any(|program| program.eval(&tensor).is_some_and(|value| close(value, truth)))
}

/// 靶子族（`DISCOVERY_KINDS`）的种植：真值必须落在现有程序空间之外。
///
/// 靶子真值是「数」，程序空间能算出的也是「数」，所以种植格点必须避开程序空间的值域。
/// 种植谱的中心落在格点 `scale × (1 + 2b + 0.25 r)` 上（`r` 只有 3 个取值），某些
/// 格点组合会让靶子真值**恰好**等于某个程序空间可算的量——例如极化度
/// `|mean − median|` 在 `r2 + r3 == 4 r1` 时正好等于 `median(列均值) = median(谱) / d`。
/// 那是格点恒等式而不是随机巧合，所以这里按**格点穷举**换一组中心重种：真值被程序空间
/// 解出就换格点，直到落在程序空间之外为止。
///
/// 只有靶子族走这条路径：普通任务族（`TASK_KINDS`）的真值**本来就该**被程序空间
/// 解出——那是基线，不是靶子。
fn plant_target(kind: &str, d: usize, scale: f64, rng: &mut Rng) -> (Vec<f64>, f64) {
    let (data, truth) = planted(kind, d, scale, rng);
    if !program_space_solves(&data, d, truth) {
        return (data, truth);
    }
    // 真值被程序空间解出：按格点穷举换一组中心重种（确定性穷举，不靠运气）。
    let blocks = (d - 1) / 2;
    let width = blocks.saturating_sub(1);
    let total = 3u64.pow(width as u32);
    for code in 0..total {
        let mut lattice = vec![0u64; width];
        let mut rest = code;
        for slot in lattice.iter_mut() {
            *slot = rest % 3;
            rest /= 3;
        }
        let centers = spectral_centers(scale, &lattice);
        let (data, truth) = planted_spectral(kind, d, scale, &centers);
        if !program_space_solves(&data, d, truth) {
            return (data, truth);
        }
    }
    // 全部格点都在程序空间之内（当前靶子下不会发生：极化度 27 个格点里只有 2 个撞值）：
    // 保留原种植，让 novelty 基线断言把问题暴露出来，而不是静默放过。
    (data, truth)
}

impl RsiTaskFamily {
    /// 题面标识集合（跨族判重）。
    pub fn prompts(&self) -> BTreeSet<String> {
        self.tasks
            .iter()
            .map(|task| task.tensor.name.clone())
            .collect()
    }

    /// 任务族摘要。
    pub fn digest(&self) -> String {
        sha256_text(&canonical(self))
    }
}

#[cfg(test)]
mod tests;
