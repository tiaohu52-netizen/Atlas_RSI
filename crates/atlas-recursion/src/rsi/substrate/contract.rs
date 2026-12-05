use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::placebo::PlaceboPlant;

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
    /// 虚构模型的难度旋钮（透传 [`generate_family_kinds`](crate::rsi::tasks::generate_family_kinds)）。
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
    /// 种植的安慰剂轴（构造期声明的注入点与权重）；空 = 没有安慰剂种植。
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub placebo_plants: Vec<PlaceboPlant>,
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
            placebo_plants: Vec::new(),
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
