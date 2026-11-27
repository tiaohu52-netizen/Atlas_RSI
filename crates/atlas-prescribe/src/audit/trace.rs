//! `atlas.traj_trace/1` —— 训练侧只读轨迹测量的**输入契约**。
//!
//! 该产物由训练运行时在既有 eval 节奏上逐 step 写出，只记录测量，不做判定：
//! 每个 step 保存留出章上的逐位置 top-1 命中位、逐位置 NLL、逐位置熵，
//! 以及按章聚合的 NLL/命中率。判定逻辑全部在 Rust 审计侧。
//!
//! 轨迹读数必须与 `atlas.ideal_traj/1` 同口径：留出章按 probe 的目标位置
//! （每章去掉首个 token）顺序排列。测量侧在 `t=0` 先与 probe 基线对齐，
//! 不一致就拒绝写 trace，避免训练结束后才发现切分错位。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 轨迹测量的 schema 标识。
pub const SCHEMA_TRAJ_TRACE: &str = "atlas.traj_trace/1";

/// 轨迹产物的元信息。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceMeta {
    /// 创建时间（ISO 8601）。
    pub created_at: String,
    /// 构造方式；训练侧测量固定为 `training_trace`。
    pub construction: String,
    /// Atlas 版本。
    pub atlas_version: String,
}

/// 轨迹与参照产物的绑定。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceBindings {
    /// 模型标识。
    pub model_id: String,
    /// t=0 权重指纹；必须与 probe/ideal 的基座一致。
    pub weight_hash: String,
    /// 语料标识。
    pub corpus_id: String,
    /// token 流文件字节的 sha256。
    pub stream_sha256: String,
    /// 测量所用 probe 文件字节的 sha256；审计据此锁定切分与基线。
    pub probe_sha256: String,
    /// 训练章数。
    pub train_chapters: usize,
    /// 留出章数。
    pub holdout_chapters: usize,
    /// 目标位置数（每章去掉首个 token）。
    pub n_positions: u64,
    /// 词表大小。
    pub vocab_size: usize,
}

/// 训练运行的描述（只作记录，不参与判定）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceRun {
    /// 训练方法/算子：`delta_lora` / `lora` / `qlora` / `ngram` 等。
    pub method: String,
    /// 计划训练步数。
    pub steps: u64,
    /// eval 间隔步数。
    pub eval_every: u64,
    /// 随机种子。
    pub seed: u64,
    /// LoRA/适配器秩；无秩方法为 null。
    pub rank: Option<u32>,
    /// 学习率；无梯度方法为 null。
    pub lr: Option<f64>,
    /// 训练侧记录的最优 step（如果运行时做了回滚选择）。
    pub best_step: Option<u64>,
    /// 备注。
    pub note: String,
}

/// 单章聚合读数。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceChapter {
    /// 该章目标 token 的平均 NLL。
    pub nll: f64,
    /// 该章目标 token 的 top-1 命中率。
    pub hit: f64,
    /// 该章目标 token 数。
    pub n_tokens: u64,
}

/// 一个 eval step 的完整测量。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TraceStep {
    /// 训练步数；`t=0` 表示训练前。
    pub step: u64,
    /// 按章宏平均的 NLL，与 probe 基线同口径。
    pub nll: f64,
    /// 按章宏平均的 top-1 命中率。
    pub hit: f64,
    /// 逐章读数。
    pub per_chapter: Vec<TraceChapter>,
    /// 逐位置命中位，长度 = `n_positions`，按留出章顺序拼接。
    pub hit_bits: String,
    /// 逐 k 的累积集合命中位（`k=1..=K`）；缺测为 null，第 1 档必须等于 `hit_bits`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hit_bits_at_k: Option<Vec<String>>,
    /// 逐位置预测熵（bits），长度 = `n_positions`。
    pub entropy_bits: Vec<f64>,
    /// 逐位置观测 token 的 NLL，长度 = `n_positions`。
    pub nll_per_position: Vec<f64>,
    /// 训练损失；`t=0` 或未记录时为 null。
    pub train_loss: Option<f64>,
}

/// 完整轨迹测量产物。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TrajectoryTrace {
    /// schema 标识。
    pub schema: String,
    /// 元信息。
    pub meta: TraceMeta,
    /// 绑定。
    pub bindings: TraceBindings,
    /// 运行描述。
    pub run: TraceRun,
    /// 按 step 升序排列的测量。
    pub steps: Vec<TraceStep>,
}

/// 轨迹内容摘要；忽略 `meta.created_at`，使同一测量跨写盘可复算。
pub fn content_digest(trace: &TrajectoryTrace) -> String {
    let mut normalized = trace.clone();
    normalized.meta.created_at.clear();
    let bytes = serde_json::to_vec(&normalized).expect("TrajectoryTrace 必须可序列化");
    format!("sha256:{}", hex::encode(Sha256::digest(&bytes)))
}

/// 自洽校验：结构、计数与逐位置/逐章聚合必须一致。
///
/// 这是审计前的硬门：任何一条不满足都拒绝进入判定，不用默认值补齐。
pub fn validate(trace: &TrajectoryTrace) -> Result<(), String> {
    if trace.schema != SCHEMA_TRAJ_TRACE {
        return Err(format!(
            "traj_trace.schema 应为 {SCHEMA_TRAJ_TRACE}，实际 {}",
            trace.schema
        ));
    }
    if trace.meta.construction != "training_trace" {
        return Err(format!(
            "traj_trace.meta.construction 应为 training_trace，实际 {}",
            trace.meta.construction
        ));
    }
    if trace.bindings.model_id.is_empty() {
        return Err("traj_trace.bindings.model_id 为空".to_string());
    }
    if trace.bindings.weight_hash.is_empty() {
        return Err("traj_trace.bindings.weight_hash 为空".to_string());
    }
    if trace.bindings.corpus_id.is_empty() {
        return Err("traj_trace.bindings.corpus_id 为空".to_string());
    }
    if trace.bindings.stream_sha256.is_empty() {
        return Err("traj_trace.bindings.stream_sha256 为空".to_string());
    }
    if trace.bindings.probe_sha256.is_empty() {
        return Err("traj_trace.bindings.probe_sha256 为空".to_string());
    }
    if trace.bindings.holdout_chapters == 0 || trace.bindings.n_positions == 0 {
        return Err("traj_trace.bindings 的留出章数/目标位置数必须为正".to_string());
    }
    if trace.bindings.vocab_size == 0 {
        return Err("traj_trace.bindings.vocab_size 必须为正".to_string());
    }
    if trace.run.method.is_empty() {
        return Err("traj_trace.run.method 为空".to_string());
    }
    if trace.run.eval_every == 0 {
        return Err("traj_trace.run.eval_every 必须为正".to_string());
    }
    if trace.steps.is_empty() {
        return Err("traj_trace.steps 为空".to_string());
    }
    if trace.steps[0].step != 0 {
        return Err("traj_trace 的第一个 step 必须是 0（训练前基线）".to_string());
    }
    let mut previous = None;
    for (index, step) in trace.steps.iter().enumerate() {
        if let Some(prev) = previous {
            if step.step <= prev {
                return Err(format!(
                    "traj_trace.steps[{index}].step 必须严格递增：{} <= {prev}",
                    step.step
                ));
            }
            if step.step % trace.run.eval_every != 0 {
                return Err(format!(
                    "traj_trace.steps[{index}].step={} 不是 eval_every={} 的整数倍",
                    step.step, trace.run.eval_every
                ));
            }
        }
        previous = Some(step.step);
        validate_step(trace, index, step)?;
    }
    if let Some(last) = trace.steps.last() {
        if last.step > trace.run.steps {
            return Err(format!(
                "traj_trace 最后 step {} 超过 run.steps {}",
                last.step, trace.run.steps
            ));
        }
    }
    Ok(())
}

fn validate_step(trace: &TrajectoryTrace, index: usize, step: &TraceStep) -> Result<(), String> {
    let label = format!("traj_trace.steps[{index}] (step {})", step.step);
    if !step.nll.is_finite() || step.nll < 0.0 {
        return Err(format!("{label}.nll 非法：{}", step.nll));
    }
    if !step.hit.is_finite() || !(0.0..=1.0).contains(&step.hit) {
        return Err(format!("{label}.hit 非法：{}", step.hit));
    }
    if step.per_chapter.len() != trace.bindings.holdout_chapters {
        return Err(format!(
            "{label}.per_chapter 长度 {} != holdout_chapters {}",
            step.per_chapter.len(),
            trace.bindings.holdout_chapters
        ));
    }
    let mut total_tokens = 0u64;
    for (chapter_index, chapter) in step.per_chapter.iter().enumerate() {
        if !chapter.nll.is_finite() || chapter.nll < 0.0 {
            return Err(format!("{label}.per_chapter[{chapter_index}].nll 非法"));
        }
        if !chapter.hit.is_finite() || !(0.0..=1.0).contains(&chapter.hit) {
            return Err(format!("{label}.per_chapter[{chapter_index}].hit 非法"));
        }
        total_tokens += chapter.n_tokens;
    }
    if total_tokens != trace.bindings.n_positions {
        return Err(format!(
            "{label}.per_chapter n_tokens 合计 {total_tokens} != n_positions {}",
            trace.bindings.n_positions
        ));
    }
    let expected = trace.bindings.n_positions as usize;
    if step.hit_bits.len() != expected {
        return Err(format!(
            "{label}.hit_bits 长度 {} != n_positions {expected}",
            step.hit_bits.len()
        ));
    }
    if !step
        .hit_bits
        .bytes()
        .all(|byte| byte == b'0' || byte == b'1')
    {
        return Err(format!("{label}.hit_bits 含非 0/1 字节"));
    }
    if let Some(rows) = &step.hit_bits_at_k {
        if rows.len() < 2 {
            return Err(format!(
                "{label}.hit_bits_at_k 有 {} 档；至少要 k=1 与 k=2",
                rows.len()
            ));
        }
        if rows[0] != step.hit_bits {
            return Err(format!("{label}.hit_bits_at_k[0] 必须等于 hit_bits"));
        }
        for (ki, bits) in rows.iter().enumerate() {
            if bits.len() != expected {
                return Err(format!(
                    "{label}.hit_bits_at_k 第 {} 档长度 {} != n_positions {expected}",
                    ki + 1,
                    bits.len()
                ));
            }
            if !bits.bytes().all(|byte| byte == b'0' || byte == b'1') {
                return Err(format!(
                    "{label}.hit_bits_at_k 第 {} 档含非 0/1 字节",
                    ki + 1
                ));
            }
            if ki > 0 {
                let prev = &rows[ki - 1];
                if let Some(pos) = prev
                    .bytes()
                    .zip(bits.bytes())
                    .position(|(p, c)| p == b'1' && c != b'1')
                {
                    return Err(format!(
                        "{label}.hit_bits_at_k 第 {pos} 位在 k={} 由命中退化为未命中",
                        ki + 1
                    ));
                }
            }
        }
    }
    if step.entropy_bits.len() != expected {
        return Err(format!(
            "{label}.entropy_bits 长度 {} != n_positions {expected}",
            step.entropy_bits.len()
        ));
    }
    if step.nll_per_position.len() != expected {
        return Err(format!(
            "{label}.nll_per_position 长度 {} != n_positions {expected}",
            step.nll_per_position.len()
        ));
    }
    if step
        .entropy_bits
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(format!("{label}.entropy_bits 含非法值"));
    }
    if step
        .nll_per_position
        .iter()
        .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(format!("{label}.nll_per_position 含非法值"));
    }
    let chapter_hit = macro_by_chapter(step.per_chapter.iter().map(|chapter| chapter.hit));
    if (chapter_hit - step.hit).abs() > 1e-6 {
        return Err(format!(
            "{label}.hit={} 与逐章宏平均 {chapter_hit} 不一致",
            step.hit
        ));
    }
    let chapter_nll = macro_by_chapter(step.per_chapter.iter().map(|chapter| chapter.nll));
    if (chapter_nll - step.nll).abs() > 1e-6 {
        return Err(format!(
            "{label}.nll={} 与逐章宏平均 {chapter_nll} 不一致",
            step.nll
        ));
    }
    let bits = step.hit_bits.as_bytes();
    let mut offset = 0usize;
    for (chapter_index, chapter) in step.per_chapter.iter().enumerate() {
        let end = offset + chapter.n_tokens as usize;
        let Some(slice) = bits.get(offset..end) else {
            return Err(format!("{label}.hit_bits 无法覆盖第 {chapter_index} 章"));
        };
        let ones = slice.iter().filter(|byte| **byte == b'1').count();
        let hit = ones as f64 / slice.len() as f64;
        if (hit - chapter.hit).abs() > 1e-6 {
            return Err(format!(
                "{label}.per_chapter[{chapter_index}].hit={} 与命中位 {hit} 不一致",
                chapter.hit
            ));
        }
        offset = end;
    }
    if offset != bits.len() {
        return Err(format!("{label}.hit_bits 有未归属的尾部位置"));
    }
    Ok(())
}

fn macro_by_chapter(values: impl Iterator<Item = f64>) -> f64 {
    let values: Vec<f64> = values.collect();
    if values.is_empty() {
        0.0
    } else {
        values.iter().sum::<f64>() / values.len() as f64
    }
}
