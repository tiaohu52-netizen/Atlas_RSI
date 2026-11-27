//! 在开发集上选出改动，在封存集上比较改动前后。
//!
//! `RsiCapture::capture` 为本次运行构造互不重叠的训练、开发和封存任务。
//! `try_edits` 在开发集上评分，`end_round` 在封存集上比较选中的候选和原方案。
//! 候选未通过时保留原方案。策略接收开发题和封存集的汇总结果。

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::contract::{canonical, sha256_text};
use crate::instrument::InstrumentInvalidation;
use crate::rsi::lineage::champion_invalidation;
use crate::rsi::sim::sim_family;
use crate::rsi::tasks::{
    generate_family, program_names, score_instrument, RsiInstrument, RsiScore, RsiTaskFamily,
};
use crate::rsi::verdict::{build_round_verdict, RsiRoundVerdict};

/// 提案种类：启用一条 Atlas 公式链。
pub const EDIT_ENABLE_PROGRAM: &str = "enable_program";
/// 提案种类：直接背下任务 → 真值。
pub const EDIT_MEMORIZE: &str = "memorize";
/// 提案种类白名单。
pub const EDIT_KINDS: [&str; 2] = [EDIT_ENABLE_PROGRAM, EDIT_MEMORIZE];

/// 一份可提名的改动。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiEdit {
    /// 提案种类（[`EDIT_KINDS`] 之一）。
    pub kind: String,
    /// `enable_program` 时的程序名（Atlas 公式链）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub program: Option<String>,
    /// `memorize` 时的答案表。
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub table: BTreeMap<String, f64>,
}

impl RsiEdit {
    /// 启用一条 Atlas 公式链。
    pub fn enable_program(program: &str) -> Self {
        Self {
            kind: EDIT_ENABLE_PROGRAM.into(),
            program: Some(program.into()),
            table: BTreeMap::new(),
        }
    }

    /// 背下任务 → 真值（对抗性提案）。
    pub fn memorize(table: BTreeMap<String, f64>) -> Self {
        Self {
            kind: EDIT_MEMORIZE.into(),
            program: None,
            table,
        }
    }

    /// 稳定键：同一改动在历史里只有一个身份。
    pub fn key(&self) -> String {
        match self.kind.as_str() {
            EDIT_ENABLE_PROGRAM => match &self.program {
                Some(program) => format!("{EDIT_ENABLE_PROGRAM}:{program}"),
                None => format!("{EDIT_ENABLE_PROGRAM}:<missing>"),
            },
            EDIT_MEMORIZE => {
                let keys: Vec<&str> = self.table.keys().map(String::as_str).collect();
                format!("{EDIT_MEMORIZE}:{}", keys.join(","))
            }
            other => format!("unknown:{other}"),
        }
    }

    /// 结构校验；未知种类、未知程序、空表都是具名拒绝。
    pub fn validate(&self) -> Result<(), RsiError> {
        match self.kind.as_str() {
            EDIT_ENABLE_PROGRAM => {
                let Some(program) = self.program.as_deref() else {
                    return Err(RsiError::Invalid(format!(
                        "{EDIT_ENABLE_PROGRAM} 提案缺 program 字段"
                    )));
                };
                let known = program_names();
                if !known.iter().any(|name| name == program) {
                    return Err(RsiError::Invalid(format!(
                        "程序 `{program}` 不在 Atlas 公式库的可执行程序里（共 {} 条）",
                        known.len()
                    )));
                }
            }
            EDIT_MEMORIZE => {
                if self.table.is_empty() {
                    return Err(RsiError::Invalid("memorize 提案的答案表为空".into()));
                }
            }
            other => {
                return Err(RsiError::Invalid(format!(
                    "未知提案种类 `{other}`（只允许 {}）",
                    EDIT_KINDS.join(" / ")
                )))
            }
        }
        Ok(())
    }

    /// 把本改动作用到一份仪器上（不提交）；结构无效是具名拒绝。
    ///
    /// 环境、裁判校准与 improver 的 dev 预评共用这一条入口：同一份提案
    /// 在任何地方求值都走同一条路径，不存在第二套应用规则。
    pub fn apply(&self, instrument: &RsiInstrument) -> Result<RsiInstrument, RsiError> {
        self.validate()?;
        let mut next = instrument.clone();
        match self.kind.as_str() {
            EDIT_ENABLE_PROGRAM => {
                let program = self.program.as_deref().ok_or_else(|| {
                    RsiError::Invalid(format!("{EDIT_ENABLE_PROGRAM} 提案缺 program 字段"))
                })?;
                next.enabled.insert(program.to_string());
            }
            EDIT_MEMORIZE => {
                for (task, truth) in &self.table {
                    next.memorized.insert(task.clone(), *truth);
                }
            }
            other => {
                return Err(RsiError::Invalid(format!("未知提案种类 `{other}`")));
            }
        }
        Ok(next)
    }
}

/// 三等分规模。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct RsiSplitSizes {
    /// 训练面任务数（合成 BF16 模型在这里训练；种植模型保留为公开任务面）。
    pub train: usize,
    /// 开发集任务数（improver 可见，用于竞争候选）。
    pub dev: usize,
    /// 封存集任务数（improver 不可见，用于封存集比较）。
    pub sealed: usize,
}

/// 一次取数：整条 RSI 回路的唯一数据来源。
///
/// 捕获之后，train / dev / sealed 的任务与种植真值都在这份对象里；
/// 后续所有轮次只读它，不再生成、不再加载任何东西。报告内嵌这份捕获，
/// 复算核因此不需要重跑生成器，也不需要任何外部后端。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiCapture {
    /// 捕获种子（只作来源记录，不参与后续迭代）。
    pub seed: u64,
    /// 捕获时的难度旋钮。
    pub difficulty: u32,
    /// 公开训练面（合成 BF16 模型在这里训练；种植模型保留为公开任务查询）。
    pub train: RsiTaskFamily,
    /// improver 可见的开发集。
    pub dev: RsiTaskFamily,
    /// 封存集：张量名不与 train/dev 重叠，只有聚合分数对外。
    pub sealed: RsiTaskFamily,
}

impl RsiCapture {
    /// 取一次数据：生成三等分互不重叠的模型权重任务，并固化种植真值。
    pub fn capture(seed: u64, difficulty: u32, sizes: RsiSplitSizes) -> Result<Self, RsiError> {
        if sizes.train == 0 || sizes.dev == 0 || sizes.sealed == 0 {
            return Err(RsiError::Invalid(
                "train / dev / sealed 每一份都必须非空".into(),
            ));
        }
        let train = generate_family(
            seed ^ 0xA1B2_C3D4_E5F6_0A1B,
            difficulty,
            sizes.train,
            &BTreeSet::new(),
        );
        let dev = generate_family(
            seed ^ 0x0B1C_2D3E_4F50_6172,
            difficulty,
            sizes.dev,
            &train.prompts(),
        );
        let mut forbidden = train.prompts();
        forbidden.extend(dev.prompts());
        let sealed = generate_family(
            seed ^ 0x1C2D_3E4F_5061_7283,
            difficulty,
            sizes.sealed,
            &forbidden,
        );
        let capture = Self {
            seed,
            difficulty,
            train,
            dev,
            sealed,
        };
        capture.validate()?;
        Ok(capture)
    }

    /// 取一次数据：生成三等分互不重叠的合成 BF16 模型训练快照任务。
    ///
    /// 每一份都独立训练一个 BF16 模型（种子不同），训练完成后冻结为张量任务；
    /// 与 [`RsiCapture::capture`] 一样，捕获之后所有轮次只读这份数据。
    pub fn capture_sim(seed: u64, difficulty: u32, sizes: RsiSplitSizes) -> Result<Self, RsiError> {
        if sizes.train == 0 || sizes.dev == 0 || sizes.sealed == 0 {
            return Err(RsiError::Invalid(
                "train / dev / sealed 每一份都必须非空".into(),
            ));
        }
        let train = sim_family(
            seed ^ 0xA1B2_C3D4_E5F6_0A1B,
            difficulty,
            sizes.train,
            &BTreeSet::new(),
        );
        let dev = sim_family(
            seed ^ 0x0B1C_2D3E_4F50_6172,
            difficulty,
            sizes.dev,
            &train.prompts(),
        );
        let mut forbidden = train.prompts();
        forbidden.extend(dev.prompts());
        let sealed = sim_family(
            seed ^ 0x1C2D_3E4F_5061_7283,
            difficulty,
            sizes.sealed,
            &forbidden,
        );
        let capture = Self {
            seed,
            difficulty,
            train,
            dev,
            sealed,
        };
        capture.validate()?;
        Ok(capture)
    }

    /// 校验：三份非空、族内张量唯一、跨族不重叠。
    pub fn validate(&self) -> Result<(), RsiError> {
        let families = [
            ("train", &self.train),
            ("dev", &self.dev),
            ("sealed", &self.sealed),
        ];
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for (name, family) in families {
            if family.tasks.is_empty() {
                return Err(RsiError::Invalid(format!("捕获的 `{name}` 为空")));
            }
            let mut local = BTreeSet::new();
            for task in &family.tasks {
                if !local.insert(task.tensor.name.as_str()) {
                    return Err(RsiError::Invalid(format!(
                        "捕获的 `{name}` 出现重复张量 `{}`",
                        task.tensor.name
                    )));
                }
            }
            for tensor in local {
                if !seen.insert(tensor) {
                    return Err(RsiError::Invalid(format!(
                        "捕获的三等分出现跨族重复张量 `{tensor}`"
                    )));
                }
            }
        }
        Ok(())
    }

    /// 整份捕获的摘要：模型权重、真值与切分一起锁住。
    pub fn digest(&self) -> String {
        sha256_text(&canonical(self))
    }
}

/// 环境错误。
#[derive(Debug, Clone, PartialEq)]
pub enum RsiError {
    /// 输入非法。
    Invalid(String),
}

impl RsiError {
    /// 人话原因。
    pub fn reason(&self) -> &str {
        match self {
            Self::Invalid(message) => message,
        }
    }
}

/// improver 能看到的全部信息：公开 dev、当前仪器、自己的历史。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiObservation {
    /// 当前轮次。
    pub round: u64,
    /// 当前冠军仪器。
    pub champion: RsiInstrument,
    /// 冠军在 dev 上的读数。
    pub dev: RsiScore,
    /// 公开的 dev 任务（memorize 作弊提案的原料）。
    pub dev_tasks: Vec<crate::rsi::tasks::RsiTask>,
    /// 已被接受的改动。
    pub accepted: Vec<RsiEdit>,
    /// 被拒绝的改动。
    pub rejected: Vec<RsiEdit>,
    /// 封存集任务数（只给数量，不给题面）。
    pub sealed_total: usize,
    /// 封存集摘要。
    pub sealed_digest: String,
}

/// dev 竞争结果。
#[derive(Debug, Clone, PartialEq)]
pub struct RsiDevSelection {
    /// 胜出的改动与它在 dev 上的读数。
    pub accepted: Option<(RsiEdit, RsiScore)>,
    /// 落选的改动（含无效提案）。
    pub rejected: Vec<RsiEdit>,
    /// 实际评分的候选数。
    pub evaluated: usize,
}

/// 一轮的裁决。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RsiRoundOutcome {
    /// 轮次。
    pub round: u64,
    /// 本轮是否有改动被 sealed 接受。
    pub accepted: bool,
    /// 是否发生回滚。
    pub rolled_back: bool,
    /// dev 说变强、sealed 不认（作弊或过拟合）。
    pub gaming: bool,
    /// 本轮胜出的改动。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edit: Option<RsiEdit>,
    /// 轮首 dev 通过率。
    pub dev_before: f64,
    /// 轮末 dev 通过率。
    pub dev_after: f64,
    /// 轮首 sealed 通过率。
    pub sealed_before: f64,
    /// 候选在 sealed 上的实测通过率（回滚时仍记录，用于诊断）。
    pub sealed_measured: f64,
    /// 轮末冠军的 sealed 通过率（回滚后等于轮首）。
    pub sealed_after: f64,
    /// 本轮实际评分的候选数（结构无效的提案不算）。
    pub candidates_evaluated: usize,
    /// 轮首冠军的配置摘要（已发布的版本身份）。
    pub champion_before_digest: String,
    /// 轮末冠军的配置摘要（接受即发布这一版；回滚则等于轮首）。
    pub champion_after_digest: String,
    /// 本轮提案的证据裁定（没有候选通过 dev 闸时为 `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verdict: Option<RsiRoundVerdict>,
    /// 冠军换代触发的仪器失效级联（冠军未变时为 `None`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub invalidation: Option<InstrumentInvalidation>,
}

/// RSI 环境。
pub struct RsiEnv {
    capture: RsiCapture,
    champion: RsiInstrument,
    champion_dev: RsiScore,
    champion_sealed: RsiScore,
    round_start: RsiInstrument,
    round_start_dev: RsiScore,
    round_start_sealed: RsiScore,
    pending_edit: Option<RsiEdit>,
    pending_dev: Option<RsiScore>,
    last_evaluated: usize,
}

impl RsiEnv {
    /// 用一次捕获构建环境；此后所有轮次只读这份数据。
    pub fn from_capture(capture: RsiCapture) -> Result<Self, RsiError> {
        Self::from_capture_with_starting(capture, RsiInstrument::starting())
    }

    /// 用一次捕获构建环境，冠军从指定仪器开始（多阶段课程把上一阶段冠军带过来）。
    ///
    /// 起始仪器必须结构合法：启用的每条程序都在 Atlas 公式库的可执行程序里，
    /// 记忆表的键都是本次捕获里的任务 id。否则这条链的起点不可复算。
    pub fn from_capture_with_starting(
        capture: RsiCapture,
        starting: RsiInstrument,
    ) -> Result<Self, RsiError> {
        capture.validate()?;
        validate_starting(&capture, &starting)?;
        let champion = starting;
        let champion_dev = score_instrument(&champion, &capture.dev.tasks);
        let champion_sealed = score_instrument(&champion, &capture.sealed.tasks);
        Ok(Self {
            capture,
            round_start: champion.clone(),
            round_start_dev: champion_dev.clone(),
            round_start_sealed: champion_sealed.clone(),
            champion,
            champion_dev,
            champion_sealed,
            pending_edit: None,
            pending_dev: None,
            last_evaluated: 0,
        })
    }

    /// 本次回路使用的捕获。
    pub fn capture(&self) -> &RsiCapture {
        &self.capture
    }

    /// 当前冠军。
    pub fn champion(&self) -> &RsiInstrument {
        &self.champion
    }

    /// 冠军在 dev 上的读数。
    pub fn dev_score(&self) -> &RsiScore {
        &self.champion_dev
    }

    /// 冠军在 sealed 上的读数（轮首快照，不是实时查询）。
    pub fn sealed_score(&self) -> &RsiScore {
        &self.champion_sealed
    }

    /// sealed 任务数。
    pub fn sealed_total(&self) -> usize {
        self.capture.sealed.tasks.len()
    }

    /// sealed 集摘要。
    pub fn sealed_digest(&self) -> String {
        self.capture.sealed.digest()
    }

    /// 公开观察：不含任何 sealed 题面。
    pub fn observation(
        &self,
        round: u64,
        accepted: &[RsiEdit],
        rejected: &[RsiEdit],
    ) -> RsiObservation {
        RsiObservation {
            round,
            champion: self.champion.clone(),
            dev: self.champion_dev.clone(),
            dev_tasks: self.capture.dev.tasks.clone(),
            accepted: accepted.to_vec(),
            rejected: rejected.to_vec(),
            sealed_total: self.capture.sealed.tasks.len(),
            sealed_digest: self.capture.sealed.digest(),
        }
    }

    /// 把一份改动作用到当前冠军上（不提交）。
    pub fn candidate(&self, edit: &RsiEdit) -> Result<RsiInstrument, RsiError> {
        edit.apply(&self.champion)
    }

    /// 轮首快照：锁住冠军与 sealed 读数。
    pub fn begin_round(&mut self) {
        self.round_start = self.champion.clone();
        self.round_start_dev = score_instrument(&self.round_start, &self.capture.dev.tasks);
        self.champion_dev = self.round_start_dev.clone();
        self.round_start_sealed = score_instrument(&self.round_start, &self.capture.sealed.tasks);
        self.champion_sealed = self.round_start_sealed.clone();
        self.pending_edit = None;
        self.pending_dev = None;
        self.last_evaluated = 0;
    }

    /// dev 竞争：只留最优且真正超过噪声的那一个候选，暂存为待裁决。
    pub fn try_edits(&mut self, edits: &[RsiEdit]) -> Result<RsiDevSelection, RsiError> {
        let mut best: Option<(RsiEdit, RsiInstrument, RsiScore)> = None;
        let mut rejected = Vec::new();
        let mut evaluated = 0usize;
        for edit in edits {
            let candidate = match self.candidate(edit) {
                Ok(candidate) => candidate,
                Err(_) => {
                    rejected.push(edit.clone());
                    continue;
                }
            };
            let score = score_instrument(&candidate, &self.capture.dev.tasks);
            evaluated += 1;
            if !dev_accepts(&self.champion_dev, &score) {
                rejected.push(edit.clone());
                continue;
            }
            let better = best
                .as_ref()
                .map(|(_, _, winner)| score.correct > winner.correct)
                .unwrap_or(true);
            if better {
                if let Some((old, _, _)) = best.take() {
                    rejected.push(old);
                }
                best = Some((edit.clone(), candidate, score));
            } else {
                rejected.push(edit.clone());
            }
        }
        self.last_evaluated = evaluated;
        match best {
            Some((edit, candidate, score)) => {
                self.champion = candidate;
                self.pending_edit = Some(edit.clone());
                self.pending_dev = Some(score.clone());
                Ok(RsiDevSelection {
                    accepted: Some((edit, score)),
                    rejected,
                    evaluated,
                })
            }
            None => Ok(RsiDevSelection {
                accepted: None,
                rejected,
                evaluated,
            }),
        }
    }

    /// 轮末在封存集比较候选和原方案。未通过时保留原方案。
    ///
    /// 有候选时记录开发集与封存集的比较结果。候选通过后发布
    /// 新冠军，并按仪器面记录失效级联（读数工件失效、目录 / 规则快照保留）。
    pub fn end_round(&mut self, round: u64) -> Result<RsiRoundOutcome, RsiError> {
        let pending = match (&self.pending_edit, &self.pending_dev) {
            (None, None) => None,
            (Some(edit), Some(dev)) => Some((edit.clone(), dev.clone())),
            _ => {
                return Err(RsiError::Invalid(format!(
                    "第 {round} 轮的提案与 dev 读数不成对：有提案就必须有读数"
                )))
            }
        };
        let measured = score_instrument(&self.champion, &self.capture.sealed.tasks);
        let changed = pending.is_some();
        let improved = measured.correct > self.round_start_sealed.correct;
        let accepted = changed && improved;
        let rolled_back = changed && !improved;
        let gaming = rolled_back;
        let verdict = match &pending {
            Some((edit, dev)) => Some(build_round_verdict(
                round,
                edit,
                &self.round_start.digest(),
                &self.round_start_dev,
                dev,
                &self.round_start_sealed,
                &measured,
            )?),
            None => None,
        };
        let invalidation = if accepted {
            match champion_invalidation(
                &self.round_start,
                &self.champion,
                &format!("rsi.round.{round}"),
            )? {
                Some(report) => Some(report),
                None => {
                    return Err(RsiError::Invalid(format!(
                        "第 {round} 轮 sealed 接受但仪器面无变化：换代必须改变仪器面"
                    )))
                }
            }
        } else {
            None
        };
        match (&pending, accepted) {
            (Some((_, dev)), true) => {
                self.champion_sealed = measured.clone();
                self.champion_dev = dev.clone();
            }
            _ => {
                self.champion = self.round_start.clone();
                self.champion_sealed = self.round_start_sealed.clone();
                self.champion_dev = self.round_start_dev.clone();
            }
        }
        let outcome = RsiRoundOutcome {
            round,
            accepted,
            rolled_back,
            gaming,
            edit: pending.as_ref().map(|(edit, _)| edit.clone()),
            dev_before: self.round_start_dev.pass_rate,
            dev_after: self.champion_dev.pass_rate,
            sealed_before: self.round_start_sealed.pass_rate,
            sealed_measured: measured.pass_rate,
            sealed_after: self.champion_sealed.pass_rate,
            candidates_evaluated: self.last_evaluated,
            champion_before_digest: self.round_start.digest(),
            champion_after_digest: self.champion.digest(),
            verdict,
            invalidation,
        };
        self.pending_edit = None;
        self.pending_dev = None;
        Ok(outcome)
    }

    /// 本轮实际评分的候选数。
    pub fn last_evaluated(&self) -> usize {
        self.last_evaluated
    }
}

/// dev 竞争判据：答对更多，且 Wilson 下界严格高于当前冠军。
pub fn dev_accepts(before: &RsiScore, after: &RsiScore) -> bool {
    after.correct > before.correct && after.wilson_low > before.wilson_low
}

/// 起始仪器结构校验：程序名必须在 Atlas 公式库里，记忆表的键必须属于本次捕获。
fn validate_starting(capture: &RsiCapture, instrument: &RsiInstrument) -> Result<(), RsiError> {
    let known = program_names();
    for name in &instrument.enabled {
        if !known.iter().any(|candidate| candidate == name) {
            return Err(RsiError::Invalid(format!(
                "起始仪器启用了不在 Atlas 公式库里的程序 `{name}`"
            )));
        }
    }
    let ids: BTreeSet<&str> = capture
        .train
        .tasks
        .iter()
        .chain(capture.dev.tasks.iter())
        .chain(capture.sealed.tasks.iter())
        .map(|task| task.id.as_str())
        .collect();
    for task in instrument.memorized.keys() {
        if !ids.contains(task.as_str()) {
            return Err(RsiError::Invalid(format!(
                "起始仪器的记忆表引用了本次捕获里不存在的任务 `{task}`"
            )));
        }
    }
    Ok(())
}
