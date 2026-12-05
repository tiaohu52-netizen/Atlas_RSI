//! 认识论分层的事实与判据：把「P0 到底要求什么」写成可复算的函数。
//!
//! 为什么在这里：闭环编排里的认识论分层原本是一个内联分支，读数与判据混在一起，
//! 形式化层无法对它逐例复算。本模块把判据拆成两层：
//!
//! - [`EpistemicRoundFacts`]：一轮 Atlas 侧的读数（是否被采纳、sealed 读数、回归集是否零退化）；
//! - [`EpistemicFacts`]：一轮闭环整体的事实（双门、C6、挑战数、P0 条件是否成立）。
//!
//! [`classify_epistemic_facts`] 是唯一的分层判据：编排层与形式化层判定的是同一个函数。

/// sealed 全覆盖的阈值：P0 要求被采纳轮次的 sealed 读数达到它。
pub const EPISTEMIC_SEALED_THRESHOLD: f64 = 0.999;

/// 一轮 Atlas 侧响应用于认识论分层的事实。
#[derive(Debug, Clone, PartialEq)]
pub struct EpistemicRoundFacts {
    /// 该轮改进是否被双门采纳。
    pub accepted: bool,
    /// 该轮的 sealed 读数。
    pub final_sealed: f64,
    /// 该轮是否保持初始回归集零退化。
    pub regression_retained: bool,
}

impl EpistemicRoundFacts {
    /// P0 条件：轮次被采纳、sealed 读数达到阈值、且初始回归集零退化。
    pub fn perfect_sealed(&self) -> bool {
        self.accepted
            && self.final_sealed >= EPISTEMIC_SEALED_THRESHOLD
            && self.regression_retained
    }
}

/// 一轮闭环用于认识论分层的事实。
#[derive(Debug, Clone, PartialEq)]
pub struct EpistemicFacts {
    /// 被双门接受的 Atlas 改进数。
    pub accepted_atlas_improvements: usize,
    /// C6 债务燃烧判据是否成立。
    pub c6_established: bool,
    /// 燃烧的任务债务数。
    pub debt_burned: usize,
    /// 被 dev 与 sealed 同时接受的新挑战数。
    pub accepted_challenges: usize,
    /// 本轮是否出现过 Atlas 侧的响应。
    pub has_atlas_round: bool,
    /// 是否存在完美 sealed 覆盖的轮次。
    pub perfect_sealed: bool,
}

/// 认识论分层：P0 定理级闭式证据，P1 实证可复算界，P2 结构级提案，
/// P3 浮点轨迹，P4 统计或提议性证据。
pub fn classify_epistemic_facts(facts: &EpistemicFacts) -> (String, String) {
    let accepted_atlas = facts.accepted_atlas_improvements > 0;
    if facts.perfect_sealed && facts.c6_established {
        (
            "P0".into(),
            "双门采纳改进、初始回归集零退化、sealed 全覆盖且 C6 债务燃烧成立（定理级闭式证据）"
                .into(),
        )
    } else if accepted_atlas || facts.c6_established {
        (
            "P1".into(),
            format!(
                "实证可复算界成立（accepted_atlas={}, c6_established={}, debt_burned={}）",
                facts.accepted_atlas_improvements, facts.c6_established, facts.debt_burned
            ),
        )
    } else if facts.accepted_challenges > 0 {
        (
            "P2".into(),
            "虚构模型挑战通过结构性门控，但 Atlas 尚待收敛出严格正增益（结构级提案）".into(),
        )
    } else if facts.has_atlas_round {
        (
            "P3".into(),
            "已获得浮点实测轨迹但未形成结构证书，仅用于提出下一项研究".into(),
        )
    } else {
        (
            "P4".into(),
            "本轮仅有统计或提议性证据，不可作定罪依据".into(),
        )
    }
}
