//! 定义期量纲判定的**诊断词汇**：一致 / 不一致 / 未判定 / 未检查。
//!
//! 为什么需要四个状态而不是「通过 / 不通过」：量纲是**可选的声明数据**。
//! 一条公式可以不声明某个参数或结果的单位（写 `unknown`，见 [`crate::UnitExpr::unknown`]），
//! 这时检查器没有事实可判——把「缺声明」当成「一致」就是冒充通过，
//! 把它当成「不一致」又会让所有既有公式变红。所以：
//!
//! * 两侧都有声明且代数成立 ⇒ [`Verdict::Consistent`]；
//! * 两侧都有声明但代数不成立 ⇒ [`Verdict::Inconsistent`]，**定义期具名拒绝**；
//! * 恰好一侧缺声明 ⇒ [`Verdict::Unknown`]（未判定，不冒充一致）；
//! * 两侧都缺声明 ⇒ [`Verdict::Unchecked`]（跳过，但诊断里看得见「未检查」）。
//!
//! 本模块只承载判定结果与汇总，**不实现第二份量纲代数**：指数相加 / 相减 / 折半
//! 仍然只有 [`crate::UnitExpr`] 一份，等式求解仍然只有 [`crate::check::unify`] 一份，
//! 登记路径在 [`crate::Library::from_sources`] 里调用 [`crate::check::check_with_report`]
//! 时把每一处等式的判定收集到这里。

use std::fmt;

/// 一处量纲等式的判定。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    /// 两侧都声明了单位，且量纲代数成立。
    Consistent,
    /// 两侧都声明了单位，但量纲代数不成立（定义期拒绝）。
    Inconsistent,
    /// 恰好一侧缺单位声明：没有事实可判，**不是**一致。
    Unknown,
    /// 两侧都缺单位声明：跳过检查（向后兼容），但如实记为未检查。
    Unchecked,
}

impl Verdict {
    /// 汇总用的严重度：不一致 > 未判定 > 未检查 > 一致。
    ///
    /// 一条公式里只要有一处不一致，整条就是不成立；只要有一处未判定，
    /// 整条就不能声称「已核对一致」。
    pub fn severity(self) -> u8 {
        match self {
            Self::Consistent => 0,
            Self::Unchecked => 1,
            Self::Unknown => 2,
            Self::Inconsistent => 3,
        }
    }

    /// 这一处是否真的做过量纲核对（一致或不一致都算核对过）。
    pub fn is_decided(self) -> bool {
        matches!(self, Self::Consistent | Self::Inconsistent)
    }

    /// 人话标签（诊断与错误消息共用同一份措辞）。
    pub fn label(self) -> &'static str {
        match self {
            Self::Consistent => "量纲一致",
            Self::Inconsistent => "量纲不一致",
            Self::Unknown => "未判定（一侧缺单位声明）",
            Self::Unchecked => "未检查（两侧都缺单位声明）",
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.label())
    }
}

/// 一处被核对（或被跳过）的量纲等式。
///
/// `left` / `right` 是两侧量纲的规范写法（[`crate::UnitExpr::label`]）：
/// 无量纲写作 `1`，缺声明写作 `unknown`，具名单位写作 `count`、`nat/token`、`count^2`。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Finding {
    /// 等式出现的位置说明（公式名 + 哪个运算 / 哪条返回类型 / 哪个内核输入）。
    pub site: String,
    /// 左侧量纲。
    pub left: String,
    /// 右侧量纲。
    pub right: String,
    /// 判定。
    pub verdict: Verdict,
}

impl Finding {
    /// 构造一处判定。
    pub fn new(
        site: impl Into<String>,
        left: impl Into<String>,
        right: impl Into<String>,
        verdict: Verdict,
    ) -> Self {
        Self {
            site: site.into(),
            left: left.into(),
            right: right.into(),
            verdict,
        }
    }

    /// 人话一行：`公式 `f` 的 `+` 两侧：count 与 nat ⇒ 量纲不一致`。
    pub fn summary(&self) -> String {
        format!(
            "{}：`{}` 与 `{}` ⇒ {}",
            self.site, self.left, self.right, self.verdict
        )
    }
}

/// 一条公式的**定义期量纲报告**。
///
/// 报告在登记时产生（不是求值时），因此「这条公式的量纲核对过没有」是编译产物的属性，
/// 调用方不需要再跑一次求值就能看见。没有任何等式可核对时（例如体只是一个变量、
/// 且两侧都缺声明）报告仍然是 [`Verdict::Unchecked`]，不会伪装成一致。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Report {
    /// 公式 id。
    pub formula: String,
    /// 公式定义的起始字节偏移（`usize::MAX` = 程序化构造、没有源位置）。
    pub pos: usize,
    /// 逐处等式的判定，按检查顺序。
    pub findings: Vec<Finding>,
}

impl Report {
    /// 一份还没有任何判定的报告（登记流程的初值）。
    pub fn unchecked(formula: impl Into<String>, pos: usize) -> Self {
        Self {
            formula: formula.into(),
            pos,
            findings: Vec::new(),
        }
    }

    /// 整条公式的判定：取所有等式里最严重的一个；没有等式 ⇒ 未检查。
    pub fn verdict(&self) -> Verdict {
        self.findings
            .iter()
            .map(|finding| finding.verdict)
            .max_by_key(|verdict| verdict.severity())
            .unwrap_or(Verdict::Unchecked)
    }

    /// 真正核对过（一致或不一致）的等式处数。
    pub fn decided_sites(&self) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.verdict.is_decided())
            .count()
    }

    /// 未判定（一侧缺声明）的等式处数。
    pub fn unknown_sites(&self) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.verdict == Verdict::Unknown)
            .count()
    }

    /// 未检查（两侧都缺声明）的等式处数。
    pub fn unchecked_sites(&self) -> usize {
        self.findings
            .iter()
            .filter(|finding| finding.verdict == Verdict::Unchecked)
            .count()
    }

    /// 人话摘要：公式 id、位置、判定与各类处数。
    ///
    /// 「未检查」与「一致」在这里是两句不同的话，调用方不会把跳过读成通过。
    pub fn summary(&self) -> String {
        let place = if self.pos == usize::MAX {
            "位置未知".to_string()
        } else {
            format!("位置 {}", self.pos)
        };
        format!(
            "公式 `{}`（{place}）：{}；等式 {} 处（已核对 {} / 未判定 {} / 未检查 {}）",
            self.formula,
            self.verdict(),
            self.findings.len(),
            self.decided_sites(),
            self.unknown_sites(),
            self.unchecked_sites(),
        )
    }
}

impl fmt::Display for Report {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.summary())
    }
}
