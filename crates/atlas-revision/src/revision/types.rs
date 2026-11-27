//! 契约类型：命题公式、世界集合、承诺 / 证据 / 预算与读数数据模型。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// 求值失败：三态，携带原因。
#[derive(Debug, Clone, PartialEq)]
pub enum RevisionError {
    /// 必需输入缺失。
    Missing(String),
    /// 数学不适用 / 前提不成立。
    Undetermined(String),
    /// 需要更大的枚举预算或后端。
    NeedsBackend(String),
}

impl RevisionError {
    /// 缺输入。
    pub fn missing(reason: impl Into<String>) -> Self {
        RevisionError::Missing(reason.into())
    }
    /// 数学不适用。
    pub fn undetermined(reason: impl Into<String>) -> Self {
        RevisionError::Undetermined(reason.into())
    }
    /// 需要后端。
    pub fn needs_backend(reason: impl Into<String>) -> Self {
        RevisionError::NeedsBackend(reason.into())
    }
    /// 原因字符串。
    pub fn reason(&self) -> &str {
        match self {
            RevisionError::Missing(reason)
            | RevisionError::Undetermined(reason)
            | RevisionError::NeedsBackend(reason) => reason,
        }
    }
}

/// 命题公式。原子是**不透明的测量 token**，名册由调用方声明。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Formula {
    /// 永真。
    True,
    /// 永假。
    False,
    /// 原子（名字必须在名册里）。
    Atom(String),
    /// 否定。
    Not(Box<Formula>),
    /// 合取。
    And(Box<Formula>, Box<Formula>),
    /// 析取。
    Or(Box<Formula>, Box<Formula>),
    /// 蕴含。
    Imp(Box<Formula>, Box<Formula>),
}

impl Formula {
    /// 可读显示（确定序，用于报告 digest）。
    pub fn show(&self) -> String {
        match self {
            Formula::True => "top".into(),
            Formula::False => "bot".into(),
            Formula::Atom(atom) => atom.clone(),
            Formula::Not(inner) => format!("!({})", inner.show()),
            Formula::And(left, right) => format!("({} & {})", left.show(), right.show()),
            Formula::Or(left, right) => format!("({} | {})", left.show(), right.show()),
            Formula::Imp(left, right) => format!("({} -> {})", left.show(), right.show()),
        }
    }

    /// 公式里出现的原子。
    pub fn atoms(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        collect_atoms(self, &mut out);
        out.sort();
        out.dedup();
        out
    }

    /// 模型集（在名册上的 2^n 个世界）。
    pub fn models(&self, atoms: &[String]) -> Result<Worlds, RevisionError> {
        let n = atoms.len();
        let total = total_worlds(n)?;
        Ok(match self {
            Formula::True => Worlds::full(n, total),
            Formula::False => Worlds::empty(n, total),
            Formula::Atom(atom) => {
                let Some(index) = atoms.iter().position(|a| a == atom) else {
                    return Err(RevisionError::undetermined(format!(
                        "atom_unknown: 原子 `{atom}` 不在声明名册里"
                    )));
                };
                let mut worlds = Worlds::empty(n, total);
                for world in 0..total {
                    if world & (1usize << index) != 0 {
                        worlds.set(world);
                    }
                }
                worlds
            }
            Formula::Not(inner) => inner.models(atoms)?.complement(),
            Formula::And(left, right) => left.models(atoms)?.inter(&right.models(atoms)?),
            Formula::Or(left, right) => left.models(atoms)?.union(&right.models(atoms)?),
            Formula::Imp(left, right) => {
                left.models(atoms)?.complement().union(&right.models(atoms)?)
            }
        })
    }
}

fn collect_atoms(formula: &Formula, out: &mut Vec<String>) {
    match formula {
        Formula::True | Formula::False => {}
        Formula::Atom(atom) => out.push(atom.clone()),
        Formula::Not(inner) => collect_atoms(inner, out),
        Formula::And(left, right) | Formula::Or(left, right) | Formula::Imp(left, right) => {
            collect_atoms(left, out);
            collect_atoms(right, out);
        }
    }
}

pub(super) fn total_worlds(n: usize) -> Result<usize, RevisionError> {
    if n >= usize::BITS as usize {
        return Err(RevisionError::needs_backend(format!(
            "world_overflow: {n} 个原子 ⇒ 世界数超出可表示范围"
        )));
    }
    Ok(1usize << n)
}

/// 世界集合（`2^n` 个世界的位集）。
#[derive(Debug, Clone, PartialEq)]
pub struct Worlds {
    /// 原子数。
    pub n: usize,
    bits: Vec<bool>,
}

impl Worlds {
    pub(super) fn full(n: usize, total: usize) -> Self {
        Self {
            n,
            bits: vec![true; total],
        }
    }

    pub(super) fn empty(n: usize, total: usize) -> Self {
        Self {
            n,
            bits: vec![false; total],
        }
    }

    pub(super) fn set(&mut self, world: usize) {
        self.bits[world] = true;
    }

    /// 是否包含某世界。
    pub fn contains(&self, world: usize) -> bool {
        self.bits.get(world).copied().unwrap_or(false)
    }

    /// 是否为空。
    pub fn is_empty(&self) -> bool {
        !self.bits.iter().any(|bit| *bit)
    }

    /// 世界数。
    pub fn count(&self) -> usize {
        self.bits.iter().filter(|bit| **bit).count()
    }

    /// 升序世界列表。
    pub fn iter(&self) -> Vec<usize> {
        (0..self.bits.len()).filter(|world| self.bits[*world]).collect()
    }

    pub(super) fn inter(&self, other: &Worlds) -> Worlds {
        let bits = self
            .bits
            .iter()
            .zip(other.bits.iter())
            .map(|(a, b)| *a && *b)
            .collect();
        Worlds { n: self.n, bits }
    }

    fn union(&self, other: &Worlds) -> Worlds {
        let bits = self
            .bits
            .iter()
            .zip(other.bits.iter())
            .map(|(a, b)| *a || *b)
            .collect();
        Worlds { n: self.n, bits }
    }

    fn complement(&self) -> Worlds {
        let bits = self.bits.iter().map(|bit| !*bit).collect();
        Worlds { n: self.n, bits }
    }

    /// 子集关系。
    pub fn subset_of(&self, other: &Worlds) -> bool {
        self.iter().into_iter().all(|world| other.contains(world))
    }
}

/// 一条承诺。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct CommitmentDecl {
    /// 承诺 id。
    pub id: String,
    /// 承诺公式。
    pub formula: Formula,
    /// 可靠性层级（越大越可靠）；`None` = 未声明 ⇒ 不排序。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<u32>,
    /// 可撤回性；`None` = 未声明。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retractable: Option<bool>,
    /// 派生前提（承诺 id 列表；用于检出无前提的提升）。
    #[serde(default)]
    pub premises: Vec<String>,
}

/// 新证据。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EvidenceDecl {
    /// 证据 id。
    pub id: String,
    /// 证据公式。
    pub formula: Formula,
    /// 可靠性层级（可选）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tier: Option<u32>,
}

/// 枚举预算（没有默认值）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct BudgetDecl {
    /// 世界数上限（`2^n`）。
    pub max_worlds: u32,
    /// 承诺子集数上限（`2^m`）。
    pub max_subsets: u32,
}

/// 请求（输入端口 `atlas.revision_request/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct RevisionRequest {
    /// 契约标识。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schema: Option<String>,
    /// 预算 id。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    /// 原子名册（不透明 token，无默认）。
    pub atoms: Vec<String>,
    /// 承诺集。
    #[serde(default)]
    pub commitments: Vec<CommitmentDecl>,
    /// 新证据。
    pub evidence: EvidenceDecl,
    /// 选择模式：`"lexicographic"` / `"full_meet"`。
    #[serde(default)]
    pub mode: String,
    /// 枚举预算。
    pub budget: BudgetDecl,
}

/// AGM 公设检查。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Postulates {
    /// 成功：证据被相信（修订结果 ⊆ 证据模型）。
    pub success: bool,
    /// 一致：修订结果非空。
    pub consistency: bool,
    /// vacuity：若原信念与证据一致，则修订 = 原信念 ∩ 证据。
    pub vacuity: bool,
    /// 包含：修订结果 ⊆ Cn(原信念 ∪ 证据)。
    pub inclusion: bool,
    /// 外延：等价的证据给出相同的修订结果。
    pub extensionality: bool,
}

/// AGM 修正读数（`atlas.revision_agm/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct AgmReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 原子名册回显。
    pub atoms: Vec<String>,
    /// 证据 id 回显。
    pub evidence_id: String,
    /// 证据公式显示。
    pub evidence_formula: String,
    /// 选择模式回显。
    pub mode: String,
    /// 修订后的信念世界（升序）。
    pub revised_belief_worlds: Vec<usize>,
    /// 修订后的信念大小。
    pub revised_belief_size: usize,
    /// 修订前的信念大小。
    pub belief_before_size: usize,
    /// 各世界的秩（0 = 最可信；长度 `2^n`）。
    #[serde(default)]
    pub ranking_levels: Vec<u32>,
    /// 修正后仍被相信的承诺。
    pub kept: Vec<String>,
    /// 修正前被相信、修正后不再被相信的承诺。
    pub retracted: Vec<String>,
    /// 公设检查。
    pub postulates: Postulates,
    /// Darwiche–Pearl 递归检查（证据为合取时）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub darwiche_pearl: Option<bool>,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}

/// 最大一致子集读数（`atlas.revision_consistent/1`）。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ConsistentReading {
    /// 产物 schema 标识。
    pub schema: String,
    /// `ready` / `undetermined` / `needs_backend`。
    pub status: String,
    /// 非 ready 时必填。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    /// 选择判据回显。
    pub criterion: String,
    /// 保留的承诺 id。
    pub kept: Vec<String>,
    /// 撤回的承诺 id。
    pub retracted: Vec<String>,
    /// 保留子集的模型世界。
    pub belief_worlds: Vec<usize>,
    /// 保留子集的模型大小。
    pub belief_size: usize,
    /// 保留子集的大小。
    pub kept_size: usize,
    /// tier-leximax 的保留计数向量（降序层级）。
    #[serde(default)]
    pub kept_tier_counts: Vec<u32>,
    /// 枚举是否穷尽。
    pub exhaustive: bool,
    /// 检查的子集数。
    pub subsets_examined: usize,
    /// 具名缺口。
    #[serde(default)]
    pub gaps: Vec<String>,
    /// 输入来源与级别。
    pub provenance: Value,
}
