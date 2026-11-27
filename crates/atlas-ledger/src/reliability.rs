//! 可靠性代数：`E / B / S / U / P` 与 `allowed_use`。
//!
//! 设计口径（TRAINING_PLAN §20.3）：
//!
//! - `E`：精确/可复算；可直接进入决策。
//! - `B`：一阶/有界，只在声明的半径 `r` 内可信；|Δ| ≥ r 自动降 `P`。
//! - `S`：统计估计；只有 band 不跨决策阈值时才能进入决策。
//! - `U`：不确定（机制不明、条件数高、跨模型未校准）；只能探索。
//! - `P`：预测性/无 provenance；只能报告。
//!
//! 组合取最弱；半径取交集；`S` 的方差相加（半宽视作 sd）。
//! 不可靠项不删除，只降级并保留在账本里。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::error::LedgerError;

/// 数据层级：L1 直接测量 / L2 组合推导 / L3 预测。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum Level {
    /// 直接测量。
    L1,
    /// 由 L1 组合/推导。
    L2,
    /// 预测/外推（必须挂 L1/L2 证据）。
    L3,
}

impl Level {
    /// 是否为预测层。
    pub fn is_prediction(self) -> bool {
        matches!(self, Level::L3)
    }
}

/// 可靠性类型；顺序即强弱顺序。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "UPPERCASE")]
pub enum ReliabilityType {
    /// 精确/可复算。
    E,
    /// 有界（半径内有效）。
    B,
    /// 统计估计（有 band）。
    S,
    /// 不确定。
    U,
    /// 预测性/无 provenance。
    P,
}

impl ReliabilityType {
    /// 强弱排名：越大越弱。
    pub fn rank(self) -> u8 {
        match self {
            ReliabilityType::E => 0,
            ReliabilityType::B => 1,
            ReliabilityType::S => 2,
            ReliabilityType::U => 3,
            ReliabilityType::P => 4,
        }
    }

    /// 是否允许任何形式的决策准入（仍需看半径/band）。
    pub fn can_ever_decide(self) -> bool {
        self.rank() <= ReliabilityType::S.rank()
    }

    /// 两个类型里较弱的一个。
    pub fn weakest(self, other: Self) -> Self {
        if self.rank() >= other.rank() {
            self
        } else {
            other
        }
    }
}

/// 区间 band；半宽按 sd 解释（组合时方差相加）。
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Band {
    /// 下界。
    pub lo: f64,
    /// 上界。
    pub hi: f64,
}

impl Band {
    /// 校验有限且 `lo <= hi`。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if !self.lo.is_finite() || !self.hi.is_finite() {
            return Err(LedgerError::NonFinite("band".to_string()));
        }
        if self.lo > self.hi {
            return Err(LedgerError::invalid(
                "band",
                format!("lo {} 大于 hi {}", self.lo, self.hi),
            ));
        }
        Ok(())
    }

    /// 中心。
    pub fn center(&self) -> f64 {
        (self.lo + self.hi) / 2.0
    }

    /// 半宽（视作 sd）。
    pub fn half_width(&self) -> f64 {
        (self.hi - self.lo).abs() / 2.0
    }

    /// 是否包含某点（含端点）。
    pub fn contains(&self, value: f64) -> bool {
        value >= self.lo && value <= self.hi
    }

    /// 给定中心与半宽构造。
    pub fn around(center: f64, half_width: f64) -> Result<Self, LedgerError> {
        if !center.is_finite() || !half_width.is_finite() || half_width < 0.0 {
            return Err(LedgerError::invalid(
                "band",
                format!("center {center}, half_width {half_width}"),
            ));
        }
        Ok(Band {
            lo: center - half_width,
            hi: center + half_width,
        })
    }
}

/// 可靠性记录。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Reliability {
    /// 可靠性类型。
    #[serde(rename = "type")]
    pub kind: ReliabilityType,
    /// 一阶/有界半径（`B` 必须给）。
    #[serde(default)]
    pub radius: Option<f64>,
    /// 独立样本数。
    #[serde(default)]
    pub n: Option<usize>,
    /// 统计 band。
    #[serde(default)]
    pub band: Option<Band>,
    /// 条件数 `cond(G)`（影响可辨识性）。
    #[serde(default)]
    pub cond_g: Option<f64>,
}

impl Reliability {
    /// 构造一个精确记录。
    pub fn exact() -> Self {
        Reliability {
            kind: ReliabilityType::E,
            radius: None,
            n: None,
            band: None,
            cond_g: None,
        }
    }

    /// 校验：半径正有限、样本数为正、band 合法、条件数非负。
    pub fn validate(&self) -> Result<(), LedgerError> {
        if let Some(radius) = self.radius {
            if !radius.is_finite() || radius <= 0.0 {
                return Err(LedgerError::invalid(
                    "reliability.radius",
                    format!("必须 > 0，得到 {radius}"),
                ));
            }
        }
        if let Some(n) = self.n {
            if n == 0 {
                return Err(LedgerError::invalid("reliability.n", "必须 > 0"));
            }
        }
        if let Some(band) = &self.band {
            band.validate()?;
        }
        if let Some(cond) = self.cond_g {
            if !cond.is_finite() || cond < 0.0 {
                return Err(LedgerError::invalid(
                    "reliability.cond_g",
                    format!("必须为非负有限数，得到 {cond}"),
                ));
            }
        }
        if self.kind == ReliabilityType::B && self.radius.is_none() {
            return Err(LedgerError::invalid(
                "reliability.radius",
                "B 类型必须声明半径",
            ));
        }
        Ok(())
    }

    /// 跨模型迁移：`E → P`；更弱者不变。
    pub fn cross_model(mut self) -> Self {
        if self.kind == ReliabilityType::E {
            self.kind = ReliabilityType::P;
        }
        self
    }

    /// 超出半径：`B → P`；不改其他类型。
    pub fn enforce_radius(mut self, distance: f64) -> Result<Self, LedgerError> {
        if !distance.is_finite() || distance < 0.0 {
            return Err(LedgerError::invalid(
                "distance",
                format!("必须为非负有限数，得到 {distance}"),
            ));
        }
        if self.kind == ReliabilityType::B {
            match self.radius {
                Some(radius) if distance <= radius => {}
                _ => self.kind = ReliabilityType::P,
            }
        }
        Ok(self)
    }

    /// 组合两条记录：取最弱；半径取交集；S 的方差相加。
    ///
    /// band 组合只对 `S` 生效；`B`/`E` 混入统计 band 时，band 保留但类型仍取最弱，
    /// 读者不能把混合 band 当成纯统计量。
    pub fn combine(&self, other: &Self) -> Result<Self, LedgerError> {
        self.validate()?;
        other.validate()?;
        let kind = self.kind.weakest(other.kind);
        let radius = match (self.radius, other.radius) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let cond_g = match (self.cond_g, other.cond_g) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let n = match (self.n, other.n) {
            (Some(a), Some(b)) => Some(a + b),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let band = match (&self.band, &other.band) {
            (Some(a), Some(b)) => Some(combine_bands(a, b, self.n, other.n)?),
            _ => None,
        };
        let combined = Reliability {
            kind,
            radius,
            n,
            band,
            cond_g,
        };
        combined.validate()?;
        Ok(combined)
    }
}

/// 方差相加：半宽视作 sd；中心按样本量加权。
fn combine_bands(
    a: &Band,
    b: &Band,
    n_a: Option<usize>,
    n_b: Option<usize>,
) -> Result<Band, LedgerError> {
    let half = (a.half_width().powi(2) + b.half_width().powi(2)).sqrt();
    let center = match (n_a, n_b) {
        (Some(na), Some(nb)) if na + nb > 0 => {
            (a.center() * na as f64 + b.center() * nb as f64) / (na + nb) as f64
        }
        _ => (a.center() + b.center()) / 2.0,
    };
    Band::around(center, half)
}

/// 账本允许的用途。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AllowedUse {
    /// 进入决策。
    Decision,
    /// 只能进入探索预算/触发查询。
    Exploration,
    /// 只能报告。
    ReportOnly,
}

impl AllowedUse {
    /// 强弱顺序：decision > exploration > report_only。
    pub fn rank(self) -> u8 {
        match self {
            AllowedUse::Decision => 0,
            AllowedUse::Exploration => 1,
            AllowedUse::ReportOnly => 2,
        }
    }

    /// 是否比另一用途更强（更强 = 更容易进入决策）。
    pub fn is_stronger_than(self, other: Self) -> bool {
        self.rank() < other.rank()
    }
}

/// 由可靠性、统计量、决策阈值推导 `allowed_use`。
///
/// - `E` ⇒ decision；
/// - `B` ⇒ 必须有半径且 `|statistic| < radius`，否则 report_only；
/// - `S` ⇒ 必须有 band 且 band 不含阈值，否则 exploration；
/// - `U` ⇒ exploration；`P` ⇒ report_only。
pub fn admit(rel: &Reliability, statistic: Option<f64>, threshold: Option<f64>) -> AllowedUse {
    match rel.kind {
        ReliabilityType::E => AllowedUse::Decision,
        ReliabilityType::B => match (rel.radius, statistic, threshold) {
            (Some(radius), Some(value), Some(threshold)) if (value - threshold).abs() < radius => {
                AllowedUse::Decision
            }
            _ => AllowedUse::ReportOnly,
        },
        ReliabilityType::S => match (&rel.band, threshold) {
            (Some(band), Some(threshold)) if !band.contains(threshold) => AllowedUse::Decision,
            _ => AllowedUse::Exploration,
        },
        ReliabilityType::U => AllowedUse::Exploration,
        ReliabilityType::P => AllowedUse::ReportOnly,
    }
}

/// `L3` 必须挂证据；没有证据的 `L3` 一律降为 `P`。
pub fn evidence_guard(level: Level, mut rel: Reliability, evidence: &[String]) -> Reliability {
    if level.is_prediction() && evidence.is_empty() && rel.kind.rank() < ReliabilityType::P.rank() {
        rel.kind = ReliabilityType::P;
    }
    rel
}

#[cfg(test)]
mod tests;
