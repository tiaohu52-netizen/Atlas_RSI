//! 运算预算与限幅检查。
//!
//! 预算是**自限**：点数、宽度、项数、次数、步数、系数位数与操作数各有上限；
//! 超限如实报预算错误（[`super::error::ErrorKind::Budget`]），不静默截断、不折算成 0。

use num_rational::BigRational;
use serde_json::Value;

use super::error::OracleError;

#[derive(Clone, Debug)]
pub(super) struct Limits {
    pub(super) max_points: usize,
    pub(super) max_width: usize,
    max_domain_edges: usize,
    max_probes: usize,
    pub(super) max_terms: usize,
    pub(super) max_degree: usize,
    pub(super) max_steps: usize,
    pub(super) max_coefficient_bits: usize,
    max_operations: usize,
    operations_used: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_points: 4096,
            max_width: 256,
            max_domain_edges: 4096,
            max_probes: 1024,
            max_terms: 4096,
            max_degree: 32,
            max_steps: 256,
            max_coefficient_bits: 65536,
            max_operations: 1_000_000,
            operations_used: 0,
        }
    }
}

impl Limits {
    pub(super) fn from_value(raw: Option<&Value>) -> Result<Self, String> {
        let mut limits = Self::default();
        if let Some(raw) = raw {
            let object = raw.as_object().ok_or("limits must be an object")?;
            for (name, value) in object {
                let number = value
                    .as_u64()
                    .ok_or("operator study budgets must be nonnegative integers")?
                    as usize;
                match name.as_str() {
                    "max_points" => limits.max_points = number,
                    "max_width" => limits.max_width = number,
                    "max_domain_edges" => limits.max_domain_edges = number,
                    "max_probes" => limits.max_probes = number,
                    "max_terms" => limits.max_terms = number,
                    "max_degree" => limits.max_degree = number,
                    "max_steps" => limits.max_steps = number,
                    "max_coefficient_bits" => limits.max_coefficient_bits = number,
                    "max_operations" => limits.max_operations = number,
                    _ => return Err(format!("invalid operator study budget {name:?}")),
                }
            }
        }
        Ok(limits)
    }

    pub(super) fn spend(&mut self, amount: usize) -> Result<(), OracleError> {
        let used = self.operations_used.saturating_add(amount);
        if used > self.max_operations {
            return Err(OracleError::budget(
                "max_operations",
                used,
                self.max_operations,
            ));
        }
        self.operations_used = used;
        Ok(())
    }

    pub(super) fn check_bits(&self, value: &BigRational) -> Result<(), OracleError> {
        let bits = value.numer().bits().max(value.denom().bits()) as usize;
        if bits > self.max_coefficient_bits {
            return Err(OracleError::budget(
                "max_coefficient_bits",
                bits,
                self.max_coefficient_bits,
            ));
        }
        Ok(())
    }
}
