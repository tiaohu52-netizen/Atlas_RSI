//! 多项式代数：单项式、加乘、表达式编译与模板实例化。
//!
//! 多项式是「单项式 → 系数」的有序映射；单项式是若干 `Edge`（掩码 + 读出下标）
//! 的有序集合。系数是精确有理数（`BigRational`），不用浮点近似。

use std::collections::BTreeMap;

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::Value;

use super::coefficient::parse_coefficient;
use super::error::OracleError;
use super::limits::Limits;
use super::surface::Surface;

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(super) struct Edge {
    pub(super) mask: usize,
    pub(super) output: usize,
}

pub(super) type Monomial = Vec<Edge>;

pub(super) type Polynomial = BTreeMap<Monomial, BigRational>;

pub(super) fn constant(value: BigRational) -> Polynomial {
    if value == BigRational::from_integer(BigInt::from(0)) {
        Polynomial::new()
    } else {
        Polynomial::from([(Vec::new(), value)])
    }
}

pub(super) fn add(
    left: &mut Polynomial,
    right: &Polynomial,
    sign: i8,
    limits: &mut Limits,
) -> Result<(), OracleError> {
    limits.spend(right.len())?;
    for (monomial, coefficient) in right {
        let signed = if sign == 1 {
            coefficient.clone()
        } else {
            -coefficient
        };
        let value = left.get(monomial).cloned().unwrap_or_default() + signed;
        limits.check_bits(&value)?;
        if value == BigRational::from_integer(BigInt::from(0)) {
            left.remove(monomial);
        } else {
            left.insert(monomial.clone(), value);
        }
        if left.len() > limits.max_terms {
            return Err(OracleError::budget(
                "max_terms",
                left.len(),
                limits.max_terms,
            ));
        }
    }
    Ok(())
}

pub(super) fn multiply(
    left: &Polynomial,
    right: &Polynomial,
    limits: &mut Limits,
) -> Result<Polynomial, OracleError> {
    limits.spend(left.len().saturating_mul(right.len()))?;
    let mut out = Polynomial::new();
    for (a, ca) in left {
        for (b, cb) in right {
            let mut monomial = a.clone();
            monomial.extend_from_slice(b);
            monomial.sort_unstable();
            if monomial.len() > limits.max_degree {
                return Err(OracleError::budget(
                    "max_degree",
                    monomial.len(),
                    limits.max_degree,
                ));
            }
            let value = out.get(&monomial).cloned().unwrap_or_default() + ca * cb;
            limits.check_bits(&value)?;
            if value == BigRational::from_integer(BigInt::from(0)) {
                out.remove(&monomial);
            } else {
                out.insert(monomial, value);
            }
            if out.len() > limits.max_terms {
                return Err(OracleError::budget(
                    "max_terms",
                    out.len(),
                    limits.max_terms,
                ));
            }
        }
    }
    Ok(out)
}

pub(super) fn expression(
    raw: &Value,
    surface: &Surface,
    limits: &mut Limits,
    depth: usize,
) -> Result<Polynomial, OracleError> {
    limits.spend(1)?;
    if depth > 64 {
        return Err(OracleError::invalid(
            "operator expression nesting is too deep",
        ));
    }
    let object = raw.as_object().ok_or_else(|| {
        OracleError::invalid("each operator expression node needs exactly one declarative form")
    })?;
    if object.len() != 1 {
        return Err(OracleError::invalid(
            "each operator expression node needs exactly one declarative form",
        ));
    }
    let (kind, value) = object
        .iter()
        .next()
        .ok_or_else(|| OracleError::invalid("empty expression node"))?;
    match kind.as_str() {
        "const" => Ok(constant(parse_coefficient(value, limits)?)),
        "probe" => {
            let probe = value
                .as_object()
                .ok_or_else(|| OracleError::invalid("probe requires exactly mask and output"))?;
            if probe.len() != 2 || !probe.contains_key("mask") || !probe.contains_key("output") {
                return Err(OracleError::invalid(
                    "probe requires exactly mask and output",
                ));
            }
            let mask = surface.mask(&probe["mask"])?;
            let output = probe["output"].as_u64().ok_or_else(|| {
                OracleError::invalid("probe output is outside the specimen readout")
            })? as usize;
            if output >= surface.width {
                return Err(OracleError::invalid(
                    "probe output is outside the specimen readout",
                ));
            }
            Ok(Polynomial::from([(
                vec![Edge { mask, output }],
                BigRational::from_integer(BigInt::from(1)),
            )]))
        }
        "add" | "sub" | "mul" => {
            let args = value.as_array().ok_or_else(|| {
                OracleError::invalid("operator expressions support const, probe, add, sub and mul")
            })?;
            if args.is_empty() {
                return Err(OracleError::invalid(
                    "operator expressions support const, probe, add, sub and mul",
                ));
            }
            let mut args = args
                .iter()
                .map(|arg| expression(arg, surface, limits, depth + 1))
                .collect::<Result<Vec<_>, _>>()?;
            match kind.as_str() {
                "add" => {
                    let mut result = Polynomial::new();
                    for arg in args {
                        add(&mut result, &arg, 1, limits)?;
                    }
                    Ok(result)
                }
                "mul" => {
                    let mut result = constant(BigRational::from_integer(BigInt::from(1)));
                    for arg in args {
                        result = multiply(&result, &arg, limits)?;
                    }
                    Ok(result)
                }
                _ => {
                    let mut result = args.remove(0);
                    for arg in args {
                        add(&mut result, &arg, -1, limits)?;
                    }
                    Ok(result)
                }
            }
        }
        _ => Err(OracleError::invalid(
            "operator expressions support const, probe, add, sub and mul",
        )),
    }
}

pub(super) fn instantiate(
    template: &Polynomial,
    evaluation_mask: usize,
    cells: &[Vec<Polynomial>],
    limits: &mut Limits,
) -> Result<Polynomial, OracleError> {
    let mut result = Polynomial::new();
    for (monomial, coefficient) in template {
        let mut term = constant(coefficient.clone());
        for edge in monomial {
            term = multiply(
                &term,
                &cells[evaluation_mask ^ edge.mask][edge.output],
                limits,
            )?;
        }
        add(&mut result, &term, 1, limits)?;
    }
    Ok(result)
}
