//! 系数解析：JSON 数值或有理数文本 → 精确有理数。
//!
//! 数值走整数 / 浮点两条精确路径，文本走 `p/q`、十进制与科学记数法三条；
//! 位数超预算按预算错误报，不截断。

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::Value;

use super::error::OracleError;
use super::limits::Limits;

pub(super) fn parse_coefficient(raw: &Value, limits: &Limits) -> Result<BigRational, OracleError> {
    let value = match raw {
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                BigRational::from_integer(BigInt::from(value))
            } else if let Some(value) = number.as_u64() {
                BigRational::from_integer(BigInt::from(value))
            } else {
                let value = number
                    .as_f64()
                    .filter(|value| value.is_finite())
                    .ok_or_else(|| OracleError::invalid("specimen coefficients must be finite"))?;
                BigRational::from_float(value)
                    .ok_or_else(|| OracleError::invalid("specimen coefficients must be finite"))?
            }
        }
        Value::String(text) => parse_rational_text(text, limits)?,
        _ => {
            return Err(OracleError::invalid(
                "specimen coefficients must be numbers or rational strings",
            ))
        }
    };
    limits.check_bits(&value)?;
    Ok(value)
}

pub(super) fn parse_rational_text(text: &str, limits: &Limits) -> Result<BigRational, OracleError> {
    if text.len() > limits.max_coefficient_bits.saturating_mul(4) {
        return Err(OracleError::budget(
            "max_coefficient_bits",
            text.len().saturating_mul(4),
            limits.max_coefficient_bits,
        ));
    }
    let trimmed = text.trim();
    if let Some((numerator, denominator)) = trimmed.split_once('/') {
        let numerator = numerator
            .parse::<BigInt>()
            .map_err(|_| OracleError::invalid("invalid rational coefficient"))?;
        let denominator = denominator
            .parse::<BigInt>()
            .map_err(|_| OracleError::invalid("invalid rational coefficient"))?;
        if denominator == BigInt::from(0) {
            return Err(OracleError::invalid("invalid rational coefficient"));
        }
        return Ok(BigRational::new(numerator, denominator));
    }
    if let Some(value) = trimmed.parse::<BigRational>().ok() {
        return Ok(value);
    }
    let lowered = trimmed.to_ascii_lowercase();
    let (mantissa, exponent) = match lowered.split_once('e') {
        Some((mantissa, exponent)) => {
            let exponent = exponent
                .parse::<i32>()
                .map_err(|_| OracleError::invalid("invalid rational coefficient"))?;
            if exponent.unsigned_abs() as usize > limits.max_coefficient_bits {
                return Err(OracleError::budget(
                    "max_coefficient_bits",
                    limits.max_coefficient_bits + 1,
                    limits.max_coefficient_bits,
                ));
            }
            (mantissa, exponent)
        }
        None => (lowered.as_str(), 0),
    };
    let negative = mantissa.starts_with('-');
    let unsigned = mantissa.trim_start_matches(['+', '-']);
    let mut digits = String::new();
    let mut fractional = 0usize;
    let mut dot = false;
    for ch in unsigned.chars() {
        if ch == '.' && !dot {
            dot = true;
        } else if ch.is_ascii_digit() {
            digits.push(ch);
            if dot {
                fractional += 1;
            }
        } else {
            return Err(OracleError::invalid("invalid rational coefficient"));
        }
    }
    if digits.is_empty() {
        return Err(OracleError::invalid("invalid rational coefficient"));
    }
    let mut numerator = digits
        .parse::<BigInt>()
        .map_err(|_| OracleError::invalid("invalid rational coefficient"))?;
    if negative {
        numerator = -numerator;
    }
    let scale = fractional as i32 - exponent;
    let value = if scale >= 0 {
        BigRational::new(numerator, BigInt::from(10).pow(scale as u32))
    } else {
        BigRational::from_integer(numerator * BigInt::from(10).pow((-scale) as u32))
    };
    Ok(value)
}
