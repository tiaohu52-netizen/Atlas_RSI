//! 证书读数的精确展开：f64 按 IEEE-754 的精确值展开成有理数。

use crate::rsi::env::RsiError;

/// 把 f64 读数的精确值展开成有理数字符串（`整数` 或 `分子/分母`）。
///
/// 证书消费方在 ℚ 上比较，与运行时的 f64 比较逐位一致——包括「恰好为零」。
pub(crate) fn exact_rational(value: f64) -> Result<String, RsiError> {
    if !value.is_finite() {
        return Err(RsiError::Invalid(format!(
            "证书读数 {value} 不是有限值，不能精确展开"
        )));
    }
    let bits = value.to_bits();
    let sign: i128 = if bits >> 63 == 1 { -1 } else { 1 };
    let exponent = ((bits >> 52) & 0x7ff) as i32;
    let fraction = (bits & ((1u64 << 52) - 1)) as i128;
    let (mut numerator, mut denominator) = if exponent == 0 {
        (fraction, 1i128 << 52)
    } else {
        let mantissa = fraction | (1i128 << 52);
        let shift = exponent - 1023 - 52;
        if shift > 60 {
            return Err(RsiError::Invalid(format!(
                "证书读数 {value} 超出精确展开的表示范围"
            )));
        }
        if shift >= 0 {
            (mantissa << shift, 1i128)
        } else {
            (mantissa, 1i128 << (-shift))
        }
    };
    numerator *= sign;
    let divisor = gcd(numerator.abs(), denominator);
    numerator /= divisor;
    denominator /= divisor;
    if denominator == 1 {
        Ok(format!("{numerator}"))
    } else {
        Ok(format!("{numerator}/{denominator}"))
    }
}

/// 最大公约数（有理数约分用）。
fn gcd(mut left: i128, mut right: i128) -> i128 {
    while right != 0 {
        let rest = left % right;
        left = right;
        right = rest;
    }
    if left == 0 {
        1
    } else {
        left
    }
}
