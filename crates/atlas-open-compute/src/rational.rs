//! Exact rational parsing and stable wire formatting.

use num_bigint::BigInt;
use num_rational::BigRational;
use serde_json::Value;

/// Parse an exact rational from a JSON value: integers, or numerator over denominator strings.
pub fn parse(value: &Value) -> Result<BigRational, String> {
    match value {
        Value::Number(number) => {
            if let Some(value) = number.as_i64() {
                return Ok(BigRational::from_integer(BigInt::from(value)));
            }
            if let Some(value) = number.as_u64() {
                return Ok(BigRational::from_integer(BigInt::from(value)));
            }
            Err("exact rationals must be integers or numerator/denominator strings".to_string())
        }
        Value::String(text) => text
            .parse::<BigRational>()
            .map_err(|_| format!("invalid exact rational {text:?}")),
        _ => Err("exact rationals cannot be booleans, floats, arrays, or objects".to_string()),
    }
}

/// Render an exact rational on the wire: integers without a denominator, otherwise numerator over denominator.
pub fn wire(value: &BigRational) -> String {
    if value.denom() == &BigInt::from(1) {
        value.numer().to_string()
    } else {
        format!("{}/{}", value.numer(), value.denom())
    }
}
