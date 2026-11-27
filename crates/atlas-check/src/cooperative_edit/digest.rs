//! The resident Python worker hashes sorted, compact UTF-8 JSON. Python's shortest
//! binary64 spelling switches to signed exponents at -5 and +16. Normalize the
//! exponent of serde_json's round-trip digits before hashing. Integers remain exact.

use serde_json::{Number, Value};
use sha2::{Digest, Sha256};

fn number(value: &Number) -> String {
    let text = value.to_string();
    if !value.is_f64() {
        return text;
    }
    let negative = text.starts_with('-');
    let unsigned = text.trim_start_matches('-');
    let (mantissa, power) = unsigned.split_once('e').map_or((unsigned, 0), |(m, e)| {
        (m, e.parse::<i32>().expect("JSON exponent"))
    });
    let decimal = mantissa.find('.').unwrap_or(mantissa.len()) as i32;
    let digits = mantissa.replace('.', "");
    let leading = digits.len() - digits.trim_start_matches('0').len();
    let significant = digits.trim_matches('0');
    let sign = if negative { "-" } else { "" };
    if significant.is_empty() {
        return format!("{sign}0.0");
    }
    let exponent = decimal - leading as i32 - 1 + power;
    if !(-4..16).contains(&exponent) {
        let fraction = if significant.len() > 1 {
            format!(".{}", &significant[1..])
        } else {
            String::new()
        };
        format!("{sign}{}{fraction}e{exponent:+03}", &significant[..1])
    } else if exponent < 0 {
        format!(
            "{sign}0.{}{significant}",
            "0".repeat((-exponent - 1) as usize)
        )
    } else {
        let decimal = exponent as usize + 1;
        if decimal < significant.len() {
            format!(
                "{sign}{}.{}",
                &significant[..decimal],
                &significant[decimal..]
            )
        } else {
            format!(
                "{sign}{significant}{}.0",
                "0".repeat(decimal - significant.len())
            )
        }
    }
}

fn feed(hash: &mut Sha256, value: &Value, unsigned_report: bool) {
    match value {
        Value::Object(map) => {
            hash.update(b"{");
            let mut keys: Vec<_> = map
                .keys()
                .filter(|k| !unsigned_report || !matches!(k.as_str(), "proposal" | "report_digest"))
                .collect();
            keys.sort_unstable();
            for (i, key) in keys.into_iter().enumerate() {
                if i != 0 {
                    hash.update(b",");
                }
                hash.update(serde_json::to_vec(key).expect("JSON key"));
                hash.update(b":");
                feed(hash, &map[key], false);
            }
            hash.update(b"}");
        }
        Value::Array(rows) => {
            hash.update(b"[");
            for (i, item) in rows.iter().enumerate() {
                if i != 0 {
                    hash.update(b",");
                }
                feed(hash, item, false);
            }
            hash.update(b"]");
        }
        Value::Number(v) => hash.update(number(v)),
        _ => hash.update(value.to_string()),
    }
}

pub(super) fn canonical(value: &Value, unsigned_report: bool) -> String {
    let mut hash = Sha256::new();
    feed(&mut hash, value, unsigned_report);
    format!("sha256:{}", hex::encode(hash.finalize()))
}
