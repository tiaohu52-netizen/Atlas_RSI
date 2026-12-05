//! MPFR directed-rounding interval evaluation of nonlinear expression DAGs.

use std::collections::BTreeMap;
use std::str::FromStr;

use rug::ops::{AddAssignRound, DivAssignRound, MulAssignRound, SubAssignRound};
use rug::{float::Round, Float, Rational};
use serde_json::{Map, Value};
use sha2::Digest;

use crate::contract::{ComputeRequest, ComputeResult, ComputeStatus};
use crate::rational::{parse, wire};

#[derive(Debug, Clone)]
struct Interval {
    lower: Float,
    upper: Float,
    precision: u32,
}

impl Interval {
    fn point(value: &num_rational::BigRational, precision: u32) -> Result<Self, String> {
        let rational =
            Rational::from_str(&wire(value)).map_err(|_| "invalid rational".to_string())?;
        let lower = Float::with_val_round(precision, &rational, Round::Down).0;
        let upper = Float::with_val_round(precision, &rational, Round::Up).0;
        Ok(Self {
            lower,
            upper,
            precision,
        })
    }

    fn pi(precision: u32) -> Self {
        let mut lower = Float::with_val(precision, 1);
        lower.atan_round(Round::Down);
        lower.mul_assign_round(&Float::with_val(precision, 4), Round::Down);
        let mut upper = Float::with_val(precision, 1);
        upper.atan_round(Round::Up);
        upper.mul_assign_round(&Float::with_val(precision, 4), Round::Up);
        Self {
            lower,
            upper,
            precision,
        }
    }

    fn add(&self, other: &Self) -> Self {
        let mut lower = Float::new(self.precision);
        lower.add_assign_round(&self.lower, Round::Down);
        lower.add_assign_round(&other.lower, Round::Down);
        let mut upper = Float::new(self.precision);
        upper.add_assign_round(&self.upper, Round::Up);
        upper.add_assign_round(&other.upper, Round::Up);
        Self {
            lower,
            upper,
            precision: self.precision,
        }
    }

    fn sub(&self, other: &Self) -> Self {
        let mut lower = Float::new(self.precision);
        lower.sub_assign_round(&self.lower, Round::Down);
        lower.sub_assign_round(&other.upper, Round::Down);
        let mut upper = Float::new(self.precision);
        upper.sub_assign_round(&self.upper, Round::Up);
        upper.sub_assign_round(&other.lower, Round::Up);
        Self {
            lower,
            upper,
            precision: self.precision,
        }
    }

    fn mul(&self, other: &Self) -> Self {
        let products = [
            (&self.lower, &other.lower),
            (&self.lower, &other.upper),
            (&self.upper, &other.lower),
            (&self.upper, &other.upper),
        ];
        let mut lower = Float::new(self.precision);
        let mut upper = Float::new(self.precision);
        for (index, (left, right)) in products.into_iter().enumerate() {
            let mut down = (*left).clone();
            down.mul_assign_round(right, Round::Down);
            let mut up = (*left).clone();
            up.mul_assign_round(right, Round::Up);
            if index == 0 || down < lower {
                lower = down;
            }
            if index == 0 || up > upper {
                upper = up;
            }
        }
        Self {
            lower,
            upper,
            precision: self.precision,
        }
    }

    fn div(&self, other: &Self) -> Result<Self, String> {
        let zero = Float::with_val(self.precision, 0);
        if other.lower <= zero && zero <= other.upper {
            return Err("division over a zero-straddling interval is unbounded".to_string());
        }
        let pairs = [
            (&self.lower, &other.lower),
            (&self.lower, &other.upper),
            (&self.upper, &other.lower),
            (&self.upper, &other.upper),
        ];
        let mut lower = Float::new(self.precision);
        let mut upper = Float::new(self.precision);
        for (index, (left, right)) in pairs.into_iter().enumerate() {
            let mut down = (*left).clone();
            down.div_assign_round(right, Round::Down);
            let mut up = (*left).clone();
            up.div_assign_round(right, Round::Up);
            if index == 0 || down < lower {
                lower = down;
            }
            if index == 0 || up > upper {
                upper = up;
            }
        }
        Ok(Self {
            lower,
            upper,
            precision: self.precision,
        })
    }

    fn exp(&self) -> Self {
        let mut lower = self.lower.clone();
        lower.exp_round(Round::Down);
        let mut upper = self.upper.clone();
        upper.exp_round(Round::Up);
        Self {
            lower,
            upper,
            precision: self.precision,
        }
    }

    fn sqrt(&self) -> Result<Self, String> {
        let zero = Float::with_val(self.precision, 0);
        if self.lower < zero {
            return Err("sqrt domain intersects negative values".to_string());
        }
        let mut lower = self.lower.clone();
        lower.sqrt_round(Round::Down);
        let mut upper = self.upper.clone();
        upper.sqrt_round(Round::Up);
        Ok(Self {
            lower,
            upper,
            precision: self.precision,
        })
    }

    fn erf(&self) -> Self {
        let mut lower = self.lower.clone();
        lower.erf_round(Round::Down);
        let mut upper = self.upper.clone();
        upper.erf_round(Round::Up);
        Self {
            lower,
            upper,
            precision: self.precision,
        }
    }

    fn width(&self) -> Float {
        let mut width = self.upper.clone();
        width.sub_assign_round(&self.lower, Round::Up);
        width
    }
}

fn precision_for(request: &ComputeRequest) -> Result<u32, String> {
    let dps = match request.params.get("dps") {
        None => 50,
        Some(Value::Number(number)) => {
            number.as_u64().ok_or("dps must be a positive integer")? as u32
        }
        Some(_) => return Err("dps must be a positive integer".to_string()),
    };
    if !(1..=10_000).contains(&dps) {
        return Err("dps must be between 1 and 10000".to_string());
    }
    Ok(((dps as f64) * 3.321_928_094_887_362).ceil() as u32 + 16)
}

fn parse_interval(raw: &Value, precision: u32) -> Result<Interval, String> {
    let pair = raw
        .as_array()
        .ok_or("each interval must be a [low, high] pair")?;
    if pair.len() != 2 {
        return Err("each interval must be a [low, high] pair".to_string());
    }
    let low = parse(&pair[0])?;
    let high = parse(&pair[1])?;
    if low > high {
        return Err("interval lower bound exceeds upper bound".to_string());
    }
    let lower_rational =
        Rational::from_str(&wire(&low)).map_err(|_| "invalid rational".to_string())?;
    let upper_rational =
        Rational::from_str(&wire(&high)).map_err(|_| "invalid rational".to_string())?;
    Ok(Interval {
        lower: Float::with_val_round(precision, &lower_rational, Round::Down).0,
        upper: Float::with_val_round(precision, &upper_rational, Round::Up).0,
        precision,
    })
}

fn eval_expr(
    node: &Value,
    symbols: &BTreeMap<String, Interval>,
    precision: u32,
    depth: usize,
) -> Result<Interval, String> {
    if depth > 256 {
        return Err("expression nesting is too deep".to_string());
    }
    let object = node
        .as_object()
        .ok_or("each expression node must be an object")?;
    if object.len() != 1 {
        return Err("each expression node must have exactly one kind".to_string());
    }
    let (kind, raw) = object.iter().next().ok_or("empty expression node")?;
    match kind.as_str() {
        "const" => Interval::point(&parse(raw)?, precision),
        "pi" => Ok(Interval::pi(precision)),
        "symbol" => {
            let name = raw.as_str().ok_or("symbol name must be a string")?;
            symbols
                .get(name)
                .cloned()
                .ok_or_else(|| format!("unbound symbol {name:?}"))
        }
        "exp" | "sqrt" | "erf" => {
            let inner = eval_expr(raw, symbols, precision, depth + 1)?;
            match kind.as_str() {
                "exp" => Ok(inner.exp()),
                "sqrt" => inner.sqrt(),
                "erf" => Ok(inner.erf()),
                _ => unreachable!(),
            }
        }
        "add" | "sub" | "mul" | "div" => {
            let args = raw
                .as_array()
                .ok_or("binary expression expects two nodes")?;
            if args.len() != 2 {
                return Err("binary expression expects two nodes".to_string());
            }
            let left = eval_expr(&args[0], symbols, precision, depth + 1)?;
            let right = eval_expr(&args[1], symbols, precision, depth + 1)?;
            match kind.as_str() {
                "add" => Ok(left.add(&right)),
                "sub" => Ok(left.sub(&right)),
                "mul" => Ok(left.mul(&right)),
                "div" => left.div(&right),
                _ => unreachable!(),
            }
        }
        other => Err(format!("unknown nonlinear expression kind {other:?}")),
    }
}

/// Evaluate a nonlinear expression DAG over closed intervals with MPFR directed rounding, so the reported bounds hold over the whole input box.
pub fn evaluate(request: &ComputeRequest) -> ComputeResult {
    let precision = match precision_for(request) {
        Ok(precision) => precision,
        Err(message) => {
            return request.issue(
                "atlas.nonlinear.interval",
                ComputeStatus::Error,
                "invalid_params",
                message,
            )
        }
    };
    let expression = match request.inputs.get("expression") {
        Some(expression) => expression,
        None => {
            return request.issue(
                "atlas.nonlinear.interval",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "expression and intervals are required",
            )
        }
    };
    let intervals = match request.inputs.get("intervals").and_then(Value::as_object) {
        Some(intervals) => intervals,
        None => {
            return request.issue(
                "atlas.nonlinear.interval",
                ComputeStatus::NeedsInput,
                "invalid_input",
                "expression and intervals are required",
            )
        }
    };
    let mut symbols = BTreeMap::new();
    for (name, raw) in intervals {
        match parse_interval(raw, precision) {
            Ok(interval) => {
                symbols.insert(name.clone(), interval);
            }
            Err(message) => {
                return request.issue(
                    "atlas.nonlinear.interval",
                    ComputeStatus::Error,
                    "invalid_interval",
                    message,
                )
            }
        }
    }
    match eval_expr(expression, &symbols, precision, 0) {
        Ok(result) => {
            let dps = request
                .params
                .get("dps")
                .and_then(Value::as_u64)
                .unwrap_or(50);
            let mut value = Map::new();
            value.insert("lower".to_string(), Value::String(result.lower.to_string()));
            value.insert("upper".to_string(), Value::String(result.upper.to_string()));
            value.insert(
                "width".to_string(),
                Value::String(result.width().to_string()),
            );
            value.insert("dps".to_string(), Value::from(dps));
            value.insert("bits".to_string(), Value::from(result.precision));
            let mut provenance = request.provenance.clone();
            provenance.insert("backend".to_string(), Value::String("rust".to_string()));
            provenance.insert(
                "primitive".to_string(),
                Value::String("mpfr-directed-rounding".to_string()),
            );
            provenance.insert(
                "expression_sha256".to_string(),
                Value::String(hex::encode(sha2::Sha256::digest(
                    serde_json::to_vec(expression).unwrap_or_default(),
                ))),
            );
            ComputeResult {
                request_id: request.id.clone(),
                provider_id: "atlas.nonlinear.interval".to_string(),
                capability: request.capability.clone(),
                status: ComputeStatus::Ready,
                value: Some(Value::Object(value)),
                evidence_level: "P1".to_string(),
                provenance,
                issues: Vec::new(),
            }
        }
        Err(message) => request.issue(
            "atlas.nonlinear.interval",
            ComputeStatus::Error,
            "invalid_expression",
            message,
        ),
    }
}
