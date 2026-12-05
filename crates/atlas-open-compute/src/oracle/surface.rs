//! 样本面（specimen surface）的解析与描述。
//!
//! 样本面 = 命名轴 + 读出宽度 + 逐掩码的系数向量；掩码是轴集合的位表示。
//! 解析失败（重复轴 / 空系数 / 宽度不一致 / 缺参考项）一律具名报错，不猜默认值。

use std::collections::{BTreeMap, BTreeSet};

use num_rational::BigRational;
use serde_json::{Map, Value};

use super::coefficient::parse_coefficient;
use super::error::OracleError;
use super::limits::Limits;
use super::SPECIMEN_FORMAT;

#[derive(Clone, Debug)]
pub(super) struct Surface {
    pub(super) axes: Vec<String>,
    pub(super) width: usize,
    pub(super) coefficients: BTreeMap<usize, Vec<BigRational>>,
}

impl Surface {
    pub(super) fn points(&self) -> usize {
        1usize << self.axes.len()
    }

    pub(super) fn mask(&self, active: &Value) -> Result<usize, OracleError> {
        let values = active
            .as_array()
            .ok_or_else(|| OracleError::invalid("a specimen mask must be a list of axis names"))?;
        let mut mask = 0usize;
        let mut seen = BTreeSet::new();
        for value in values {
            let name = value.as_str().ok_or_else(|| {
                OracleError::invalid("a specimen mask must be a list of axis names")
            })?;
            if !seen.insert(name) {
                return Err(OracleError::invalid(
                    "specimen masks need distinct declared axes",
                ));
            }
            let index = self
                .axes
                .iter()
                .position(|axis| axis == name)
                .ok_or_else(|| {
                    OracleError::invalid("specimen masks need distinct declared axes")
                })?;
            mask |= 1usize << index;
        }
        Ok(mask)
    }

    pub(super) fn describe(&self, mask: usize, output: Option<usize>) -> Value {
        let mut row = Map::new();
        row.insert(
            "mask".to_string(),
            Value::Array(
                self.axes
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| mask & (1usize << index) != 0)
                    .map(|(_, axis)| Value::String(axis.clone()))
                    .collect(),
            ),
        );
        if let Some(output) = output {
            row.insert("output".to_string(), Value::from(output));
        }
        Value::Object(row)
    }

    pub(super) fn parse(raw: &Value, limits: &mut Limits) -> Result<Self, OracleError> {
        let object = raw.as_object().ok_or_else(|| {
            OracleError::invalid(
                "operator studies require an atlas-multilinear-specimen-v1 declaration",
            )
        })?;
        if object.get("format").and_then(Value::as_str) != Some(SPECIMEN_FORMAT) {
            return Err(OracleError::invalid(
                "operator studies require an atlas-multilinear-specimen-v1 declaration",
            ));
        }
        let axes_raw = object
            .get("axes")
            .and_then(Value::as_array)
            .ok_or_else(|| OracleError::invalid("specimen axes must be named strings"))?;
        let mut axes = Vec::new();
        let mut axis_names = BTreeSet::new();
        for value in axes_raw {
            let name = value
                .as_str()
                .filter(|name| !name.is_empty())
                .ok_or_else(|| OracleError::invalid("specimen axes must be named strings"))?;
            if !axis_names.insert(name.to_string()) {
                return Err(OracleError::invalid("specimen axes must be distinct"));
            }
            axes.push(name.to_string());
        }
        let point_bits = usize::BITS - limits.max_points.leading_zeros();
        if axes.len() >= usize::BITS as usize || axes.len() >= point_bits as usize {
            let actual = if axes.len() < usize::BITS as usize {
                1usize << axes.len()
            } else {
                usize::MAX
            };
            return Err(OracleError::budget("max_points", actual, limits.max_points));
        }
        let terms = object
            .get("terms")
            .and_then(Value::as_array)
            .ok_or_else(|| OracleError::invalid("a finite specimen needs measured terms"))?;
        if terms.is_empty() {
            return Err(OracleError::invalid(
                "a finite specimen needs measured terms",
            ));
        }
        if terms.len() > limits.max_terms {
            return Err(OracleError::budget(
                "max_terms",
                terms.len(),
                limits.max_terms,
            ));
        }
        let mut surface = Self {
            axes,
            width: 0,
            coefficients: BTreeMap::new(),
        };
        for term in terms {
            let term = term
                .as_object()
                .ok_or_else(|| OracleError::invalid("invalid multilinear specimen term"))?;
            if term.len() != 2 || !term.contains_key("axes") || !term.contains_key("coefficient") {
                return Err(OracleError::invalid("invalid multilinear specimen term"));
            }
            let mask = surface.mask(&term["axes"])?;
            let raw = term["coefficient"].as_array().ok_or_else(|| {
                OracleError::invalid("specimen coefficients must be nonempty vectors")
            })?;
            if raw.is_empty() {
                return Err(OracleError::invalid(
                    "specimen coefficients must be nonempty vectors",
                ));
            }
            if raw.len() > limits.max_width {
                return Err(OracleError::budget(
                    "max_width",
                    raw.len(),
                    limits.max_width,
                ));
            }
            let mut coefficient = Vec::new();
            for value in raw {
                let value = parse_coefficient(value, limits)?;
                coefficient.push(value);
            }
            if surface.width != 0 && coefficient.len() != surface.width {
                return Err(OracleError::invalid(
                    "specimen readout width changed between terms",
                ));
            }
            if surface.coefficients.contains_key(&mask) {
                return Err(OracleError::invalid("duplicate multilinear specimen term"));
            }
            surface.width = coefficient.len();
            surface.coefficients.insert(mask, coefficient);
        }
        if !surface.coefficients.contains_key(&0) {
            return Err(OracleError::invalid(
                "a finite specimen needs its measured reference term",
            ));
        }
        Ok(surface)
    }
}
