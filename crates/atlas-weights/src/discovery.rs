//! Family-agnostic structure candidates inferred from container index facts.
//!
//! Names are retained as locators and used only to form repeated path slots. Candidate
//! validation comes from shape, repetition and scale/weight constraints.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::WeightIndex;

/// Output of deterministic, index-only mathematical discovery.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct WeightDiscovery {
    /// Wire schema identifier.
    pub schema: String,
    /// Source artifact locator.
    pub origin: String,
    /// Input container kind.
    pub kind: String,
    /// Tensor facts observed in the input index.
    pub tensor_count: usize,
    /// Total shape element count, not a semantic parameter count for quantized formats.
    pub shape_elements: i64,
    /// Shape-only cohorts; no role semantics are assigned.
    pub shape_cohorts: Vec<ShapeCohort>,
    /// Repeated path slots whose members have identical tensor shape signatures.
    pub repeated_groups: Vec<RepeatedGroup>,
    /// Shape-consistent bundles indexed by numeric coordinate tuples, independent of path words.
    pub numeric_slot_bundles: Vec<NumericSlotBundle>,
    /// Cardinalities of numeric path coordinates, without assigning layer/expert semantics.
    pub numeric_coordinate_axes: Vec<NumericCoordinateAxis>,
    /// Shape dimensions equal to observed coordinate cardinalities; structural candidates only.
    pub axis_cardinality_matches: Vec<AxisCardinalityMatch>,
    /// Matrix shape pairs with a dimensionally compatible contraction axis (sample capped at 512).
    pub matrix_compatibilities: Vec<MatrixCompatibility>,
    /// Total compatible shape-pair count before output sampling.
    pub matrix_compatibility_count: usize,
    /// Whether compatible shape-pair samples were truncated.
    pub matrix_compatibilities_truncated: bool,
    /// Exact suffix-based weight/scale pairs, validated by shape ratios.
    pub scale_pairs: Vec<ScalePair>,
    /// Number of scale candidates whose partner is absent or shape-incompatible.
    pub invalid_scale_pair_count: usize,
    /// Overall index-level inference status.
    pub status: String,
    /// Explicit semantic and topological limits of index-only inference.
    pub limitations: Vec<String>,
}

/// A repeated cohort of tensors with one exact shape and rank.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ShapeCohort {
    /// Tensor rank.
    pub rank: usize,
    /// Ordered dimensions as declared by the container.
    pub shape: Vec<i64>,
    /// Number of tensors in this cohort.
    pub count: usize,
    /// Stable locator sample, capped to avoid unbounded output.
    pub samples: Vec<String>,
}

/// A repeated numeric path slot, validated only by its members' shape signatures.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RepeatedGroup {
    /// Path template with decimal path segments replaced by `#`.
    pub path_slot: String,
    /// Number of distinct numeric slot assignments.
    pub instances: usize,
    /// Number of tensors in each observed instance.
    pub tensors_per_instance: usize,
    /// Whether every instance has the same multiset of shapes.
    pub shape_consistent: bool,
    /// Shape signature, sorted as a multiset.
    pub shape_signature: Vec<Vec<i64>>,
    /// Sample locators from the first deterministic instances.
    pub samples: Vec<String>,
}

/// Observed numeric coordinate cardinality for one path segment position.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NumericCoordinateAxis {
    /// Nonnumeric path prefix before the first numeric coordinate; locator only.
    pub path_slot: String,
    /// Zero-based position among numeric path segments.
    pub position: usize,
    /// Number of distinct observed values.
    pub distinct_values: usize,
    /// Minimum observed value.
    pub minimum: u64,
    /// Maximum observed value.
    pub maximum: u64,
    /// Whether every integer in the observed interval occurs.
    pub contiguous: bool,
}

/// Shape dimension equal to an observed numeric coordinate cardinality.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct AxisCardinalityMatch {
    /// Nonnumeric path prefix that scopes this coordinate; locator only.
    pub path_slot: String,
    /// Numeric path coordinate position; this does not assign semantic meaning.
    pub coordinate_position: usize,
    /// Number of distinct values observed in that coordinate.
    pub coordinate_cardinality: usize,
    /// Dimension value equal to the cardinality.
    pub dimension: i64,
    /// Number of tensor shapes containing the matching dimension.
    pub shape_count: usize,
    /// Sample shapes that contain the dimension.
    pub shape_samples: Vec<Vec<i64>>,
    /// Explicit interpretation limit.
    pub basis: String,
}

/// Repeated shape bundle indexed by a tuple of numeric path coordinates.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NumericSlotBundle {
    /// Non-semantic path locator up to the final numeric coordinate.
    pub path_slot: String,
    /// Number of numeric coordinates in each tuple.
    pub coordinate_rank: usize,
    /// Number of distinct coordinate tuples with this exact shape signature.
    pub instances: usize,
    /// Whether all coordinate tuples carry the same multiset of shapes.
    pub shape_consistent: bool,
    /// Sorted shape multiset for this bundle family.
    pub shape_signature: Vec<Vec<i64>>,
    /// Sample coordinate tuples.
    pub coordinate_samples: Vec<Vec<u64>>,
    /// Sample tensor locators.
    pub tensor_samples: Vec<String>,
}

/// Shape-only matrix contraction compatibility; not a claim of actual graph connectivity.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct MatrixCompatibility {
    /// Left matrix shape.
    pub left_shape: Vec<i64>,
    /// Right matrix shape.
    pub right_shape: Vec<i64>,
    /// Contracted dimensions are equal.
    pub compatible: bool,
    /// Number of index pairs with this shape relation.
    pub pair_count: usize,
    /// Explicit interpretation limit.
    pub basis: String,
}

/// Scale/weight relation supported by an exact name locator and shape arithmetic.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ScalePair {
    /// Scale tensor locator.
    pub scale: String,
    /// Weight tensor locator.
    pub weight: String,
    /// Weight shape.
    pub weight_shape: Vec<i64>,
    /// Scale shape.
    pub scale_shape: Vec<i64>,
    /// Per-axis integer ratio, when rank and dimensions permit one.
    pub shape_ratio: Vec<i64>,
    /// Pair status after shape validation.
    pub status: String,
}

#[derive(Debug)]
struct TensorFact<'a> {
    name: &'a str,
    shape: &'a [i64],
}

/// Infer repeated mathematical candidates from an index without a model-family table.
pub fn discover_weight_structure(index: &WeightIndex) -> WeightDiscovery {
    let facts: Vec<TensorFact<'_>> = index
        .tensors
        .iter()
        .map(|(name, shape)| TensorFact {
            name,
            shape: shape.as_slice(),
        })
        .collect();

    let mut shape_groups: BTreeMap<Vec<i64>, Vec<&str>> = BTreeMap::new();
    let mut repeated: BTreeMap<String, BTreeMap<Vec<u64>, Vec<TensorFact<'_>>>> =
        BTreeMap::new();
    let mut shape_elements = 0_i64;
    for fact in &facts {
        let mut n = 1_i64;
        for dim in fact.shape {
            n = n.saturating_mul((*dim).max(0));
        }
        shape_elements = shape_elements.saturating_add(n);
        shape_groups
            .entry(fact.shape.to_vec())
            .or_default()
            .push(fact.name);
        let (slot, ids) = numeric_path_slot(fact.name);
        if !ids.is_empty() {
            repeated.entry(slot).or_default().entry(ids).or_default().push(TensorFact {
                name: fact.name,
                shape: fact.shape,
            });
        }
    }

    let shape_cohorts = shape_groups
        .into_iter()
        .map(|(shape, names)| ShapeCohort {
            rank: shape.len(),
            shape,
            count: names.len(),
            samples: names.into_iter().take(8).map(str::to_string).collect(),
        })
        .collect();

    let repeated_groups = repeated
        .into_iter()
        .filter_map(|(path_slot, instances)| {
            if instances.len() < 2 {
                return None;
            }
            let mut signatures = Vec::with_capacity(instances.len());
            let mut samples = Vec::new();
            let mut tensor_counts = BTreeSet::new();
            for facts in instances.values() {
                let mut signature: Vec<Vec<i64>> = facts.iter().map(|fact| fact.shape.to_vec()).collect();
                signature.sort();
                signatures.push(signature);
                tensor_counts.insert(facts.len());
                if samples.len() < 16 {
                    samples.extend(facts.iter().take(2).map(|fact| fact.name.to_string()));
                    samples.truncate(16);
                }
            }
            let first = signatures.first()?.clone();
            let shape_consistent = signatures.iter().all(|signature| *signature == first);
            Some(RepeatedGroup {
                path_slot,
                instances: instances.len(),
                tensors_per_instance: *tensor_counts.iter().next().unwrap_or(&0),
                shape_consistent,
                shape_signature: first,
                samples,
            })
        })
        .collect();

    let numeric_coordinate_axes = discover_numeric_coordinate_axes(&facts);
    let axis_cardinality_matches = discover_axis_cardinality_matches(&facts, &numeric_coordinate_axes);
    let numeric_slot_bundles = discover_numeric_slot_bundles(&facts);
    let (matrix_compatibilities, matrix_compatibility_count) =
        discover_matrix_compatibilities(&facts);
    let matrix_compatibilities_truncated = matrix_compatibility_count > matrix_compatibilities.len();
    let (scale_pairs, invalid_scale_pair_count) = discover_scale_pairs(index);
    let status = if facts.is_empty() {
        "unknown"
    } else if invalid_scale_pair_count > 0 {
        "partial"
    } else {
        "partial"
    };
    WeightDiscovery {
        schema: crate::schema::SCHEMA_WEIGHT_DISCOVERY.to_string(),
        origin: index.origin.clone(),
        kind: index.kind.clone(),
        tensor_count: facts.len(),
        shape_elements,
        shape_cohorts,
        repeated_groups,
        numeric_slot_bundles,
        numeric_coordinate_axes,
        axis_cardinality_matches,
        matrix_compatibilities,
        matrix_compatibility_count,
        matrix_compatibilities_truncated,
        scale_pairs,
        invalid_scale_pair_count,
        status: status.to_string(),
        limitations: vec![
            "shape cohorts and repeated path slots are index-level candidates, not confirmed module roles".into(),
            "tensor names are locators and grouping hints; names alone do not establish mathematical roles".into(),
            "an index without a compute graph cannot establish forward topology, expert usage or model behavior".into(),
        ],
    }
}

fn numeric_path_slot(name: &str) -> (String, Vec<u64>) {
    let mut ids = Vec::new();
    let mut parts = Vec::new();
    for part in name.split('.') {
        if let Ok(value) = part.parse::<u64>() {
            ids.push(value);
            parts.push("#".to_string());
        } else {
            parts.push(part.to_string());
        }
    }
    (parts.join("."), ids)
}

fn discover_numeric_coordinate_axes(facts: &[TensorFact<'_>]) -> Vec<NumericCoordinateAxis> {
    let mut values: BTreeMap<(String, usize), BTreeSet<u64>> = BTreeMap::new();
    for fact in facts {
        let (slot, coordinates) = numeric_path_slot(fact.name);
        let prefix = slot
            .split('.')
            .take_while(|part| *part != "#")
            .collect::<Vec<_>>()
            .join(".");
        for (position, value) in coordinates.into_iter().enumerate() {
            values.entry((prefix.clone(), position)).or_default().insert(value);
        }
    }
    values
        .into_iter()
        .filter_map(|((path_slot, position), values)| {
            let minimum = *values.iter().next()?;
            let maximum = *values.iter().next_back()?;
            let span = maximum.saturating_sub(minimum).saturating_add(1);
            Some(NumericCoordinateAxis {
                path_slot,
                position,
                distinct_values: values.len(),
                minimum,
                maximum,
                contiguous: usize::try_from(span).ok() == Some(values.len()),
            })
        })
        .collect()
}

fn discover_axis_cardinality_matches(
    facts: &[TensorFact<'_>],
    coordinate_axes: &[NumericCoordinateAxis],
) -> Vec<AxisCardinalityMatch> {
    let mut shapes_by_slot: BTreeMap<String, BTreeSet<Vec<i64>>> = BTreeMap::new();
    for fact in facts {
        let (slot, _) = numeric_path_slot(fact.name);
        let path_slot = slot
            .split('.')
            .take_while(|part| *part != "#")
            .collect::<Vec<_>>()
            .join(".");
        shapes_by_slot.entry(path_slot).or_default().insert(fact.shape.to_vec());
    }
    let mut matches = Vec::new();
    for coordinate in coordinate_axes {
        let cardinality = i64::try_from(coordinate.distinct_values).ok();
        let Some(cardinality) = cardinality else {
            continue;
        };
        let Some(distinct_shapes) = shapes_by_slot.get(&coordinate.path_slot) else {
            continue;
        };
        let shape_samples: Vec<Vec<i64>> = distinct_shapes
            .iter()
            .filter(|shape| shape.contains(&cardinality))
            .take(32)
            .cloned()
            .collect();
        if shape_samples.is_empty() {
            continue;
        }
        matches.push(AxisCardinalityMatch {
            coordinate_position: coordinate.position,
            path_slot: coordinate.path_slot.clone(),
            coordinate_cardinality: coordinate.distinct_values,
            dimension: cardinality,
            shape_count: shape_samples.len(),
            shape_samples,
            basis: "numeric path coordinate cardinality equals observed tensor dimension; candidate only".into(),
        });
    }
    matches
}

fn discover_numeric_slot_bundles(facts: &[TensorFact<'_>]) -> Vec<NumericSlotBundle> {
    let mut by_coordinate: BTreeMap<(String, Vec<u64>), Vec<&TensorFact<'_>>> = BTreeMap::new();
    for fact in facts {
        let (slot, coordinates) = numeric_path_slot(fact.name);
        if coordinates.is_empty() {
            continue;
        }
        let context = slot
            .split('.')
            .take_while(|part| *part != "#")
            .collect::<Vec<_>>()
            .join(".");
        by_coordinate.entry((context, coordinates)).or_default().push(fact);
    }
    let mut by_signature: BTreeMap<
        (String, usize, Vec<Vec<i64>>),
        Vec<(Vec<u64>, Vec<&TensorFact<'_>>)>,
    > = BTreeMap::new();
    for ((context, coordinates), tensors) in by_coordinate {
        let mut signature: Vec<Vec<i64>> = tensors.iter().map(|tensor| tensor.shape.to_vec()).collect();
        signature.sort();
        by_signature
            .entry((context, coordinates.len(), signature))
            .or_default()
            .push((coordinates, tensors));
    }
    by_signature
        .into_iter()
        .filter_map(|((path_slot, coordinate_rank, shape_signature), instances)| {
            if instances.len() < 2 {
                return None;
            }
            let tensor_counts: BTreeSet<usize> = instances.iter().map(|(_, tensors)| tensors.len()).collect();
            let shape_consistent = tensor_counts.len() == 1;
            let coordinate_samples = instances.iter().take(16).map(|(ids, _)| ids.clone()).collect();
            let tensor_samples = instances
                .iter()
                .take(8)
                .flat_map(|(_, tensors)| tensors.iter().take(4).map(|tensor| tensor.name.to_string()))
                .take(16)
                .collect();
            Some(NumericSlotBundle {
                path_slot,
                coordinate_rank,
                instances: instances.len(),
                shape_consistent,
                shape_signature,
                coordinate_samples,
                tensor_samples,
            })
        })
        .collect()
}

fn discover_matrix_compatibilities(
    facts: &[TensorFact<'_>],
) -> (Vec<MatrixCompatibility>, usize) {
    let mut matrix_counts: BTreeMap<Vec<i64>, usize> = BTreeMap::new();
    for fact in facts.iter().filter(|fact| fact.shape.len() == 2) {
        *matrix_counts.entry(fact.shape.to_vec()).or_default() += 1;
    }
    let shapes: Vec<(Vec<i64>, usize)> = matrix_counts.into_iter().collect();
    let mut by_first_axis: BTreeMap<i64, Vec<(Vec<i64>, usize)>> = BTreeMap::new();
    for (shape, count) in shapes {
        by_first_axis.entry(shape[0]).or_default().push((shape, count));
    }
    let mut compatible = Vec::new();
    let mut total = 0_usize;
    for (left_shape, left_count) in by_first_axis
        .values()
        .flat_map(|shapes| shapes.iter())
    {
        let Some(right_shapes) = by_first_axis.get(&left_shape[1]) else {
            continue;
        };
        total = total.saturating_add(right_shapes.len());
        for (right_shape, right_count) in right_shapes {
            if compatible.len() == 512 {
                break;
            }
            compatible.push(MatrixCompatibility {
                left_shape: left_shape.clone(),
                right_shape: right_shape.clone(),
                compatible: true,
                pair_count: left_count.saturating_mul(*right_count),
                basis: "shape-only contraction dimension equality; no graph edge asserted".into(),
            });
        }
    }
    (compatible, total)
}

fn discover_scale_pairs(index: &WeightIndex) -> (Vec<ScalePair>, usize) {
    let mut pairs = Vec::new();
    let mut invalid = 0;
    for (scale_name, scale_shape) in &index.tensors {
        let Some(base) = scale_name.strip_suffix(".scale") else {
            continue;
        };
        let weight_name = format!("{base}.weight");
        let Some(weight_shape) = index.tensors.get(&weight_name) else {
            invalid += 1;
            continue;
        };
        let compatible = weight_shape.len() == scale_shape.len()
            && !weight_shape.is_empty()
            && weight_shape.iter().zip(scale_shape).all(|(weight, scale)| {
                *weight > 0 && *scale > 0 && weight % scale == 0
            });
        if !compatible {
            invalid += 1;
        }
        pairs.push(ScalePair {
            scale: scale_name.clone(),
            weight: weight_name,
            weight_shape: weight_shape.clone(),
            scale_shape: scale_shape.clone(),
            shape_ratio: if compatible {
                weight_shape
                    .iter()
                    .zip(scale_shape)
                    .map(|(weight, scale)| weight / scale)
                    .collect()
            } else {
                Vec::new()
            },
            status: if compatible { "shape_compatible" } else { "shape_conflict" }.into(),
        });
    }
    (pairs, invalid)
}

#[cfg(test)]
mod tests;
