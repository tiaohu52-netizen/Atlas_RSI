//! Generic, caller-supplied dense tensor-map merging; this module does not load models.

use std::collections::{BTreeMap, BTreeSet};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// A dense tensor represented by an explicit shape and row-major values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct DenseTensor {
    /// Tensor dimensions. Scalars use an empty shape and one value.
    pub shape: Vec<usize>,
    /// Row-major finite values; length must equal the shape product.
    pub values: Vec<f64>,
}

/// Named tensors supplied by the caller; names have no model-specific meaning.
pub type TensorMap = BTreeMap<String, DenseTensor>;

/// Caller-supplied parameter map with a stable task identifier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct NamedTensorMap {
    /// Caller-chosen identifier.
    pub id: String,
    /// Explicit tensor key/value map.
    pub tensors: TensorMap,
}

/// A task vector, defined as task parameters minus the shared base parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskVector {
    /// Caller-chosen task identifier.
    pub id: String,
    /// Dense per-key parameter delta.
    pub tensors: TensorMap,
}

/// Status for computations which may be undefined on empty or zero-norm inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MergeStatus {
    /// A numeric result was produced.
    Computed,
    /// There were no input maps or no comparable task pairs.
    EmptyInput,
    /// A required norm or normalization denominator was zero.
    ZeroNorm,
    /// DARE drop probability one removes every value and cannot be rescaled.
    DropAll,
}

/// Result of an operation that may produce no tensor map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MergeResult {
    /// Output map, absent when the operation is undefined.
    pub tensors: Option<TensorMap>,
    /// Computation status.
    pub status: MergeStatus,
}

/// Result of a scalar metric; undefined values are represented by `None`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct MetricResult {
    /// Metric value, absent when undefined.
    pub value: Option<f64>,
    /// Computation status.
    pub status: MergeStatus,
}

/// Pairwise metrics among explicit task vectors.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TaskVectorMetrics {
    /// Mean fraction of coordinates where pair signs agree; zero coordinates are excluded.
    pub sign_agreement: MetricResult,
    /// Mean cosine similarity over non-zero task-vector pairs.
    pub cosine_similarity: MetricResult,
    /// Mean interference, defined per pair as `1 - cosine_similarity`.
    pub interference: MetricResult,
}

/// A task vector and its coefficient for [`weighted_soup`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct WeightedTask {
    /// Vector being merged.
    pub task: TaskVector,
    /// Finite nonnegative coefficient; coefficients are normalized by their sum.
    pub weight: f64,
}

/// Validate map key sets, shapes, element counts and finite values.
pub fn validate_tensor_maps(maps: &[&TensorMap]) -> Result<(), String> {
    if maps.is_empty() {
        return Err("at least one tensor map is required".into());
    }
    let keys: BTreeSet<&str> = maps[0].keys().map(String::as_str).collect();
    for (map_index, map) in maps.iter().enumerate() {
        if map.keys().map(String::as_str).collect::<BTreeSet<_>>() != keys {
            return Err(format!("tensor map {map_index} has a different key set"));
        }
        for (key, tensor) in *map {
            let expected = tensor.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| format!("tensor {key:?} shape size overflows"))?;
            if tensor.values.len() != expected {
                return Err(format!("tensor {key:?} has {} values, expected {expected}", tensor.values.len()));
            }
            if tensor.values.iter().any(|v| !v.is_finite()) {
                return Err(format!("tensor {key:?} contains a non-finite value"));
            }
        }
    }
    for key in &keys {
        let shape = &maps[0][*key].shape;
        if maps.iter().skip(1).any(|map| &map[*key].shape != shape) {
            return Err(format!("tensor {key:?} has inconsistent shapes"));
        }
    }
    Ok(())
}

/// Construct explicit task vectors as task parameters minus base parameters.
pub fn build_task_vectors(base: &TensorMap, tasks: &[NamedTensorMap]) -> Result<Vec<TaskVector>, String> {
    if tasks.is_empty() { return Ok(Vec::new()); }
    if map_has_no_values(base) || tasks.iter().any(|task| map_has_no_values(&task.tensors)) {
        return Err("base and task maps must contain values".into());
    }
    let mut maps = Vec::with_capacity(tasks.len() + 1);
    maps.push(base);
    maps.extend(tasks.iter().map(|task| &task.tensors));
    validate_tensor_maps(&maps)?;
    let mut ids = BTreeSet::new();
    let mut output = Vec::with_capacity(tasks.len());
    for task in tasks {
        if task.id.trim().is_empty() || !ids.insert(task.id.as_str()) {
            return Err("task identifiers must be nonempty and unique".into());
        }
        let tensors = base.iter().map(|(key, b)| {
            let values = task.tensors[key].values.iter().zip(&b.values).map(|(v, base)| v - base).collect();
            (key.clone(), DenseTensor { shape: b.shape.clone(), values })
        }).collect();
        output.push(TaskVector { id: task.id.clone(), tensors });
    }
    if output.iter().flat_map(|t| t.tensors.values()).flat_map(|t| &t.values).any(|v| !v.is_finite()) {
        return Err("task vector subtraction overflowed".into());
    }
    Ok(output)
}

/// Merge vectors by normalized nonnegative weighted average.
pub fn weighted_soup(tasks: &[WeightedTask]) -> Result<MergeResult, String> {
    if tasks.is_empty() { return Ok(empty_result(MergeStatus::EmptyInput)); }
    if tasks.iter().any(|t| !t.weight.is_finite() || t.weight < 0.0) {
        return Err("weights must be finite and nonnegative".into());
    }
    let maps: Vec<&TensorMap> = tasks.iter().map(|t| &t.task.tensors).collect();
    validate_tensor_maps(&maps)?;
    if maps.iter().any(|map| map_has_no_values(map)) { return Ok(empty_result(MergeStatus::EmptyInput)); }
    let total: f64 = tasks.iter().map(|t| t.weight).sum();
    if !total.is_finite() { return Err("weight sum is non-finite".into()); }
    if total == 0.0 { return Ok(empty_result(MergeStatus::ZeroNorm)); }
    checked_result(merge_weighted(tasks, total))
}

/// Dense TIES merge: retain each task's largest-magnitude fraction, elect the
/// coordinate sign by retained magnitude, then average agreeing values only.
pub fn ties_dense(tasks: &[TaskVector], density: f64) -> Result<MergeResult, String> {
    if !density.is_finite() || !(0.0..=1.0).contains(&density) {
        return Err("TIES density must be finite and in [0,1]".into());
    }
    if tasks.is_empty() { return Ok(empty_result(MergeStatus::EmptyInput)); }
    let maps: Vec<&TensorMap> = tasks.iter().map(|t| &t.tensors).collect();
    validate_tensor_maps(&maps)?;
    if maps.iter().any(|map| map_has_no_values(map)) { return Ok(empty_result(MergeStatus::EmptyInput)); }
    let mut sparse = Vec::with_capacity(tasks.len());
    for task in tasks {
        let mut retained = task.tensors.iter().flat_map(|(k, t)| t.values.iter().enumerate().map(move |(i,v)| ((k.clone(),i),v.abs()))).collect::<Vec<_>>();
        retained.sort_by(|a,b| b.1.total_cmp(&a.1));
        let count = ((retained.len() as f64 * density).ceil() as usize).min(retained.len());
        let selected: BTreeSet<(String,usize)> = retained.into_iter().take(count).map(|x| x.0).collect();
        sparse.push(selected);
    }
    let tensors = maps[0].iter().map(|(key, template)| {
        let values = (0..template.values.len()).map(|i| {
            let votes: f64 = tasks.iter().enumerate().map(|(t,task)| if sparse[t].contains(&(key.clone(),i)) { task.tensors[key].values[i] } else { 0.0 }).sum();
            let mut sum = 0.0; let mut n = 0usize;
            for (t,task) in tasks.iter().enumerate() {
                let value = task.tensors[key].values[i];
                if votes != 0.0 && sparse[t].contains(&(key.clone(),i)) && (value == 0.0 || value.is_sign_positive() == votes.is_sign_positive()) { sum += value; n += 1; }
            }
            if n == 0 { 0.0 } else { sum / n as f64 }
        }).collect();
        (key.clone(), DenseTensor { shape: template.shape.clone(), values })
    }).collect::<TensorMap>();
    checked_result(tensors)
}

/// DARE drop-and-rescale using a deterministic seeded SplitMix64 stream.
/// `p=0` is identity; `p=1` is explicitly reported as `DropAll`.
pub fn dare(task: &TaskVector, drop_probability: f64, seed: u64) -> Result<MergeResult, String> {
    if !drop_probability.is_finite() || !(0.0..=1.0).contains(&drop_probability) {
        return Err("DARE drop_probability must be finite and in [0,1]".into());
    }
    validate_tensor_maps(&[&task.tensors])?;
    if map_has_no_values(&task.tensors) { return Ok(empty_result(MergeStatus::EmptyInput)); }
    if drop_probability == 1.0 { return Ok(empty_result(MergeStatus::DropAll)); }
    let scale = 1.0 / (1.0 - drop_probability);
    let mut state = seed;
    let tensors = task.tensors.iter().map(|(key,tensor)| {
        let values = tensor.values.iter().map(|v| {
            let keep = next_unit(&mut state) >= drop_probability;
            if keep { v * scale } else { 0.0 }
        }).collect();
        (key.clone(), DenseTensor { shape: tensor.shape.clone(), values })
    }).collect();
    checked_result(tensors)
}

/// Compute mean pairwise sign agreement, cosine similarity, and interference.
pub fn task_vector_metrics(tasks: &[TaskVector]) -> Result<TaskVectorMetrics, String> {
    if tasks.is_empty() { return Ok(metrics_status(MergeStatus::EmptyInput)); }
    let maps: Vec<&TensorMap> = tasks.iter().map(|t| &t.tensors).collect();
    validate_tensor_maps(&maps)?;
    if maps.iter().any(|map| map_has_no_values(map)) { return Ok(metrics_status(MergeStatus::EmptyInput)); }
    if tasks.len() < 2 { return Ok(metrics_status(MergeStatus::EmptyInput)); }
    let mut signs = Vec::new(); let mut cosines = Vec::new();
    for i in 0..tasks.len() { for j in i+1..tasks.len() {
        let mut dot=0.0; let mut aa=0.0; let mut bb=0.0; let mut agrees=0usize; let mut compared=0usize;
        for (key,a) in &tasks[i].tensors { for (x,y) in a.values.iter().zip(&tasks[j].tensors[key].values) {
            dot += x*y; aa += x*x; bb += y*y;
            if *x != 0.0 && *y != 0.0 { compared += 1; if x.is_sign_positive() == y.is_sign_positive() { agrees += 1; } }
        }}
        if !dot.is_finite() || !aa.is_finite() || !bb.is_finite() {
            return Err("task-vector metric accumulation overflowed".into());
        }
        if compared > 0 { signs.push(agrees as f64 / compared as f64); }
        let denom = (aa*bb).sqrt();
        if denom.is_finite() && denom > 0.0 { cosines.push((dot/denom).clamp(-1.0,1.0)); }
    }}
    let sign = mean_metric(&signs); let cosine = mean_metric(&cosines);
    let interference = match cosine.value { Some(v) => MetricResult { value: Some(1.0-v), status: MergeStatus::Computed }, None => cosine.clone() };
    Ok(TaskVectorMetrics { sign_agreement: sign, cosine_similarity: cosine, interference })
}

fn map_has_no_values(map: &TensorMap) -> bool {
    map.is_empty() || map.values().all(|tensor| tensor.values.is_empty())
}
fn mean_metric(values: &[f64]) -> MetricResult {
    if values.is_empty() { MetricResult { value: None, status: MergeStatus::ZeroNorm } }
    else { MetricResult { value: Some(values.iter().sum::<f64>() / values.len() as f64), status: MergeStatus::Computed } }
}
fn metrics_status(status: MergeStatus) -> TaskVectorMetrics {
    let item = MetricResult { value: None, status };
    TaskVectorMetrics { sign_agreement: item.clone(), cosine_similarity: item.clone(), interference: item }
}
fn empty_result(status: MergeStatus) -> MergeResult { MergeResult { tensors: None, status } }
fn checked_result(tensors: TensorMap) -> Result<MergeResult, String> {
    if tensors.values().flat_map(|t| &t.values).any(|v| !v.is_finite()) { return Err("merge produced a non-finite value".into()); }
    Ok(MergeResult { tensors: Some(tensors), status: MergeStatus::Computed })
}
fn merge_weighted(tasks: &[WeightedTask], total: f64) -> TensorMap {
    let template = &tasks[0].task.tensors;
    template.iter().map(|(key,tensor)| {
        let values = (0..tensor.values.len()).map(|i| tasks.iter().map(|t| t.weight * t.task.tensors[key].values[i]).sum::<f64>() / total).collect();
        (key.clone(), DenseTensor { shape: tensor.shape.clone(), values })
    }).collect()
}
fn next_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9e3779b97f4a7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^= z >> 31;
    (z >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
}

#[cfg(test)]
mod tests;
