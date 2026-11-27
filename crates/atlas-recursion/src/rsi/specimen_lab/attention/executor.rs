//! Physical execution: logical heads address slots, slots own writable K/V.
//! Prefill projects the whole sequence first; incremental starts an empty cache
//! for each run and appends exactly one projected K and V per slot and token.

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::math::{attn_row, dot, finite};
use super::{AttentionCase, ParameterDtype};

/// Both K and V follow this mapping. Slot IDs are local to a materialization.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct Binding {
    /// Logical query head → writable physical K/V slot in this specimen.
    pub head_to_slot: Vec<usize>,
    /// Physical K/V slot → source row in the request's parent K/V projections.
    pub slot_to_parent: Vec<usize>,
}

impl Binding {
    pub(super) fn users(&self, slot: usize) -> Vec<usize> {
        self.head_to_slot
            .iter()
            .enumerate()
            .filter_map(|(h, &s)| (s == slot).then_some(h))
            .collect()
    }
}

/// Observations before and after the output projection for one causal position.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct PositionReading {
    /// All unprojected weighted V coordinates, [logical head][value coordinate].
    pub heads: Vec<Vec<f64>>,
    /// Individual head contributions after their respective output projections.
    pub contributions: Vec<f64>,
    /// Sum of contributions at this position.
    pub readout: f64,
}

impl PositionReading {
    fn difference(&self, other: &Self) -> Result<f64, String> {
        if self.heads.len() != other.heads.len()
            || self.contributions.len() != other.contributions.len()
        {
            return Err("cannot compare head traces on different axes".into());
        }
        let mut max = finite(self.readout - other.readout, "position readout difference")?.abs();
        for (a, b) in self.heads.iter().zip(&other.heads) {
            if a.len() != b.len() {
                return Err("cannot compare different value widths".into());
            }
            for (&x, &y) in a.iter().zip(b) {
                max = max.max(finite(x - y, "head coordinate difference")?.abs());
            }
        }
        for (&x, &y) in self.contributions.iter().zip(&other.contributions) {
            max = max.max(finite(x - y, "head readout difference")?.abs());
        }
        Ok(max)
    }
}

/// Both trajectories come from independent cache lifetimes; row t sees only
/// keys/values 0 through t. Counts are live scalar KV entries, not allocator bytes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct ForwardTrace {
    /// All causal rows with offline projection of the whole input.
    pub full: Vec<PositionReading>,
    /// All rows from a fresh append-only physical KV cache.
    pub incremental: Vec<PositionReading>,
    /// After each token, actual lengths of all cached K and V vectors summed.
    pub cached_kv_elements: Vec<usize>,
    /// Maximum discrepancy including unprojected heads and projected readouts.
    pub full_vs_incremental_max_abs: f64,
}

fn rows_difference(a: &[PositionReading], b: &[PositionReading]) -> Result<f64, String> {
    if a.is_empty() || a.len() != b.len() {
        return Err("incompatible causal trajectories".into());
    }
    let mut max: f64 = 0.0;
    for (x, y) in a.iter().zip(b) {
        max = max.max(x.difference(y)?);
    }
    Ok(max)
}

impl ForwardTrace {
    pub(super) fn difference(&self, other: &Self) -> Result<f64, String> {
        Ok(rows_difference(&self.full, &other.full)?
            .max(rows_difference(&self.incremental, &other.incremental)?))
    }
}

/// A write to an independent child (baseline weights are never mutated).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct SlotWrite {
    /// Physical slot in the edited model.
    pub slot: usize,
    /// Value coordinate of the edited V projection coefficient.
    pub coordinate: usize,
    /// Stored baseline coefficient.
    pub before: f64,
    /// Stored edited coefficient, including the requested storage rounding.
    pub after: f64,
}

/// A fully executed child and differences from its own unedited baseline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct EditReading {
    /// Physical writes (includes rounded-away and explicitly zero edits).
    pub writes: Vec<SlotWrite>,
    /// The child's raw full and cached output at every position.
    pub forward: ForwardTrace,
    /// Unprojected per-head difference at the edited value coordinate and query position.
    pub head_delta: Vec<f64>,
    /// Difference in each head's contribution after projection, at the selected position.
    pub contribution_delta: Vec<f64>,
    /// Difference in total readout at the selected position (child − own baseline).
    pub readout_delta: f64,
    /// Heads whose unprojected coordinate actually moved by more than abs_tolerance.
    pub changed_heads: Vec<usize>,
    /// Whether |readout_delta| exceeds abs_tolerance. Cancellation is not a missing readout.
    pub nonzero_readout: bool,
}

#[derive(Clone)]
struct KvSlot {
    k: Vec<f64>,
    v: Vec<f64>,
}

pub(super) struct Common {
    q: Vec<Vec<f64>>,
    out: Vec<Vec<f64>>,
}

#[derive(Clone)]
pub(super) struct Model {
    pub(super) binding: Binding,
    slots: Vec<KvSlot>,
}

fn store_rows(rows: &[Vec<f64>], dtype: ParameterDtype) -> Result<Vec<Vec<f64>>, String> {
    rows.iter()
        .map(|r| r.iter().map(|&x| dtype.store(x)).collect())
        .collect()
}

pub(super) fn twins(
    s: &AttentionCase,
    group_size: usize,
) -> Result<(Common, Model, Model), String> {
    let common = Common {
        q: store_rows(&s.query, s.parameter_dtype)?,
        out: store_rows(&s.readout, s.parameter_dtype)?,
    };
    let keys = store_rows(&s.key, s.parameter_dtype)?;
    let values = store_rows(&s.value, s.parameter_dtype)?;
    let slots: Vec<_> = keys
        .into_iter()
        .zip(values)
        .map(|(k, v)| KvSlot { k, v })
        .collect();
    let parents: Vec<_> = (0..s.query.len()).map(|h| h / group_size).collect();
    let shared = Model {
        binding: Binding {
            head_to_slot: parents.clone(),
            slot_to_parent: (0..slots.len()).collect(),
        },
        slots,
    };
    let expanded = Model {
        slots: parents.iter().map(|&g| shared.slots[g].clone()).collect(),
        binding: Binding {
            head_to_slot: (0..parents.len()).collect(),
            slot_to_parent: parents,
        },
    };
    Ok((common, shared, expanded))
}

// Flat position-major vectors per physical slot; this is memory actually appended
// to, not a replicated list of per-head slices or a computed compression estimate.
#[derive(Clone, Default)]
struct CacheSlot {
    keys: Vec<f64>,
    values: Vec<f64>,
}

fn project(x: f64, weight: &[f64], what: &str) -> Result<Vec<f64>, String> {
    weight.iter().map(|w| finite(x * w, what)).collect()
}

impl Model {
    fn append(&self, cache: &mut [CacheSlot], x: f64) -> Result<(), String> {
        for (dst, slot) in cache.iter_mut().zip(&self.slots) {
            dst.keys.extend(project(x, &slot.k, "K projection")?);
            dst.values.extend(project(x, &slot.v, "V projection")?);
        }
        Ok(())
    }

    fn row(
        &self,
        common: &Common,
        cache: &[CacheSlot],
        x: f64,
        count: usize,
    ) -> Result<PositionReading, String> {
        let mut heads = Vec::with_capacity(common.q.len());
        let mut contributions = Vec::with_capacity(common.q.len());
        for (h, &slot) in self.binding.head_to_slot.iter().enumerate() {
            let q = project(x, &common.q[h], "Q projection")?;
            let value_width = self.slots[slot].v.len();
            let k_end = count.checked_mul(q.len()).ok_or("K prefix size overflow")?;
            let v_end = count
                .checked_mul(value_width)
                .ok_or("V prefix size overflow")?;
            let keys = cache[slot].keys.get(..k_end).ok_or("incomplete K prefix")?;
            let values = cache[slot]
                .values
                .get(..v_end)
                .ok_or("incomplete V prefix")?;
            let probabilities = attn_row(q, keys, count)
                .map_err(|e| format!("position {}, head {h}: {e}", count - 1))?;
            let mut vector = vec![0.0; value_width];
            for (p, v) in probabilities
                .into_iter()
                .zip(values.chunks_exact(value_width))
            {
                for (sum, &value) in vector.iter_mut().zip(v) {
                    *sum += p * value;
                }
            }
            contributions.push(dot(&common.out[h], &vector, "output projection")?);
            heads.push(vector);
        }
        let readout = finite(contributions.iter().sum(), "sum of projected heads")?;
        Ok(PositionReading {
            heads,
            contributions,
            readout,
        })
    }

    pub(super) fn run(&self, common: &Common, input: &[f64]) -> Result<ForwardTrace, String> {
        let mut offline = vec![CacheSlot::default(); self.slots.len()];
        for &x in input {
            self.append(&mut offline, x)?;
        }
        let full: Vec<_> = input
            .iter()
            .enumerate()
            .map(|(t, &x)| self.row(common, &offline, x, t + 1))
            .collect::<Result<_, _>>()?;
        let mut cache = vec![CacheSlot::default(); self.slots.len()];
        let mut incremental = Vec::with_capacity(input.len());
        let mut cached_kv_elements = Vec::with_capacity(input.len());
        for (t, &x) in input.iter().enumerate() {
            self.append(&mut cache, x)?;
            incremental.push(self.row(common, &cache, x, t + 1)?);
            let elements = cache
                .iter()
                .try_fold(0usize, |n, s| {
                    n.checked_add(s.keys.len())?.checked_add(s.values.len())
                })
                .ok_or("KV cache element count overflow")?;
            cached_kv_elements.push(elements);
        }
        let full_vs_incremental_max_abs = rows_difference(&full, &incremental)?;
        Ok(ForwardTrace {
            full,
            incremental,
            cached_kv_elements,
            full_vs_incremental_max_abs,
        })
    }

    pub(super) fn edit(
        &self,
        s: &AttentionCase,
        common: &Common,
        baseline: &ForwardTrace,
        slots: &[usize],
    ) -> Result<EditReading, String> {
        let mut child = self.clone();
        let mut writes = Vec::new();
        for &slot in slots {
            let coefficient = &mut child.slots[slot].v[s.edit_coordinate];
            let before = *coefficient;
            let after = s.parameter_dtype.store(before + s.edit_delta)?;
            *coefficient = after;
            writes.push(SlotWrite {
                slot,
                coordinate: s.edit_coordinate,
                before,
                after,
            });
        }
        let forward = child.run(common, &s.input)?;
        let a = &forward.full[s.position];
        let b = &baseline.full[s.position];
        let head_delta = a
            .heads
            .iter()
            .zip(&b.heads)
            .map(|(x, y)| {
                finite(
                    x[s.edit_coordinate] - y[s.edit_coordinate],
                    "per-head edit difference",
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let contribution_delta = a
            .contributions
            .iter()
            .zip(&b.contributions)
            .map(|(x, y)| finite(x - y, "projected head edit difference"))
            .collect::<Result<_, _>>()?;
        let readout_delta = finite(a.readout - b.readout, "edited readout minus baseline")?;
        let changed_heads = head_delta
            .iter()
            .enumerate()
            .filter_map(|(h, dx)| (dx.abs() > s.abs_tolerance).then_some(h))
            .collect();
        Ok(EditReading {
            writes,
            forward,
            head_delta,
            contribution_delta,
            readout_delta,
            changed_heads,
            nonzero_readout: readout_delta.abs() > s.abs_tolerance,
        })
    }
}
