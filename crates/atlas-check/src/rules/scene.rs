//! scene 的语义检查与产物反推。

use std::collections::BTreeSet;

use super::*;

/// 实例不能是零尺寸（体积 ∝ 参数量，零体积的块在场景里画不出来）。
pub(crate) fn check_scene_instance_scale(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let instances = match artifact.get("instances").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    for (index, instance) in instances.iter().enumerate() {
        let scale = match instance
            .get("transform")
            .and_then(|transform| transform.get("scale"))
            .and_then(|value| value.as_array())
        {
            Some(list) => list,
            None => continue,
        };
        for (dim, component) in scale.iter().enumerate() {
            let size = match component.as_f64() {
                Some(size) => size,
                None => continue,
            };
            // NaN 也会被这一条抓住（NaN <= 0 为假，另由 is_finite 兜住）。
            if size <= 0.0 || !size.is_finite() {
                out.push(violation(
                    ID_INSTANCE_SCALE,
                    TH_INSTANCE_SCALE,
                    FIX_INSTANCE_SCALE,
                    &format!("instances[{index}].transform.scale[{dim}] = {size}"),
                ));
            }
        }
    }
    out
}

/// 逐层场的 layer_ids 长度必须等于 values 长度。
pub(crate) fn check_scene_field_layer_ids(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let fields = match artifact.get("fields").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    for (index, field) in fields.iter().enumerate() {
        let layer_ids = match field.get("layer_ids").and_then(|value| value.as_array()) {
            Some(list) => list,
            None => continue,
        };
        let values = match field.get("values").and_then(|value| value.as_array()) {
            Some(list) => list,
            None => continue,
        };
        if layer_ids.len() != values.len() {
            out.push(violation(
                ID_FIELD_LAYER_IDS,
                TH_FIELD_LAYER_IDS,
                FIX_FIELD_LAYER_IDS,
                &format!(
                    "fields[{index}]，layer_ids {} 个，values {} 个",
                    layer_ids.len(),
                    values.len()
                ),
            ));
        }
    }
    out
}

/// 边的端点必须指向真实存在的实例（引用完整性）。
pub(crate) fn check_scene_edge_endpoints(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let instances = match artifact.get("instances").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    let ids: BTreeSet<&str> = instances
        .iter()
        .filter_map(|instance| instance.get("id").and_then(|value| value.as_str()))
        .collect();
    let edges = match artifact.get("edges").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    for (index, edge) in edges.iter().enumerate() {
        for key in ["from", "to"] {
            let target = match edge.get(key).and_then(|value| value.as_str()) {
                Some(id) => id,
                None => continue,
            };
            if !ids.contains(target) {
                out.push(violation(
                    ID_EDGE_ENDPOINT,
                    TH_EDGE_ENDPOINT,
                    FIX_EDGE_ENDPOINT,
                    &format!("edges[{index}].{key} = {target}"),
                ));
            }
        }
    }
    out
}

/// 实例的轴对齐包围盒。
#[derive(Debug, Clone, Copy)]
struct Aabb {
    /// 各维最小角。
    min: [f64; 3],
    /// 各维最大角。
    max: [f64; 3],
}

impl Aabb {
    /// 从实例的 transform 重新算包围盒。
    fn from_instance(instance: &Value) -> Option<Aabb> {
        let transform = instance.get("transform")?;
        let position = transform.get("position")?.as_array()?;
        let scale = transform.get("scale")?.as_array()?;
        if position.len() != 3 || scale.len() != 3 {
            return None;
        }
        let mut min = [0.0f64; 3];
        let mut max = [0.0f64; 3];
        for dim in 0..3 {
            let center = position[dim].as_f64()?;
            let half = scale[dim].as_f64()?.abs() / 2.0;
            min[dim] = center - half;
            max[dim] = center + half;
        }
        Some(Aabb { min, max })
    }

    /// 包围盒体积。
    fn volume(&self) -> f64 {
        let dx = (self.max[0] - self.min[0]).max(0.0);
        let dy = (self.max[1] - self.min[1]).max(0.0);
        let dz = (self.max[2] - self.min[2]).max(0.0);
        dx * dy * dz
    }

    /// 与另一个包围盒的重叠体积。
    fn overlap_volume(&self, other: &Aabb) -> f64 {
        let mut volume = 1.0f64;
        for dim in 0..3 {
            let low = self.min[dim].max(other.min[dim]);
            let high = self.max[dim].min(other.max[dim]);
            volume *= (high - low).max(0.0);
        }
        volume
    }
}

/// 重新算实例包围盒：重叠就是画糊了。
pub(crate) fn infer_scene_bbox_overlap(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let instances = match artifact.get("instances").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    let boxes: Vec<Option<Aabb>> = instances.iter().map(Aabb::from_instance).collect();
    for i in 0..boxes.len() {
        for j in (i + 1)..boxes.len() {
            let (left, right) = match (boxes[i], boxes[j]) {
                (Some(left), Some(right)) => (left, right),
                _ => continue,
            };
            let smaller = left.volume().min(right.volume());
            if smaller <= 0.0 {
                continue;
            }
            let ratio = left.overlap_volume(&right) / smaller;
            if ratio > 0.01 {
                out.push(violation(
                    ID_BBOX,
                    TH_BBOX,
                    FIX_BBOX,
                    &format!(
                        "instances[{i}] × instances[{j}]，重叠占比 {:.1}%",
                        ratio * 100.0
                    ),
                ));
            }
        }
    }
    out
}

/// 重新算：每个实例都得出现在某条边的端点上（边的端点集合要与实例 id 集合对得上）。
pub(crate) fn infer_scene_edge_coverage(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let instances = match artifact.get("instances").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    let ids: Vec<&str> = instances
        .iter()
        .filter_map(|instance| instance.get("id").and_then(|value| value.as_str()))
        .collect();
    if ids.is_empty() {
        return out;
    }
    let mut touched: BTreeSet<&str> = BTreeSet::new();
    if let Some(edges) = artifact.get("edges").and_then(|value| value.as_array()) {
        for edge in edges {
            for key in ["from", "to"] {
                if let Some(target) = edge.get(key).and_then(|value| value.as_str()) {
                    touched.insert(target);
                }
            }
        }
    }
    for id in ids {
        if !touched.contains(id) {
            out.push(violation(
                ID_COVERAGE,
                TH_COVERAGE,
                FIX_COVERAGE,
                &format!("instances 里的 {id} 没有被任何边引用"),
            ));
        }
    }
    out
}

/// 重新算：声明的层数必须覆盖实例里实际出现的层。
pub(crate) fn infer_scene_depth(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let declared = match artifact
        .get("timeline")
        .and_then(|timeline| timeline.get("depth"))
        .and_then(|depth| depth.get("n_layers"))
        .and_then(|value| value.as_u64())
    {
        Some(n) => n,
        None => return out,
    };
    let instances = match artifact.get("instances").and_then(|value| value.as_array()) {
        Some(list) => list,
        None => return out,
    };
    let max_layer = instances
        .iter()
        .filter_map(|instance| instance.get("layer").and_then(|value| value.as_u64()))
        .max();
    let actual = match max_layer {
        Some(layer) => layer + 1,
        None => return out,
    };
    if actual > declared {
        out.push(violation(
            ID_DEPTH,
            TH_DEPTH,
            FIX_DEPTH,
            &format!("timeline.depth.n_layers = {declared}，实例里出现到第 {actual} 层"),
        ));
    }
    out
}

/// 重新数：n_bundles 声明值必须等于 bundles 实际条目数。
pub(crate) fn infer_snapshot_n_bundles(artifact: &Value) -> Vec<Violation> {
    let mut out = Vec::new();
    let declared = match artifact.get("n_bundles").and_then(|value| value.as_u64()) {
        Some(n) => n,
        None => return out,
    };
    let actual = match artifact.get("bundles").and_then(|value| value.as_object()) {
        Some(map) => map.len() as u64,
        None => return out,
    };
    if declared != actual {
        out.push(violation(
            ID_N_BUNDLES,
            TH_N_BUNDLES,
            FIX_N_BUNDLES,
            &format!("n_bundles = {declared}，bundles 实际 {actual} 条"),
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// 字节工具
// ---------------------------------------------------------------------------
