//! Target catalog and experiment-level intervention resolution.

use serde::{Deserialize, Serialize};

use atlas_space::geometry::{InterventionGeometry, ResolvedInterventionSpec, ResolvedSlice};

use crate::{AblateTarget, AblateTargetKind, ExploreError, Primitive, Result, TargetSelector};

/// 可消融对象的目录：模型里到底有哪些层 / 头 / 模块。
///
/// 短 id 约定：层 `L12`、头 `L12H3`、模块 `mlp.0`。
/// 目录的来源是模型自己的声明或既有探针的轴标签（PROTOCOL §1.3 不变量 3）。
/// 附带几何时，`resolve_interventions()` 能把实验级目标解析成执行级
/// `(module, slice, where)`；没有几何就明确报缺，不猜宽度。
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TargetCatalog {
    /// 层 id。
    pub layers: Vec<String>,
    /// 头 id。
    pub heads: Vec<String>,
    /// 模块 id。
    pub modules: Vec<String>,
    /// 可选的结构几何（来自 `atlas.intervention_geometry/1`）。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub geometry: Option<InterventionGeometry>,
}

impl TargetCatalog {
    /// 建目录（去重、排序）。
    pub fn new(layers: Vec<String>, heads: Vec<String>, modules: Vec<String>) -> Self {
        Self {
            layers: tidy_ids(layers),
            heads: tidy_ids(heads),
            modules: tidy_ids(modules),
            geometry: None,
        }
    }

    /// 由结构几何建立目录；id 列表从几何推出。
    pub fn from_geometry(geometry: InterventionGeometry) -> Self {
        let mut layers = Vec::new();
        let mut heads = Vec::new();
        let mut modules = Vec::new();
        for layer in &geometry.layers {
            layers.push(format!("L{}", layer.index));
            modules.push(layer.path.clone());
            if let Some(module) = &layer.mlp {
                modules.push(module.id.clone());
                modules.push(module.path.clone());
            }
            if let Some(attention) = &layer.attention {
                modules.push(attention.module.clone());
                if let Some(o_proj) = &attention.o_proj {
                    modules.push(o_proj.clone());
                }
                if let Some(n_heads) = attention.n_heads {
                    for head in 0..n_heads {
                        heads.push(format!("L{}H{}", layer.index, head));
                    }
                }
            }
        }
        for module in &geometry.modules {
            modules.push(module.id.clone());
            modules.push(module.path.clone());
        }
        Self {
            layers: tidy_ids(layers),
            heads: tidy_ids(heads),
            modules: tidy_ids(modules),
            geometry: Some(geometry),
        }
    }

    /// Attach geometry to an existing id catalog.
    pub fn with_geometry(mut self, geometry: InterventionGeometry) -> Self {
        let extra = Self::from_geometry(geometry.clone());
        self.layers = tidy_ids(self.layers.into_iter().chain(extra.layers).collect());
        self.heads = tidy_ids(self.heads.into_iter().chain(extra.heads).collect());
        self.modules = tidy_ids(self.modules.into_iter().chain(extra.modules).collect());
        self.geometry = Some(geometry);
        self
    }

    /// Attached geometry, if any.
    pub fn geometry(&self) -> Option<&InterventionGeometry> {
        self.geometry.as_ref()
    }

    /// 某类别下的所有 id。
    pub fn ids(&self, kind: AblateTargetKind) -> &[String] {
        match kind {
            AblateTargetKind::Layer => &self.layers,
            AblateTargetKind::Head => &self.heads,
            AblateTargetKind::Module => &self.modules,
        }
    }

    /// 某类别下是否存在这个 id。
    pub fn contains(&self, kind: AblateTargetKind, id: &str) -> bool {
        self.ids(kind).iter().any(|known| known.as_str() == id)
    }

    /// 已知名单（报错信息用，最多列 8 个）。
    pub fn known_summary(&self, kind: AblateTargetKind) -> String {
        let ids = self.ids(kind);
        let shown: Vec<&str> = ids.iter().take(8).map(|s| s.as_str()).collect();
        let kind_label = match kind {
            AblateTargetKind::Layer => "层",
            AblateTargetKind::Head => "头",
            AblateTargetKind::Module => "模块",
        };
        let list = if shown.is_empty() {
            "（空）".to_string()
        } else {
            shown.join(", ")
        };
        format!("已知{kind_label}：{list}（共 {} 个）", ids.len())
    }

    /// 把目标展开成具体的 id 列表。
    fn resolve(&self, target: &AblateTarget) -> Result<Vec<String>> {
        match &target.selector {
            TargetSelector::Exact { id } => Ok(vec![id.clone()]),
            TargetSelector::Range { start, end } => {
                let (start_prefix, start_num) = split_trailing_number(start);
                let (end_prefix, end_num) = split_trailing_number(end);
                if start_prefix != end_prefix || start_num > end_num {
                    return Err(ExploreError::InvalidAblateRange {
                        start: start.clone(),
                        end: end.clone(),
                    });
                }
                Ok((start_num..=end_num)
                    .map(|n| format!("{start_prefix}{n}"))
                    .collect())
            }
        }
    }

    /// 目标必须存在，否则报错。
    pub fn ensure_exists(&self, target: &AblateTarget) -> Result<Vec<String>> {
        let ids = self.resolve(target)?;
        for id in &ids {
            if !self.contains(target.kind, id) {
                return Err(ExploreError::AblateTargetMissing {
                    target: format!("{}.{id}", target.kind_label()),
                    known: self.known_summary(target.kind),
                });
            }
        }
        Ok(ids)
    }

    /// Resolve an experiment-level primitive into execution-level specs.
    ///
    /// Only `ablate` has a module/slice binding. `mount`/`swap`/`quantize`
    /// need adapter-level execution, and `condition`/`rows` are input bindings;
    /// those are rejected with an explicit reason instead of being guessed.
    pub fn resolve_interventions(
        &self,
        primitive: &Primitive,
    ) -> Result<Vec<ResolvedInterventionSpec>> {
        match primitive {
            Primitive::Ablate { target } => {
                let parsed = AblateTarget::parse(target)?;
                self.resolve_ablate(&parsed, target)
            }
            other => Err(ExploreError::UnresolvedPrimitive {
                primitive: other.kind().name().to_string(),
                reason: "只有 ablate 能解析成 (module, slice)；mount/swap/quantize 需要 adapter 级执行，condition/rows 是输入绑定".into(),
            }),
        }
    }

    fn resolve_ablate(
        &self,
        target: &AblateTarget,
        label: &str,
    ) -> Result<Vec<ResolvedInterventionSpec>> {
        let geometry = self.geometry.as_ref().ok_or_else(|| ExploreError::MissingGeometry {
            target: label.to_string(),
            missing: "atlas.intervention_geometry/1（先运行 atlas model geometry）".into(),
        })?;
        match &target.selector {
            TargetSelector::Exact { id } => match target.kind {
                AblateTargetKind::Head => {
                    let (layer, head) = parse_head_id(id).ok_or_else(|| {
                        ExploreError::InvalidHeadTarget { spec: id.clone() }
                    })?;
                    Ok(vec![self.head_spec(geometry, layer, head, label)?])
                }
                AblateTargetKind::Layer => {
                    let layer = parse_layer_id(id).ok_or_else(|| ExploreError::UnknownGeometryLayer {
                        layer: 0,
                        known: self.layer_summary(geometry),
                    })?;
                    Ok(vec![self.layer_spec(geometry, layer, label)?])
                }
                AblateTargetKind::Module => Ok(vec![self.module_spec(geometry, id, label)?]),
            },
            TargetSelector::Range { start, end } => match target.kind {
                AblateTargetKind::Head => {
                    let (start_layer, start_head) = parse_head_id(start).ok_or_else(|| {
                        ExploreError::InvalidHeadTarget { spec: start.clone() }
                    })?;
                    let (end_layer, end_head) = parse_head_id(end).ok_or_else(|| {
                        ExploreError::InvalidHeadTarget { spec: end.clone() }
                    })?;
                    if start_layer != end_layer || start_head > end_head {
                        return Err(ExploreError::InvalidAblateRange {
                            start: start.clone(),
                            end: end.clone(),
                        });
                    }
                    (start_head..=end_head)
                        .map(|head| self.head_spec(geometry, start_layer, head, label))
                        .collect()
                }
                AblateTargetKind::Layer => {
                    let start_layer = parse_layer_id(start).ok_or_else(|| {
                        ExploreError::UnknownGeometryLayer {
                            layer: 0,
                            known: self.layer_summary(geometry),
                        }
                    })?;
                    let end_layer = parse_layer_id(end).ok_or_else(|| {
                        ExploreError::UnknownGeometryLayer {
                            layer: 0,
                            known: self.layer_summary(geometry),
                        }
                    })?;
                    if start_layer > end_layer {
                        return Err(ExploreError::InvalidAblateRange {
                            start: start.clone(),
                            end: end.clone(),
                        });
                    }
                    (start_layer..=end_layer)
                        .map(|layer| self.layer_spec(geometry, layer, label))
                        .collect()
                }
                AblateTargetKind::Module => Err(ExploreError::UnresolvedPrimitive {
                    primitive: "ablate".into(),
                    reason: "module range 没有可推导的模块顺序；请逐个给出模块 id".into(),
                }),
            },
        }
    }

    fn head_spec(
        &self,
        geometry: &InterventionGeometry,
        layer: usize,
        head: usize,
        label: &str,
    ) -> Result<ResolvedInterventionSpec> {
        let layer_geometry = geometry.layer(layer).ok_or_else(|| {
            ExploreError::UnknownGeometryLayer {
                layer,
                known: self.layer_summary(geometry),
            }
        })?;
        let attention = layer_geometry.attention.as_ref().ok_or_else(|| {
            ExploreError::MissingGeometry {
                target: label.to_string(),
                missing: format!("layer {layer} 的 attention 几何"),
            }
        })?;
        let o_proj = attention.o_proj.as_ref().ok_or_else(|| {
            ExploreError::MissingGeometry {
                target: label.to_string(),
                missing: format!("layer {layer} attention.o_proj"),
            }
        })?;
        let n_heads = attention.n_heads.ok_or_else(|| ExploreError::MissingGeometry {
            target: label.to_string(),
            missing: format!("layer {layer} attention.n_heads"),
        })?;
        let head_dim = attention.head_dim.ok_or_else(|| ExploreError::MissingGeometry {
            target: label.to_string(),
            missing: format!("layer {layer} attention.head_dim"),
        })?;
        if head >= n_heads {
            return Err(ExploreError::UnknownGeometryHead {
                layer,
                head,
                n_heads,
            });
        }
        Ok(ResolvedInterventionSpec {
            id: format!("ablate:L{layer}H{head}"),
            module: o_proj.clone(),
            primitive: "ablate".into(),
            slice: ResolvedSlice {
                dim: [head * head_dim, (head + 1) * head_dim],
            },
            where_: "input".into(),
        })
    }

    fn layer_spec(
        &self,
        geometry: &InterventionGeometry,
        layer: usize,
        label: &str,
    ) -> Result<ResolvedInterventionSpec> {
        let layer_geometry = geometry.layer(layer).ok_or_else(|| {
            ExploreError::UnknownGeometryLayer {
                layer,
                known: self.layer_summary(geometry),
            }
        })?;
        let width = layer_geometry
            .width
            .or_else(|| layer_geometry.attention.as_ref().and_then(|item| item.input_width))
            .or_else(|| layer_geometry.attention.as_ref().and_then(|item| item.output_width))
            .ok_or_else(|| ExploreError::ModuleWidthMissing {
                module: layer_geometry.path.clone(),
            })?;
        if width == 0 {
            return Err(ExploreError::ModuleWidthMissing {
                module: layer_geometry.path.clone(),
            });
        }
        let _ = label;
        Ok(ResolvedInterventionSpec {
            id: format!("ablate:L{layer}"),
            module: layer_geometry.path.clone(),
            primitive: "ablate".into(),
            slice: ResolvedSlice { dim: [0, width] },
            where_: "output".into(),
        })
    }

    fn module_spec(
        &self,
        geometry: &InterventionGeometry,
        id: &str,
        _label: &str,
    ) -> Result<ResolvedInterventionSpec> {
        let module = geometry.module(id).ok_or_else(|| ExploreError::AblateTargetMissing {
            target: format!("module.{id}"),
            known: geometry
                .modules
                .iter()
                .map(|item| item.id.as_str())
                .take(8)
                .collect::<Vec<_>>()
                .join(", "),
        })?;
        let width = module.width.ok_or_else(|| ExploreError::ModuleWidthMissing {
            module: module.path.clone(),
        })?;
        if width == 0 {
            return Err(ExploreError::ModuleWidthMissing {
                module: module.path.clone(),
            });
        }
        Ok(ResolvedInterventionSpec {
            id: format!("ablate:{}", module.id),
            module: module.path.clone(),
            primitive: "ablate".into(),
            slice: ResolvedSlice { dim: [0, width] },
            where_: "output".into(),
        })
    }

    fn layer_summary(&self, geometry: &InterventionGeometry) -> String {
        geometry
            .layers
            .iter()
            .map(|layer| layer.index.to_string())
            .collect::<Vec<_>>()
            .join(",")
    }
}

fn tidy_ids(mut ids: Vec<String>) -> Vec<String> {
    ids.sort();
    ids.dedup();
    ids
}

fn parse_layer_id(id: &str) -> Option<usize> {
    id.strip_prefix('L').unwrap_or(id).parse().ok()
}

fn parse_head_id(id: &str) -> Option<(usize, usize)> {
    let rest = id.strip_prefix('L')?;
    let (layer, head) = rest.split_once('H')?;
    Some((layer.parse().ok()?, head.parse().ok()?))
}

/// 把末尾的数字部分切出来：`L12H3` ⇒ (`L12H`, 3)。
fn split_trailing_number(s: &str) -> (String, u64) {
    let bytes = s.as_bytes();
    let mut idx = bytes.len();
    while idx > 0 && bytes[idx - 1].is_ascii_digit() {
        idx -= 1;
    }
    let num: u64 = s[idx..].parse().unwrap_or(0);
    (s[..idx].to_string(), num)
}
