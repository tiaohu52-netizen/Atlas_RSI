//! ML2 geometry resolver integration tests.

use std::collections::BTreeMap;

use atlas_explore::{AblateTargetKind, ExploreError, Primitive, TargetCatalog};
use atlas_space::geometry::{
    AttentionGeometry, GeometryLayer, GeometryModule, InterventionGeometry,
    SCHEMA_INTERVENTION_GEOMETRY,
};

fn geometry_layer(index: usize) -> GeometryLayer {
    GeometryLayer {
        index,
        path: format!("layers.{index}"),
        width: Some(32),
        attention: Some(AttentionGeometry {
            module: format!("layers.{index}.self_attn"),
            o_proj: Some(format!("layers.{index}.self_attn.o_proj")),
            n_heads: Some(4),
            n_kv_heads: Some(2),
            head_dim: Some(8),
            output_width: Some(32),
            input_width: Some(32),
        }),
        mlp: None,
    }
}

fn sample_geometry() -> InterventionGeometry {
    InterventionGeometry {
        schema: SCHEMA_INTERVENTION_GEOMETRY.into(),
        model: "synth:dense".into(),
        layers: vec![geometry_layer(0), geometry_layer(1)],
        modules: vec![GeometryModule {
            id: "mlp.0".into(),
            path: "layers.0.mlp".into(),
            role: Some("mlp-like".into()),
            width: Some(64),
        }],
        meta: BTreeMap::new(),
    }
}

#[test]
fn geometry_catalog_resolves_heads_layers_and_modules() {
    let catalog = TargetCatalog::from_geometry(sample_geometry());
    assert_eq!(catalog.layers, vec!["L0", "L1"]);
    assert_eq!(catalog.heads.len(), 8);
    assert!(catalog.contains(AblateTargetKind::Head, "L0H3"));

    let head = catalog
        .resolve_interventions(&Primitive::ablate("heads.L0H1"))
        .expect("head resolves");
    assert_eq!(head.len(), 1);
    assert_eq!(head[0].module, "layers.0.self_attn.o_proj");
    assert_eq!(head[0].slice.dim, [8, 16]);
    assert_eq!(head[0].where_, "input");

    let range = catalog
        .resolve_interventions(&Primitive::ablate("heads.L0H0_L0H2"))
        .expect("head range resolves");
    assert_eq!(range.len(), 3);
    assert_eq!(range[2].slice.dim, [16, 24]);

    let layer = catalog
        .resolve_interventions(&Primitive::ablate("layer.L1"))
        .expect("layer resolves");
    assert_eq!(layer[0].module, "layers.1");
    assert_eq!(layer[0].slice.dim, [0, 32]);
    assert_eq!(layer[0].where_, "output");

    let module = catalog
        .resolve_interventions(&Primitive::ablate("module.mlp.0"))
        .expect("module resolves");
    assert_eq!(module[0].module, "layers.0.mlp");
    assert_eq!(module[0].slice.dim, [0, 64]);
}

#[test]
fn geometry_resolution_refuses_to_guess() {
    let plain = TargetCatalog::new(vec!["L0".into()], vec!["L0H0".into()], vec![]);
    assert!(matches!(
        plain.resolve_interventions(&Primitive::ablate("heads.L0H0")),
        Err(ExploreError::MissingGeometry { .. })
    ));

    let mut geometry = sample_geometry();
    geometry.layers[0].attention.as_mut().unwrap().o_proj = None;
    let catalog = TargetCatalog::from_geometry(geometry);
    let error = catalog
        .resolve_interventions(&Primitive::ablate("heads.L0H0"))
        .unwrap_err();
    assert!(format!("{error}").contains("o_proj"), "{error}");

    let mut geometry = sample_geometry();
    geometry.layers[0].attention.as_mut().unwrap().n_heads = Some(2);
    let catalog = TargetCatalog::from_geometry(geometry);
    assert!(matches!(
        catalog.resolve_interventions(&Primitive::ablate("heads.L0H3")),
        Err(ExploreError::UnknownGeometryHead { .. })
    ));

    let mut geometry = sample_geometry();
    geometry.modules[0].width = None;
    let catalog = TargetCatalog::from_geometry(geometry);
    assert!(matches!(
        catalog.resolve_interventions(&Primitive::ablate("module.mlp.0")),
        Err(ExploreError::ModuleWidthMissing { .. })
    ));

    let catalog = TargetCatalog::from_geometry(sample_geometry());
    assert!(matches!(
        catalog.resolve_interventions(&Primitive::mount("lora.s2000")),
        Err(ExploreError::UnresolvedPrimitive { .. })
    ));
}

#[test]
fn geometry_validation_rejects_inconsistent_heads() {
    let mut geometry = sample_geometry();
    geometry.layers[0].attention.as_mut().unwrap().head_dim = Some(7);
    let errors = geometry.validate();
    assert!(
        errors.iter().any(|item| item.contains("n_heads")),
        "{errors:?}"
    );

    let mut geometry = sample_geometry();
    geometry.layers[1].index = 0;
    let errors = geometry.validate();
    assert!(errors.iter().any(|item| item.contains("重复")), "{errors:?}");
}
