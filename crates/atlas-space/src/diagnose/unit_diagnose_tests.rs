use super::*;
use serde_json::Map;

fn base_space() -> ModelSpace {
    ModelSpace {
        schema: crate::SCHEMA_MODEL_SPACE.to_string(),
        model: crate::ModelIdentity {
            id: "m".into(),
            family: String::new(),
            architecture: String::new(),
            n_parameters: None,
            dtype: None,
            declared_by: "test".into(),
            meta: Map::new(),
        },
        nodes: vec![crate::SpaceNode {
            id: "n0".into(),
            kind: atlas_core::OpenName::new("block"),
            role: None,
            layer: None,
            module: None,
            shape: vec![],
            dtype: None,
            meta: Map::new(),
        }],
        edges: vec![],
        parameters: vec![],
        vectors: vec![],
        variables: vec![],
        conditions: vec![],
        ideals: vec![],
        trajectories: vec![],
        projections: vec![],
        backends: vec![],
        capabilities: vec![],
        units: vec![],
        meta: Map::new(),
    }
}

fn unit(region: &str) -> crate::UnitDecl {
    crate::UnitDecl {
        schema: crate::SCHEMA_UNIT.into(),
        id: "u1".into(),
        kind: atlas_core::OpenName::new("function"),
        label: None,
        region: vec![region.into()],
        input_domain: None,
        history_window: None,
        observation_quantity: "nll".into(),
        observation_unit: atlas_core::Unit::from_name("nat/token"),
        boundary: crate::UnitBoundary {
            in_ports: Vec::new(),
            out_ports: Vec::new(),
            upstream_units: Vec::new(),
            downstream_units: Vec::new(),
            bypasses: Vec::new(),
            bypass_undeclared: false,
        },
        budget: None,
        meta: Map::new(),
    }
}

#[test]
fn unit_region_must_be_a_declared_entity() {
    let mut good = base_space();
    good.units.push(unit("n0"));
    let report = diagnose(&good);
 assert!(report.ok, "{:?}", report.violations);
    assert_eq!(report.n_units, 1);

    let mut bad = base_space();
    bad.units.push(unit("missing"));
    let report = diagnose(&bad);
    assert!(!report.ok);
    assert!(report.violations.iter().any(|item| item.contains("region")));
}

#[test]
fn unit_without_a_region_is_missing_not_ok() {
    let mut empty = base_space();
    let mut decl = unit("n0");
    decl.region.clear();
    empty.units.push(decl);
    let report = diagnose(&empty);
    assert!(report
        .gaps
        .iter()
        .any(|gap| gap.entity == "unit" && gap.status == SpaceStatus::Missing));
}

fn parameter_with_address(digest: Option<&str>, store: Option<&str>) -> crate::ParameterSlice {
    crate::ParameterSlice {
 id: "p0".to_string(),
 node: Some("n0".to_string()),
        shape: vec![2],
        dtype: Some(atlas_core::DType::F32),
        n: Some(2),
        trainable: None,
        frame: None,
        transforms: None,
        value: None,
        digest: digest.map(str::to_string),
        store: store.map(str::to_string),
        meta: Map::new(),
    }
}

#[test]
fn a_slice_with_a_complete_store_address_is_not_missing() {
    // `store` + `digest` 是完整的内容寻址地址：Atlas 自己按 atlas-store 取字节、
    // 按 dtype 解码（接线，不是新能力）。所以这不是缺口。
    let mut s = base_space();
    s.parameters.push(parameter_with_address(
        Some("11aa22bb33cc"),
        Some("work/run_001"),
    ));
    let report = diagnose(&s);
    assert!(
        !report.gaps.iter().any(|g| g.id == "p0"),
 "store + digest 齐全不该报缺：{:?}",
        report.gaps
    );
}

#[test]
fn a_digest_without_a_store_root_is_an_incomplete_address() {
    // 只有 digest 没有落点：地址不完整，理由要点名缺的是 store 根。
    let mut s = base_space();
    s.parameters.push(parameter_with_address(Some("11aa22bb33cc"), None));
    let report = diagnose(&s);
    let gap = report
        .gaps
        .iter()
        .find(|g| g.id == "p0")
        .expect("只有 digest 没有 store 根是缺口");
    assert_eq!(gap.status, SpaceStatus::Missing);
 assert!(gap.reason.contains("store"), "{}", gap.reason);
}

#[test]
fn a_vector_with_a_complete_store_address_is_not_missing() {
    let mut s = base_space();
    s.vectors.push(crate::VectorSlice {
 id: "v0".to_string(),
        node: None,
 basis: "hidden".to_string(),
        shape: vec![4],
        dtype: Some(atlas_core::DType::F32),
        axes: Default::default(),
        frame: None,
        transforms: None,
        value: None,
 digest: Some("11aa22bb33cc".to_string()),
 store: Some("work/run_001".to_string()),
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(
        !report.gaps.iter().any(|g| g.id == "v0"),
 "向量 store + digest 齐全不该报缺：{:?}",
        report.gaps
    );
}

#[test]
fn an_ideal_bound_to_a_reference_is_not_missing() {
    // 理想参照的值是**构造**出来的（`atlas.ideal/1`：n-gram 绝对上限 / 类内上限 /
    // 可达性），`reference` 指明构造输入就够了；要求内联值是范畴错误。
    let mut s = base_space();
    s.ideals.push(crate::IdealDecl {
 id: "ideal0".to_string(),
        kind: atlas_core::OpenName::new("empirical_saturated"),
 reference: Some("corpus:holdout".to_string()),
        value: None,
        digest: None,
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(
        !report.gaps.iter().any(|g| g.id == "ideal0"),
 "绑定了 reference 的理想不该报缺：{:?}",
        report.gaps
    );
}

#[test]
fn a_projection_needs_no_inline_value_because_its_value_is_derived() {
    // 投影的值由 `estimator` 作用在 `source` 上导出，不是读出来的；
    // 要求内联值是范畴错误。它的前提是 source / target grounded（已由 violations 检查）。
    let mut s = base_space();
    s.projections.push(crate::ProjectionDecl {
 id: "pr0".to_string(),
 source: "n0".to_string(),
 target: "n0".to_string(),
 estimator: "cos".to_string(),
        value: None,
        digest: None,
        caliber: None,
        meta: Map::new(),
    });
    let report = diagnose(&s);
    assert!(
        !report.gaps.iter().any(|g| g.id == "pr0"),
 "投影的值是导出的，不该报缺：{:?}",
        report.gaps
    );
}
