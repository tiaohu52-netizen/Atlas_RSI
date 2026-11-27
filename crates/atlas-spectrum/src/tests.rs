//! M16 接入测试：闭式参照全部手算（path / cycle / complete / star 的 λ₂ 与 Fiedler、
//! Cheeger 双向界），独立于被测实现。

use crate::spectrum::*;
use crate::SCHEMA_SPECTRUM_REQUEST;

fn edge(a: &str, b: &str) -> EdgeDecl {
    EdgeDecl {
        a: a.into(),
        b: b.into(),
        weight: 1.0,
        directed: false,
    }
}

fn path_graph(n: usize) -> GraphDecl {
    GraphDecl {
        node_ids: (0..n).map(|i| format!("v{i}")).collect(),
        edges: (0..n.saturating_sub(1))
            .map(|i| edge(&format!("v{i}"), &format!("v{}", i + 1)))
            .collect(),
        weight_unit: None,
    }
}

fn cycle_graph(n: usize) -> GraphDecl {
    GraphDecl {
        node_ids: (0..n).map(|i| format!("v{i}")).collect(),
        edges: (0..n)
            .map(|i| edge(&format!("v{i}"), &format!("v{}", (i + 1) % n)))
            .collect(),
        weight_unit: None,
    }
}

fn complete_graph(n: usize) -> GraphDecl {
    let mut edges = Vec::new();
    for i in 0..n {
        for j in (i + 1)..n {
            edges.push(edge(&format!("v{i}"), &format!("v{j}")));
        }
    }
    GraphDecl {
        node_ids: (0..n).map(|i| format!("v{i}")).collect(),
        edges,
        weight_unit: None,
    }
}

fn star_graph(n: usize) -> GraphDecl {
    GraphDecl {
        node_ids: (0..n).map(|i| format!("v{i}")).collect(),
        edges: (1..n)
            .map(|i| edge("v0", &format!("v{i}")))
            .collect(),
        weight_unit: None,
    }
}

fn request(graph: GraphDecl, laplacian: &str) -> SpectrumRequest {
    SpectrumRequest {
        schema: Some(SCHEMA_SPECTRUM_REQUEST.into()),
        id: Some("spectrum-test".into()),
        graph,
        laplacian: laplacian.into(),
        symmetrization: Some("declared_undirected".into()),
        family: None,
        numerics: None,
        null_model: None,
        max_search_n: None,
        seed: None,
        bracket: None,
    }
}

#[test]
fn laplacian_of_path_three_is_hand_computed() {
    let reading = evaluate_laplacian(&request(path_graph(3), "combinatorial")).unwrap();
    assert_eq!(reading.status, "ready");
    assert_eq!(reading.degrees, vec![1.0, 2.0, 1.0]);
    assert_eq!(reading.total_volume, 4.0);
    assert_eq!(reading.components, 1);
    // L = [[1,-1,0],[-1,2,-1],[0,-1,1]]。
    assert_eq!(
        reading.matrix,
        vec![1.0, -1.0, 0.0, -1.0, 2.0, -1.0, 0.0, -1.0, 1.0]
    );
    assert_eq!(reading.unit, "missing:weight_unit");
}

#[test]
fn path_four_closed_form_lambda2_and_fiedler() {
    // 组合约定：λ₂ = 2(1 - cos(π/4)) = 2 - √2。
    let mut req = request(path_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    let reading = evaluate_fiedler(&req).unwrap();
    assert_eq!(reading.status, "ready");
    let lambda2 = reading.lambda2.unwrap();
    assert!((lambda2 - (2.0 - 2.0f64.sqrt())).abs() < 1e-12, "{lambda2}");
    let fiedler = reading.fiedler.expect("path 的 λ₂ 简单");
    let expected = [
        (std::f64::consts::PI * 0.125).cos(),
        (std::f64::consts::PI * 0.375).cos(),
        (std::f64::consts::PI * 0.625).cos(),
        (std::f64::consts::PI * 0.875).cos(),
    ];
    let norm = expected.iter().map(|v| v * v).sum::<f64>().sqrt();
    for (got, want) in fiedler.iter().zip(expected.iter()) {
        assert!((got - want / norm).abs() < 1e-12, "{got} vs {}", want / norm);
    }
}

#[test]
fn path_four_normalized_lambda2_is_one_half() {
    // 归一化约定：λ₂ = 1 - cos(π/(n-1)) = 1 - cos(π/3) = 1/2。
    let mut req = request(path_graph(4), "normalized_sym");
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    let reading = evaluate_fiedler(&req).unwrap();
    assert!((reading.lambda2.unwrap() - 0.5).abs() < 1e-12);
    let fiedler = reading.fiedler.expect("path 的 λ₂ 简单");
    // 归一化 Fiedler = [cos(0), cos(π/3), cos(2π/3), cos(π)] 归一化。
    let raw = [1.0, 0.5, -0.5, -1.0];
    let norm = raw.iter().map(|v| v * v).sum::<f64>().sqrt();
    for (got, want) in fiedler.iter().zip(raw.iter()) {
        assert!((got - want / norm).abs() < 1e-12, "{got} vs {}", want / norm);
    }
}

#[test]
fn cycle_complete_and_star_lambda2_are_closed_form() {
    // C4 组合约定：λ₂ = 2(1 - cos(π/2)) = 2；重数 2 ⇒ Fiedler 不唯一。
    let mut req = request(cycle_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "cycle".into(),
        n: 4,
        weight: 1.0,
    });
    let reading = evaluate_fiedler(&req).unwrap();
    assert!((reading.lambda2.unwrap() - 2.0).abs() < 1e-12);
    assert!(reading.fiedler.is_none());

    // K4 组合约定：λ₂ = n = 4；重数 3 ⇒ Fiedler 不唯一。
    let mut req = request(complete_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "complete".into(),
        n: 4,
        weight: 1.0,
    });
    let reading = evaluate_fiedler(&req).unwrap();
    assert!((reading.lambda2.unwrap() - 4.0).abs() < 1e-12);
    assert!(reading.fiedler.is_none());

    // Star K_{1,3} 组合约定：λ₂ = 1；重数 2 ⇒ Fiedler 不唯一。
    let mut req = request(star_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "star".into(),
        n: 4,
        weight: 1.0,
    });
    let reading = evaluate_fiedler(&req).unwrap();
    assert!((reading.lambda2.unwrap() - 1.0).abs() < 1e-12);
    assert!(reading.fiedler.is_none());
}

#[test]
fn disconnected_graph_is_undetermined_with_lambda2_zero() {
    let graph = GraphDecl {
        node_ids: vec!["a".into(), "b".into(), "c".into(), "d".into()],
        edges: vec![edge("a", "b"), edge("c", "d")],
        weight_unit: None,
    };
    let reading = evaluate_fiedler(&request(graph, "combinatorial")).unwrap();
    assert_eq!(reading.status, "undetermined");
    assert_eq!(reading.lambda2, Some(0.0));
    assert!(reading.fiedler.is_none());
    assert_eq!(reading.zero_multiplicity, Some(2));
}

#[test]
fn directed_graph_without_symmetrization_is_undetermined() {
    let mut req = request(path_graph(3), "combinatorial");
    req.symmetrization = None;
    req.graph.edges[0].directed = true;
    match evaluate_laplacian(&req) {
        Err(SpectrumError::Undetermined(reason)) => {
            assert!(reason.contains("symmetrization_undeclared"), "{reason}")
        }
        other => panic!("必须产出 Undetermined，得到 {other:?}"),
    }
}

#[test]
fn power_iteration_matches_closed_form_on_path() {
    let mut req = request(path_graph(6), "combinatorial");
    req.numerics = Some(NumericsDecl {
        tol: 1e-12,
        max_iterations: 10000,
        shift_margin: 1e-6,
    });
    req.seed = Some(7);
    let reading = evaluate_fiedler(&req).unwrap();
    assert_eq!(reading.estimator, "power_deflated");
    let expected = 2.0 * (1.0 - (std::f64::consts::PI / 6.0).cos());
    assert!(
        (reading.lambda2.unwrap() - expected).abs() < 1e-8,
        "{} vs {expected}",
        reading.lambda2.unwrap()
    );
    assert!(reading.residual.unwrap() < 1e-8);
    assert_eq!(reading.status, "ready");
}

#[test]
fn cheeger_bounds_hold_for_path_and_cycle() {
    // Path P4 归一化：h = 1/3（S = {v0,v1}），λ₂ = 1/2，h²/2 = 1/18 ≤ 1/2 ≤ 2/3。
    let mut req = request(path_graph(4), "normalized_sym");
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    req.bracket = Some("chung_normalized".into());
    req.max_search_n = Some(8);
    let reading = evaluate_cheeger(&req).unwrap();
    assert_eq!(reading.status, "ready");
    assert!((reading.h.unwrap() - 1.0 / 3.0).abs() < 1e-12);
    assert_eq!(reading.holds, Some(true));
    assert!((reading.lower_bound.unwrap() - 1.0 / 18.0).abs() < 1e-12);
    assert!((reading.upper_bound.unwrap() - 2.0 / 3.0).abs() < 1e-12);

    // Cycle C4 归一化：h = 1/2，λ₂ = 1，h²/2 = 1/8 ≤ 1 ≤ 1。
    let mut req = request(cycle_graph(4), "normalized_sym");
    req.family = Some(FamilyDecl {
        kind: "cycle".into(),
        n: 4,
        weight: 1.0,
    });
    req.bracket = Some("chung_normalized".into());
    req.max_search_n = Some(8);
    let reading = evaluate_cheeger(&req).unwrap();
    assert!((reading.h.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(reading.holds, Some(true));
}

#[test]
fn mohar_cheeger_for_path_four() {
    // Mohar 组合约定：h = min |∂S|/|S| = 1/2（S = {v0,v1}），λ₂ = 2 - √2。
    let mut req = request(path_graph(4), "combinatorial");
    req.graph.weight_unit = Some("edge".into());
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    req.bracket = Some("mohar_combinatorial".into());
    req.max_search_n = Some(8);
    let reading = evaluate_cheeger(&req).unwrap();
    assert!((reading.h.unwrap() - 0.5).abs() < 1e-12);
    assert_eq!(reading.holds, Some(true));
    assert!(reading.lambda2.unwrap() > reading.lower_bound.unwrap());
    assert!(reading.lambda2.unwrap() < reading.upper_bound.unwrap());
}

#[test]
fn search_budget_is_reported_as_needs_backend() {
    let mut req = request(path_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    req.bracket = Some("mohar_combinatorial".into());
    req.graph.weight_unit = Some("edge".into());
    req.max_search_n = Some(3);
    match evaluate_cheeger(&req) {
        Err(SpectrumError::NeedsBackend(reason)) => {
            assert!(reason.contains("search_budget"), "{reason}")
        }
        other => panic!("必须产出 NeedsBackend，得到 {other:?}"),
    }
}

#[test]
fn null_model_significance_is_computed_only_with_declared_reference() {
    let mut req = request(path_graph(4), "combinatorial");
    req.family = Some(FamilyDecl {
        kind: "path".into(),
        n: 4,
        weight: 1.0,
    });
    // 没有空模型 ⇒ 参照为 None，不出显著性结论。
    let reading = evaluate_fiedler(&req).unwrap();
    assert!(reading.null_reference.is_none());

    req.null_model = Some(NullModelDecl {
        lambda2: 0.1,
        sd: Some(0.05),
        k: Some(2.0),
        basis: Some("declared reference".into()),
    });
    let reading = evaluate_fiedler(&req).unwrap();
    let reference = reading.null_reference.expect("声明的参照");
    assert!((reference.lambda2_reference - 0.1).abs() < 1e-15);
    assert_eq!(reference.significant, Some(true));
}
