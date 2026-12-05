//! 接线面：inquiry / capability / uncertainty / provenance 四族 operation 在默认目录里。

use super::*;

// —— 2026-11-03 接入的四个组件：inquiry / capability / uncertainty / provenance ——
// 这些测试只钉住**接线与目录注入**：判定内核的硬规则在各自 crate 的 tests 里。

const NEW_COMPONENT_OPERATIONS: [&str; 13] = [
    "inquiry.define",
    "inquiry.plan",
    "inquiry.answer",
    "inquiry.refine",
    "capability.negotiate",
    "capability.explain",
    "capability.route",
    "uncertainty.declare",
    "uncertainty.propagate",
    "uncertainty.explain",
    "provenance.resolve",
    "provenance.witness",
    "provenance.compare",
];

#[test]
fn the_four_wired_components_are_in_the_default_catalog() {
    let catalog = Catalog::discover();
    for id in NEW_COMPONENT_OPERATIONS {
        let operation = catalog
            .operation(id)
            .unwrap_or_else(|| panic!("`{id}` 不在默认目录"));
        assert_eq!(
            operation.availability,
            Availability::Ready,
            "{id} 应当可路由"
        );
        // 端口 schema 必须是注册表里真实存在的 kind（由 registry 侧的闸保证）。
        for port in operation
            .inputs
            .iter()
            .chain(std::iter::once(&operation.output))
        {
            assert!(
                port.schema.starts_with("atlas."),
                "{id} 端口 {port:?} 没有契约"
            );
        }
    }
    // 只扩充不缩窄：原有组件一个都不能少。
    for component in [
        "compute",
        "envelope",
        "task",
        "witness",
        "structure",
        "weights",
    ] {
        assert!(
            catalog.components().iter().any(|item| item.id == component),
            "组件 `{component}` 被接线挤掉了"
        );
    }
}

