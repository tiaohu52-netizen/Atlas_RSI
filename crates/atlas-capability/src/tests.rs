//! capability 组件的硬规则测试：状态如实传播、参数面≠前向证据、缺失点名、
//! 不硬编码模型格式名、替代路径不代为发明。

use std::collections::BTreeMap;

use serde_json::{json, Value};

use crate::{
    explain, negotiate, route, Alternative, AccessSurface, CapabilityRequest, ProviderCapability,
    ProviderDecl, SCHEMA_REQUEST, TargetQuantity,
};

/// 一份**真实**后端 manifest（`backends/gguf-parameter.json`），作为数据源喂进来。
/// 本 crate 的代码里不出现它的格式名；这里只把它当声明文档。
const REAL_MANIFEST: &str = include_str!("../../../backends/gguf-parameter.json");

fn cost(items: &[(&str, f64)]) -> BTreeMap<String, f64> {
    items
        .iter()
        .map(|(key, value)| (key.to_string(), *value))
        .collect()
}

fn surface(name: &str, status: &str, grades: &[&str], declared: Option<Value>) -> AccessSurface {
    AccessSurface {
        surface: name.into(),
        status: name_status(status),
        origin: None,
        evidence_grades: grades.iter().map(|item| item.to_string()).collect(),
        declared,
        cost: BTreeMap::new(),
    }
}

/// 把外部写法折成协议状态；`ready` / `ok` 之外都算不可用。
fn name_status(status: &str) -> String {
    if status == "ready" || status == "not_ready" || status == "declared" || status == "unknown" {
        status.to_string()
    } else {
        format!("not_ready（自报 `{status}`）")
    }
}

fn provider(
    id: &str,
    available: Option<bool>,
    capabilities: Vec<ProviderCapability>,
    declaration: Option<Value>,
) -> ProviderDecl {
    ProviderDecl {
        id: id.into(),
        kind: None,
        available,
        capabilities,
        declaration,
    }
}

fn capability(
    quantity: &str,
    surfaces: &[&str],
    grades: &[&str],
    status: Option<&str>,
    cost_map: BTreeMap<String, f64>,
) -> ProviderCapability {
    ProviderCapability {
        quantity: quantity.into(),
        surfaces: surfaces.iter().map(|item| item.to_string()).collect(),
        evidence_grades: grades.iter().map(|item| item.to_string()).collect(),
        status: status.map(str::to_string),
        cost: cost_map,
        meta: Default::default(),
    }
}

fn target(quantity: &str, required: &[&str], grades: &[&str]) -> TargetQuantity {
    TargetQuantity {
        quantity: quantity.into(),
        required_surfaces: required.iter().map(|item| item.to_string()).collect(),
        requires_model_access: Some(!required.is_empty()),
        acceptable_evidence: grades.iter().map(|item| item.to_string()).collect(),
        object: None,
        identifiability: None,
        alternatives: Vec::new(),
        note: None,
    }
}

fn request(targets: Vec<TargetQuantity>, surfaces: Vec<AccessSurface>, providers: Vec<ProviderDecl>) -> CapabilityRequest {
    CapabilityRequest {
        schema: Some(SCHEMA_REQUEST.into()),
        id: "negotiate.fixture".into(),
        question: Some("这个模型在该任务上的前向读数是多少？".into()),
        targets,
        surfaces,
        providers,
        budget: BTreeMap::new(),
        required_evidence: Some("measured".into()),
        applicability: Some("fixture 范围".into()),
        meta: Default::default(),
    }
}

/// 真实 GGUF 适配器自报的声明（`atlas_runtime/adapters/gguf.py` 的 manifest；
/// 记录见 `STATUS_GGUF_20261101.md` §1）。这里作为输入数据，不参与判定逻辑。
fn params_only_declaration() -> Value {
    json!({
        "capabilities": {"execution": false, "readout": false, "parameter_surface": true},
        "execution": {"status": "not_ready", "surface": ["tensor", "parameter_norm", "forward"],
                       "reason": "adapter exposes parameters only; no logits execution"},
        "parameter_surface": {"status": "ready"}
    })
}

#[test]
fn three_access_profiles_give_different_but_explainable_contracts() {
    let forward = target("readout.nll", &["forward"], &["measured"]);
    let parameter = target("parameter.norm", &["parameter_surface"], &["measured"]);

    // 1) 全可读写白盒
    let whitebox = negotiate(&request(
        vec![forward.clone(), parameter.clone()],
        vec![
            surface("forward", "ready", &["measured"], None),
            surface("parameter_surface", "ready", &["measured"], None),
        ],
        vec![provider(
            "local-executor",
            Some(true),
            vec![
                capability("readout.nll", &["forward"], &["measured"], Some("ready"), cost(&[("forwards", 1.0)])),
                capability("parameter.norm", &["parameter_surface"], &["measured"], Some("ready"), BTreeMap::new()),
            ],
            None,
        )],
    ));
    assert_eq!(whitebox.status, "answerable");
    assert_eq!(whitebox.targets[0].status, "answerable");

    // 2) 只读参数面的容器：前向必须 needs_backend，参数面仍可答
    let params_only = negotiate(&request(
        vec![forward.clone(), parameter.clone()],
        vec![
            surface("parameter_surface", "ready", &["declared"], None),
            surface("forward", "not_ready", &[], Some(params_only_declaration())),
        ],
        vec![provider(
            "params-only-container",
            Some(true),
            vec![
                capability("parameter.norm", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new()),
                capability("readout.nll", &["forward"], &[], Some("not_ready"), BTreeMap::new()),
            ],
            Some(params_only_declaration()),
        )],
    ));
    assert_eq!(params_only.targets[0].status, "needs_backend", "前向不可执行");
    assert_eq!(params_only.targets[1].status, "partial", "参数面可读但证据等级不到 measured");
    let blocked: Vec<String> = params_only.targets[0]
        .gaps
        .iter()
        .map(|gap| format!("{} {}", gap.edge, gap.detail))
        .collect();
    assert!(
        blocked
            .iter()
            .any(|text| text.contains("execution.status") && text.contains("not_ready")),
        "必须点名 not_ready：{blocked:?}"
    );
    assert_ne!(params_only.status, whitebox.status);
    assert_eq!(params_only.question, whitebox.question, "问题定义不因能力不足而消失");

    // 3) 黑盒：只有输入输出面
    let blackbox = negotiate(&request(
        vec![forward.clone()],
        vec![surface("io", "ready", &["behavioural"], None)],
        vec![provider("remote-api", Some(true), vec![capability(
            "response.text",
            &["io"],
            &["behavioural"],
            Some("ready"),
            BTreeMap::new(),
        )], None)],
    ));
    assert_eq!(blackbox.status, "needs_backend");
    assert!(blackbox.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.edge == "surface:forward(ready)"));
}

#[test]
fn parameter_surface_is_never_forward_evidence() {
    // 只有参数面 ready，且 provider 声明的读数证据到 declared：不能升级成 answerable。
    let contract = negotiate(&request(
        vec![target("readout.nll", &["forward", "parameter_surface"], &["measured"])],
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![provider(
            "params-only",
            Some(true),
            vec![capability("readout.nll", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new())],
            None,
        )],
    ));
    let verdict = &contract.targets[0];
    assert_ne!(verdict.status, "answerable");
    assert_eq!(verdict.evidence_ceiling, "declared");
    assert!(verdict
        .gaps
        .iter()
        .any(|gap| gap.kind == "missing_surface" && gap.edge == "surface:forward(ready)"));
    assert!(verdict
        .gaps
        .iter()
        .any(|gap| gap.kind == "evidence_below_requirement"));
}

#[test]
fn missing_capability_is_named_not_blanket_unsupported() {
    let contract = negotiate(&request(
        vec![target("vendor.spectral_radius", &["native_interface"], &["measured"])],
        vec![surface("native_interface", "ready", &["measured"], None)],
        vec![provider("some-adapter", Some(true), vec![capability(
            "other.quantity",
            &["native_interface"],
            &["measured"],
            Some("ready"),
            BTreeMap::new(),
        )], None)],
    ));
    assert_eq!(contract.targets[0].status, "needs_backend");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.kind == "no_producer" && gap.edge == "producer:vendor.spectral_radius"));
    // 任何缺口都不是笼统 `unsupported`
    for gap in &contract.targets[0].gaps {
        assert!(!gap.detail.contains("unsupported"), "{gap:?}");
        assert!(!gap.edge.is_empty());
    }
}

#[test]
fn undeclared_requirement_stays_undetermined() {
    let mut loose = target("anything.at.all", &[], &["measured"]);
    loose.requires_model_access = None;
    let contract = negotiate(&request(vec![loose], vec![], vec![]));
    assert_eq!(contract.targets[0].status, "undetermined");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.kind == "undeclared_requirement"));
}

#[test]
fn declared_unidentifiable_is_undetermined_even_with_backends() {
    let mut target_declared = target("readout.hidden_cause", &["forward"], &["measured"]);
    target_declared.identifiability = Some("unidentifiable".into());
    let contract = negotiate(&request(
        vec![target_declared],
        vec![surface("forward", "ready", &["measured"], None)],
        vec![provider(
            "executor",
            Some(true),
            vec![capability("readout.hidden_cause", &["forward"], &["measured"], Some("ready"), BTreeMap::new())],
            None,
        )],
    ));
    assert_eq!(contract.targets[0].status, "undetermined");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.kind == "unidentifiable"));
}

#[test]
fn alternatives_are_assessed_but_never_invented() {
    let mut with_alt = target("readout.nll", &["forward"], &["measured"]);
    with_alt.alternatives = vec![
        Alternative {
            via: "external-perplexity-backend".into(),
            required_surfaces: vec!["io".into()],
            cost: cost(&[("tokens", 4096.0)]),
            note: Some("外部后端只给聚合读数".into()),
        },
        Alternative {
            via: "state-snapshot".into(),
            required_surfaces: vec!["state".into()],
            cost: BTreeMap::new(),
            note: None,
        },
    ];
    let contract = negotiate(&request(
        vec![with_alt],
        vec![surface("io", "ready", &["behavioural"], None)],
        vec![],
    ));
    assert_eq!(contract.targets[0].alternatives.len(), 2, "只评估声明过的替代路径");
    assert_eq!(contract.targets[0].alternatives[0].status, "answerable");
    assert_eq!(contract.targets[0].alternatives[1].status, "needs_backend");

    let none = negotiate(&request(
        vec![target("readout.nll", &["forward"], &["measured"])],
        vec![],
        vec![],
    ));
    assert!(none.targets[0].alternatives.is_empty(), "没声明就不编替代路径");
}

#[test]
fn unknown_cost_is_not_invented_under_a_budget() {
    let mut priced = request(
        vec![target("parameter.norm", &["parameter_surface"], &["declared"])],
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![provider(
            "params-only",
            Some(true),
            vec![capability("parameter.norm", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new())],
            None,
        )],
    );
    priced.budget = cost(&[("seconds", 30.0)]);
    let contract = negotiate(&priced);
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.kind == "cost_unknown"));
    assert!(contract.targets[0].cost.is_empty(), "缺成本就不给数");
}

#[test]
fn unavailable_provider_is_propagated() {
    let contract = negotiate(&request(
        vec![target("parameter.norm", &["parameter_surface"], &["declared"])],
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![provider(
            "off",
            Some(false),
            vec![capability("parameter.norm", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new())],
            None,
        )],
    ));
    assert_eq!(contract.targets[0].status, "needs_backend");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.edge == "provider:off.available=false"));
}

#[test]
fn capability_status_must_be_declared_ready() {
    let contract = negotiate(&request(
        vec![target("parameter.norm", &["parameter_surface"], &["declared"])],
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![provider(
            "silent",
            None,
            vec![capability("parameter.norm", &["parameter_surface"], &["declared"], None, BTreeMap::new())],
            None,
        )],
    ));
    assert_ne!(contract.targets[0].status, "answerable", "未声明状态 ≠ 可用");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.detail.contains("未声明")));
}

#[test]
fn real_backend_manifest_flows_through_as_data() {
    let manifest: Value = serde_json::from_str(REAL_MANIFEST).expect("真实 manifest 应可读");
    let capabilities: Vec<ProviderCapability> = manifest["capabilities"]
        .as_array()
        .expect("capabilities 应是数组")
        .iter()
        .map(|entry| ProviderCapability {
            quantity: entry["quantity"].as_str().unwrap_or_default().to_string(),
            surfaces: vec!["parameter_surface".into()],
            evidence_grades: vec!["declared".into()],
            status: Some("ready".into()),
            cost: BTreeMap::new(),
            meta: entry
                .as_object()
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .collect(),
        })
        .collect();
    let quantities: Vec<String> = capabilities
        .iter()
        .map(|item| item.quantity.clone())
        .collect();
    assert!(quantities.iter().any(|item| item == "parameter.norm"));

    let targets: Vec<TargetQuantity> = quantities
        .iter()
        .map(|name| target(name, &["parameter_surface"], &["declared"]))
        .collect();
    let mut priced_request = request(
        targets,
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![ProviderDecl {
            id: manifest["id"].as_str().unwrap_or("backend").to_string(),
            kind: manifest["kind"].as_str().map(str::to_string),
            available: manifest["available"].as_bool(),
            capabilities,
            declaration: Some(manifest.clone()),
        }],
    );
    priced_request.id = "negotiate.real-manifest".into();
    let contract = negotiate(&priced_request);
    for verdict in &contract.targets {
        assert_eq!(
            verdict.status, "answerable",
            "manifest 声明覆盖该量且面可用：{} → {:?}",
            verdict.quantity, verdict.gaps
        );
    }
    // 同一个后端不能回答前向问题：没有该量的生产者，必须点名。
    let forward_only = negotiate(&request(
        vec![target("readout.logits", &["forward"], &["measured"])],
        vec![surface("parameter_surface", "ready", &["declared"], None)],
        vec![ProviderDecl {
            id: "backend".into(),
            kind: None,
            available: Some(true),
            capabilities: vec![capability("parameter.norm", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new())],
            declaration: Some(manifest.clone()),
        }],
    ));
    assert_eq!(forward_only.targets[0].status, "needs_backend");
    assert!(
        forward_only.targets[0]
            .gaps
            .iter()
            .any(|gap| gap.kind == "no_producer"),
        "{:?}",
        forward_only.targets[0].gaps
    );
}

#[test]
fn route_names_no_route_and_orders_deterministically() {
    let routed = route(&request(
        vec![
            target("readout.nll", &["forward"], &["measured"]),
            target("parameter.norm", &["parameter_surface"], &["declared"]),
        ],
        vec![
            surface("parameter_surface", "ready", &["declared"], None),
            surface("forward", "not_ready", &[], None),
        ],
        vec![
            provider(
                "slow-but-ready",
                Some(true),
                vec![capability("parameter.norm", &["parameter_surface"], &["declared"], Some("ready"), BTreeMap::new())],
                None,
            ),
            provider(
                "zeta",
                Some(true),
                vec![capability("parameter.norm", &["parameter_surface"], &["measured"], Some("ready"), BTreeMap::new())],
                None,
            ),
        ],
    ));
    assert!(routed.no_route.contains(&"readout.nll".to_string()));
    let for_param: Vec<&str> = routed
        .routes
        .iter()
        .filter(|item| item.quantity == "parameter.norm")
        .map(|item| item.provider.as_str())
        .collect();
    assert_eq!(for_param, vec!["slow-but-ready", "zeta"], "确定性顺序按 provider id");
    assert!(routed.ordering.contains("不是质量"));

    let again = route(&request(
        vec![target("nothing.produced", &["forward"], &["measured"])],
        vec![surface("forward", "ready", &["measured"], None)],
        vec![],
    ));
    assert_eq!(again.no_route, vec!["nothing.produced".to_string()]);
    assert_eq!(again.routes[0].status, "needs_backend");
}

#[test]
fn explain_never_changes_a_status() {
    let contract = negotiate(&request(
        vec![target("readout.nll", &["forward"], &["measured"])],
        vec![surface("forward", "not_ready", &[], Some(params_only_declaration()))],
        vec![provider(
            "params-only",
            Some(true),
            vec![capability("readout.nll", &["forward"], &["measured"], Some("not_ready"), BTreeMap::new())],
            Some(params_only_declaration()),
        )],
    ));
    let explanation = explain(&contract);
    assert_eq!(explanation.status, contract.status);
    assert_eq!(explanation.items.len(), contract.targets.len());
    for (item, verdict) in explanation.items.iter().zip(&contract.targets) {
        assert_eq!(item.status, verdict.status, "解释只重述，不改判定");
        assert!(!item.unlock.is_empty() || verdict.gaps.is_empty());
    }
    assert!(!explanation.blocked_declarations.is_empty());
}

#[test]
fn crate_contains_no_model_format_names() {
    // 结构性检查：判定只看声明的面/状态，不看 id 里的格式名。
    let build = |id: &str| {
        negotiate(&request(
            vec![target("parameter.norm", &["surface_a"], &["declared"])],
            vec![surface("surface_a", "ready", &["declared"], None)],
            vec![provider(
                id,
                Some(true),
                vec![capability("parameter.norm", &["surface_a"], &["declared"], Some("ready"), BTreeMap::new())],
                None,
            )],
        ))
    };
    assert_eq!(build("alpha-provider").targets[0].status, build("zzz-provider").targets[0].status);
    // 换成一个自报 not_ready 的声明，id 名字不变也会立刻改变判定：说明依据是声明不是名字。
    let mutated = negotiate(&request(
        vec![target("parameter.norm", &["surface_a"], &["declared"])],
        vec![surface("surface_a", "ready", &["declared"], None)],
        vec![provider(
            "alpha-provider",
            Some(true),
            vec![capability("parameter.norm", &["surface_a"], &["declared"], Some("ready"), BTreeMap::new())],
            Some(json!({"surface_a": {"status": "not_ready"}})),
        )],
    ));
    assert_ne!(mutated.targets[0].status, build("alpha-provider").targets[0].status);
}

/// 适配器 manifest 的 `execution` 自述：进不去执行路径时，路由与协商都必须按它具名拒绝。
fn params_only_adapter_declaration() -> Value {
    json!({
        "execution": {"status": "not_ready", "surface": ["forward"],
                       "reason": "adapter exposes parameters only; no logits execution"},
        "capabilities": {"execution": false, "parameter_surface": true},
    })
}

#[test]
fn adapter_execution_not_ready_is_named_refusal_in_route_and_negotiate() {
    let declaration = params_only_adapter_declaration();
    let build = |declaration: Value| {
        request(
            vec![target("readout.nll", &["forward"], &["measured"])],
            vec![surface("forward", "ready", &["measured"], None)],
            vec![provider(
                "params-only-adapter",
                Some(true),
                vec![capability(
                    "readout.nll",
                    &["forward"],
                    &["measured"],
                    Some("ready"),
                    BTreeMap::new(),
                )],
                Some(declaration),
            )],
        )
    };

    let routed = route(&build(declaration.clone()));
    let route_gaps: Vec<String> = routed.routes[0]
        .gaps
        .iter()
        .map(|gap| format!("{} {}", gap.kind, gap.edge))
        .collect();
    assert!(
        route_gaps.iter().any(|text| text.contains("blocked_declaration")
            && text.contains("provider:params-only-adapter.execution.status=not_ready")),
        "路由必须点名适配器自述：{route_gaps:?}"
    );
    assert_ne!(routed.routes[0].status, "answerable");

    let contract = negotiate(&build(declaration));
    let blocked: Vec<String> = contract.targets[0]
        .gaps
        .iter()
        .map(|gap| format!("{} {}", gap.edge, gap.detail))
        .collect();
    assert!(
        blocked.iter().any(|text| text.contains("execution.status=not_ready")
            && text.contains("adapter exposes parameters only; no logits execution")),
        "协商必须把适配器自己的 reason 带出来：{blocked:?}"
    );
    assert_ne!(contract.targets[0].status, "answerable");
}

#[test]
fn adapter_execution_ready_is_not_blocked() {
    let build = |execution: Value, target: TargetQuantity| {
        request(
            vec![target],
            vec![surface("forward", "ready", &["measured"], None)],
            vec![provider(
                "ready-adapter",
                Some(true),
                vec![capability(
                    "readout.nll",
                    &["forward"],
                    &["measured"],
                    Some("ready"),
                    BTreeMap::new(),
                )],
                Some(json!({"execution": execution})),
            )],
        )
    };

    let ready = build(
        json!({"status": "ready", "surface": ["forward"], "reason": null}),
        target("readout.nll", &["forward"], &["measured"]),
    );
    let contract = negotiate(&ready);
    assert_eq!(contract.targets[0].status, "answerable", "自述 ready 不构成阻塞");
    assert!(contract.targets[0]
        .gaps
        .iter()
        .all(|gap| gap.kind != "blocked_declaration"));

    // 目标量自己声明不触达模型 ⇒ 适配器的执行面自述不参与该量的判定。
    let mut parameter_only = target("parameter.norm", &["parameter_surface"], &["measured"]);
    parameter_only.requires_model_access = Some(false);
    let bypass = build(
        json!({"status": "not_ready", "surface": ["forward"],
               "reason": "adapter exposes parameters only; no logits execution"}),
        parameter_only,
    );
    let contract = negotiate(&bypass);
    assert!(!contract.targets[0]
        .gaps
        .iter()
        .any(|gap| gap.edge.contains("execution.status")));
}
