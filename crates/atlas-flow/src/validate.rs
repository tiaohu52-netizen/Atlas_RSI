//! 计划解析、图与预算校验，以及 receipt 生成。

use std::collections::{BTreeSet, HashMap, VecDeque};

use atlas_digest::sha256_hex;

use crate::types::{
    BudgetReceipt, Diagnostic, Expr, NextAction, NextActionArgs, NodeReceipt, NodeStatus, OpKind,
    OpParams, Plan, PlanNode, Primitive, Receipt, ReceiptStatus, Severity, RUN_FLOW_COMMAND,
    SCHEMA_PLAN, SCHEMA_RECEIPT,
};

/// 校验一个已解析的计划，返回全部诊断。
///
/// `Warning` 不影响计划可执行性；`Error` 会让 receipt 的 status 变成 `rejected`。
pub fn validate_plan(plan: &Plan) -> Vec<Diagnostic> {
    analyze(plan).diagnostics
}

/// 校验原始 JSON 字节并生成 receipt（无计划路径，`next_action` 为空）。
pub fn validate_json(bytes: &[u8]) -> Receipt {
    validate_json_with_path(bytes, None)
}

/// 校验原始 JSON 字节并生成 receipt；`plan_path` 用于填写 `next_action`。
pub fn validate_json_with_path(bytes: &[u8], plan_path: Option<&str>) -> Receipt {
    let plan_sha256 = sha256_hex(bytes);
    match serde_json::from_slice::<Plan>(bytes) {
        Ok(plan) => {
            let analysis = analyze(&plan);
            let rejected = analysis
                .diagnostics
                .iter()
                .any(|d| d.severity == Severity::Error);
            let status = if rejected {
                ReceiptStatus::Rejected
            } else {
                ReceiptStatus::Valid
            };
            let next_action = if status == ReceiptStatus::Valid {
                plan_path.map(|path| NextAction {
                    command: RUN_FLOW_COMMAND.to_string(),
                    arguments: NextActionArgs {
                        plan: path.to_string(),
                    },
                })
            } else {
                None
            };
            Receipt {
                schema: SCHEMA_RECEIPT.to_string(),
                plan_sha256,
                status,
                checks: analysis.diagnostics,
                nodes: analysis.nodes,
                budget: analysis.budget,
                next_action,
            }
        }
        Err(e) => {
            let message = e.to_string();
            let (code, subject) = classify_parse_error(&message);
            Receipt {
                schema: SCHEMA_RECEIPT.to_string(),
                plan_sha256,
                status: ReceiptStatus::Rejected,
                checks: vec![Diagnostic::error(code, "parse", subject, message)],
                nodes: Vec::new(),
                budget: BudgetReceipt {
                    limit_forward: 0,
                    used_forward: 0,
                },
                next_action: None,
            }
        }
    }
}

fn classify_parse_error(message: &str) -> (&'static str, String) {
    if let Some(start) = message.find("unknown op `") {
        let rest = &message[start + "unknown op `".len()..];
        let end = rest.find('`').unwrap_or(rest.len());
        return ("node/unknown_op", rest[..end].to_string());
    }
    if message.contains("unknown field") {
        return ("plan/unknown_field", "-".to_string());
    }
    ("plan/parse", "-".to_string())
}

struct Analysis {
    diagnostics: Vec<Diagnostic>,
    nodes: Vec<NodeReceipt>,
    budget: BudgetReceipt,
}

fn analyze(plan: &Plan) -> Analysis {
    let mut diagnostics = Vec::new();

    if plan.schema != SCHEMA_PLAN {
        diagnostics.push(Diagnostic::error(
            "schema/unsupported",
            "schema",
            "schema",
            format!("plan schema must be `{SCHEMA_PLAN}`, got `{}`", plan.schema),
        ));
    }
    if plan.nodes.is_empty() {
        diagnostics.push(Diagnostic::error(
            "plan/empty_nodes",
            "schema",
            "nodes",
            "plan must contain at least one node",
        ));
    }

    // 唯一 id；图中按首次出现解析引用。
    let mut seen: HashMap<&str, usize> = HashMap::new();
    let mut index: HashMap<&str, usize> = HashMap::new();
    for (i, node) in plan.nodes.iter().enumerate() {
        if let Some(prev) = seen.insert(&node.id, i) {
            diagnostics.push(Diagnostic::error(
                "node/duplicate_id",
                "schema",
                node.id.clone(),
                format!("node id `{}` is used by nodes #{prev} and #{i}", node.id),
            ));
        }
        index.entry(&node.id).or_insert(i);
    }

    for node in &plan.nodes {
        validate_params(node, &mut diagnostics);
        validate_outputs(node, &mut diagnostics);
    }
    for node in &plan.nodes {
        validate_inputs(node, &plan.nodes, &index, &mut diagnostics);
    }

    let adjacency = build_adjacency(&plan.nodes, &index);
    report_cycles(&plan.nodes, &adjacency, &mut diagnostics);

    let effective = effective_statuses(&plan.nodes, &index, &mut diagnostics);

    let used_forward = plan
        .nodes
        .iter()
        .zip(effective.iter())
        .filter(|(_, status)| **status == NodeStatus::Ready)
        .fold(0u64, |acc, (node, _)| acc.saturating_add(node.cost.forward));
    let limit_forward = plan.meta.budget.max_forward;
    if used_forward > limit_forward {
        diagnostics.push(Diagnostic::error(
            "budget/exceeded",
            "budget",
            "budget",
            format!("ready nodes require {used_forward} forward, budget allows {limit_forward}"),
        ));
    }

    let nodes = plan
        .nodes
        .iter()
        .zip(effective.iter())
        .map(|(node, status)| NodeReceipt {
            id: node.id.clone(),
            op: node.op.as_str().to_string(),
            status: *status,
            reason: if *status != node.status && *status == NodeStatus::Blocked {
                Some("blocked by non-ready dependency".to_string())
            } else {
                node.reason.clone()
            },
        })
        .collect();

    Analysis {
        diagnostics,
        nodes,
        budget: BudgetReceipt {
            limit_forward,
            used_forward,
        },
    }
}

fn validate_params(node: &PlanNode, diagnostics: &mut Vec<Diagnostic>) {
    match &node.params {
        OpParams::LoadBatches(p) => {
            if p.n_train < 1 {
                range_error(diagnostics, &node.id, "n_train", "must be >= 1", p.n_train);
            }
            if p.batch < 1 {
                range_error(diagnostics, &node.id, "batch", "must be >= 1", p.batch);
            }
            if p.seq_len < 16 {
                range_error(diagnostics, &node.id, "seq_len", "must be >= 16", p.seq_len);
            }
            if let Some(v) = p.n_eval_batches {
                if !(1..=64).contains(&v) {
                    range_error(
                        diagnostics,
                        &node.id,
                        "n_eval_batches",
                        "must be within 1..=64",
                        v,
                    );
                }
            }
        }
        OpParams::MeasureMetric(p) => validate_expr(&p.expr, &node.id, diagnostics),
        OpParams::Intervene(p) => {
            let [lo, hi] = p.slice;
            if lo >= hi {
                diagnostics.push(Diagnostic::error(
                    "slice/invalid",
                    "params",
                    node.id.clone(),
                    format!("intervene slice [{lo}, {hi}] requires lo < hi"),
                ));
            }
            match (p.primitive, p.scale) {
                (Primitive::Scale, None) => diagnostics.push(Diagnostic::error(
                    "params/scale_required",
                    "params",
                    format!("{}.scale", node.id),
                    "`scale` is required when primitive is `scale`",
                )),
                (primitive, Some(_)) if primitive != Primitive::Scale => {
                    diagnostics.push(Diagnostic::error(
                        "params/scale_forbidden",
                        "params",
                        format!("{}.scale", node.id),
                        format!(
                            "`scale` is only allowed when primitive is `scale`, got `{}`",
                            primitive_name(primitive)
                        ),
                    ));
                }
                _ => {}
            }
        }
        OpParams::Compare(p) => {
            if !(200..=100_000).contains(&p.bootstrap) {
                range_error(
                    diagnostics,
                    &node.id,
                    "bootstrap",
                    "must be within 200..=100000",
                    p.bootstrap,
                );
            }
            if !(p.alpha > 0.0 && p.alpha < 1.0) {
                diagnostics.push(Diagnostic::error(
                    "params/range",
                    "params",
                    format!("{}.alpha", node.id),
                    format!("alpha must be in (0, 1), got {}", p.alpha),
                ));
            }
        }
        OpParams::Decide(p) => {
            if !p.min_abs_delta.is_finite() || p.min_abs_delta < 0.0 {
                diagnostics.push(Diagnostic::error(
                    "params/range",
                    "params",
                    format!("{}.min_abs_delta", node.id),
                    format!(
                        "min_abs_delta must be a finite number >= 0, got {}",
                        p.min_abs_delta
                    ),
                ));
            }
        }
        OpParams::NgramStats(p) => {
            if !(1..=5).contains(&p.n) {
                range_error(diagnostics, &node.id, "n", "must be within 1..=5", p.n);
            }
            if let Some(v) = p.max_vocab {
                if v < 1 {
                    range_error(diagnostics, &node.id, "max_vocab", "must be >= 1", v);
                }
            }
        }
    }
}

fn range_error(
    diagnostics: &mut Vec<Diagnostic>,
    node_id: &str,
    field: &str,
    rule: &str,
    value: u64,
) {
    diagnostics.push(Diagnostic::error(
        "params/range",
        "params",
        format!("{node_id}.{field}"),
        format!("{field} {rule}, got {value}"),
    ));
}

fn primitive_name(primitive: Primitive) -> &'static str {
    match primitive {
        Primitive::Ablate => "ablate",
        Primitive::Scale => "scale",
        Primitive::MeanAblate => "mean_ablate",
        Primitive::Shuffle => "shuffle",
        Primitive::ProjectOut => "project_out",
    }
}

fn validate_expr(expr: &Expr, node_id: &str, diagnostics: &mut Vec<Diagnostic>) {
    match expr {
        Expr::Atom(atom) => {
            if let Some(slice) = &atom.slice {
                check_dim(node_id, "expr.slice.dim", &slice.dim, diagnostics);
            }
        }
        Expr::Unary(unary) => validate_expr(&unary.arg, node_id, diagnostics),
        Expr::Binary(binary) => {
            validate_expr(&binary.a, node_id, diagnostics);
            validate_expr(&binary.b, node_id, diagnostics);
        }
    }
}

fn check_dim(node_id: &str, path: &str, dim: &[u64; 2], diagnostics: &mut Vec<Diagnostic>) {
    let [lo, hi] = *dim;
    if lo >= hi {
        diagnostics.push(Diagnostic::error(
            "slice/invalid",
            "params",
            node_id.to_string(),
            format!("{path} [{lo}, {hi}] requires lo < hi"),
        ));
    }
}

fn validate_outputs(node: &PlanNode, diagnostics: &mut Vec<Diagnostic>) {
    if node.outputs.is_empty() {
        diagnostics.push(Diagnostic::error(
            "output/empty",
            "schema",
            node.id.clone(),
            format!(
                "op `{}` must declare at least one output port",
                node.op.as_str()
            ),
        ));
    }
    let expected = node.op.output_type();
    for output in &node.outputs {
        if output.ty != expected {
            diagnostics.push(Diagnostic::error(
                "output/type_mismatch",
                "graph",
                node.id.clone(),
                format!(
                    "output port `{}` is {}, but op `{}` produces {}",
                    output.port,
                    output.ty.as_str(),
                    node.op.as_str(),
                    expected.as_str()
                ),
            ));
        }
    }
}

fn validate_inputs(
    node: &PlanNode,
    nodes: &[PlanNode],
    index: &HashMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) {
    let arity = node.op.input_arity();
    if node.inputs.len() != arity {
        diagnostics.push(Diagnostic::error(
            "input/count",
            "graph",
            node.id.clone(),
            format!(
                "op `{}` expects {arity} input(s), got {}",
                node.op.as_str(),
                node.inputs.len()
            ),
        ));
    }

    for input in &node.inputs {
        let Some(&upstream_idx) = index.get(input.node.as_str()) else {
            diagnostics.push(Diagnostic::error(
                "input/unknown_node",
                "graph",
                node.id.clone(),
                format!(
                    "input `{}` references unknown node `{}`",
                    input.port, input.node
                ),
            ));
            continue;
        };
        let upstream = &nodes[upstream_idx];
        let Some(port) = upstream.outputs.iter().find(|p| p.port == input.port) else {
            diagnostics.push(Diagnostic::error(
                "input/unknown_port",
                "graph",
                node.id.clone(),
                format!(
                    "node `{}` has no output port `{}` (available: {})",
                    input.node,
                    input.port,
                    available_ports(upstream)
                ),
            ));
            continue;
        };
        if node.op == OpKind::LoadBatches {
            continue;
        }
        if !node.op.accepts_input_type(port.ty) {
            diagnostics.push(Diagnostic::error(
                "input/type_mismatch",
                "graph",
                node.id.clone(),
                format!(
                    "op `{}` does not accept {} on input `{}.{}`",
                    node.op.as_str(),
                    port.ty.as_str(),
                    input.node,
                    input.port
                ),
            ));
        }
    }
}

fn available_ports(node: &PlanNode) -> String {
    if node.outputs.is_empty() {
        return "<none>".to_string();
    }
    node.outputs
        .iter()
        .map(|p| p.port.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn build_adjacency(nodes: &[PlanNode], index: &HashMap<&str, usize>) -> Vec<Vec<usize>> {
    let mut adjacency = vec![Vec::new(); nodes.len()];
    for (consumer, node) in nodes.iter().enumerate() {
        for input in &node.inputs {
            if let Some(&producer) = index.get(input.node.as_str()) {
                adjacency[producer].push(consumer);
            }
        }
    }
    adjacency
}

fn report_cycles(nodes: &[PlanNode], adjacency: &[Vec<usize>], diagnostics: &mut Vec<Diagnostic>) {
    if nodes.is_empty() {
        return;
    }
    let mut indegree = vec![0usize; nodes.len()];
    for targets in adjacency {
        for &target in targets {
            indegree[target] += 1;
        }
    }
    let mut queue: VecDeque<usize> = indegree
        .iter()
        .enumerate()
        .filter(|(_, degree)| **degree == 0)
        .map(|(i, _)| i)
        .collect();
    let mut visited = 0usize;
    while let Some(u) = queue.pop_front() {
        visited += 1;
        for &v in &adjacency[u] {
            indegree[v] -= 1;
            if indegree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if visited == nodes.len() {
        return;
    }

    let mut cycle_nodes = BTreeSet::new();
    let mut color = vec![0u8; nodes.len()];
    let mut stack = Vec::new();
    for start in 0..nodes.len() {
        if color[start] == 0 {
            collect_cycle_nodes(start, adjacency, &mut color, &mut stack, &mut cycle_nodes);
        }
    }
    if cycle_nodes.is_empty() {
        // 理论上 Kahn 残留必属于环；保底报告所有仍有入度的节点。
        for (i, degree) in indegree.iter().enumerate() {
            if *degree > 0 {
                cycle_nodes.insert(i);
            }
        }
    }
    let ids: BTreeSet<String> = cycle_nodes.iter().map(|&i| nodes[i].id.clone()).collect();
    let subject = ids.iter().cloned().collect::<Vec<_>>().join(",");
    diagnostics.push(Diagnostic::error(
        "graph/cycle",
        "graph",
        subject,
        format!(
            "dependency cycle involves nodes: {}",
            ids.into_iter().collect::<Vec<_>>().join(", ")
        ),
    ));
}

fn collect_cycle_nodes(
    u: usize,
    adjacency: &[Vec<usize>],
    color: &mut [u8],
    stack: &mut Vec<usize>,
    cycle_nodes: &mut BTreeSet<usize>,
) {
    color[u] = 1;
    stack.push(u);
    for &v in &adjacency[u] {
        match color[v] {
            0 => collect_cycle_nodes(v, adjacency, color, stack, cycle_nodes),
            1 => {
                if let Some(pos) = stack.iter().position(|&x| x == v) {
                    cycle_nodes.extend(stack[pos..].iter().copied());
                }
            }
            _ => {}
        }
    }
    stack.pop();
    color[u] = 2;
}

fn effective_statuses(
    nodes: &[PlanNode],
    index: &HashMap<&str, usize>,
    diagnostics: &mut Vec<Diagnostic>,
) -> Vec<NodeStatus> {
    for node in nodes {
        if matches!(node.status, NodeStatus::Missing | NodeStatus::Blocked)
            && node
                .reason
                .as_deref()
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .is_none()
        {
            diagnostics.push(Diagnostic::error(
                "status/reason_required",
                "status",
                node.id.clone(),
                format!(
                    "node declared `{}` requires a non-empty reason",
                    node.status.as_str()
                ),
            ));
        }
    }

    let mut effective: Vec<NodeStatus> = nodes.iter().map(|n| n.status).collect();
    // 依赖是非 ready 的 ready 节点降级为 blocked；迭代到不动点以处理链式依赖。
    loop {
        let mut changed = false;
        for (i, node) in nodes.iter().enumerate() {
            if effective[i] != NodeStatus::Ready {
                continue;
            }
            let blocked_by_unknown = node
                .inputs
                .iter()
                .any(|input| !index.contains_key(input.node.as_str()));
            let blocked_by_dep = node.inputs.iter().any(|input| {
                index
                    .get(input.node.as_str())
                    .map(|&j| effective[j] != NodeStatus::Ready)
                    .unwrap_or(false)
            });
            if blocked_by_unknown || blocked_by_dep {
                effective[i] = NodeStatus::Blocked;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    for (i, node) in nodes.iter().enumerate() {
        if node.status == NodeStatus::Ready && effective[i] == NodeStatus::Blocked {
            let mut non_ready: BTreeSet<String> = BTreeSet::new();
            for input in &node.inputs {
                match index.get(input.node.as_str()) {
                    Some(&j) if effective[j] != NodeStatus::Ready => {
                        non_ready.insert(format!("{} ({})", input.node, effective[j].as_str()));
                    }
                    None => {
                        non_ready.insert(format!("{} (unknown)", input.node));
                    }
                    _ => {}
                }
            }
            let deps = non_ready.into_iter().collect::<Vec<_>>().join(", ");
            diagnostics.push(Diagnostic::warning(
                "status/blocked_by_dependency",
                "status",
                node.id.clone(),
                format!("node declared `ready` is blocked by non-ready dependency: {deps}"),
            ));
        }
    }

    effective
}
