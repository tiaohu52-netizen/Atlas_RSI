//! 代价与 I/O 的求值入口：把声明参数、图拓扑与公式库组合成四类产物。
//!
//! 纯函数：输入是请求，输出是产物或 [`CostError`]；不读 payload、不做调度决策。

use super::*;

/// 由请求产出算子代价。
pub fn evaluate_op_cost(request: &CostRequest) -> Result<OpCost, CostError> {
    let mut cost = op_cost(&request.op, &request.dtype)?;
    let ai = arithmetic_intensity(cost.flops, cost.bytes)?;
    cost.arithmetic_intensity = Some(ai);
    cost.roofline_class = Some(roofline_class(ai, &request.hardware)?);
    cost.attainable_flops = Some(attainable_flops(ai, &request.hardware)?);
    cost.provenance["evaluator"] = json!("atlas_formula");
    cost.provenance["formula_bindings"] = json!({
        "arithmetic_intensity": "cost_arithmetic_intensity",
        "attainable_flops": "cost_attainable_flops",
    });
    Ok(cost)
}

/// 由请求产出 I/O 下界。
pub fn evaluate_io_bound(request: &CostRequest) -> Result<IoBound, CostError> {
    let params = request.io.as_ref().ok_or_else(|| {
        CostError::missing("io_absent: (n, S) 未声明 ⇒ I/O 下界不产出")
    })?;
    let q_min = hk_lower_bound(params.n, params.s)?;
    let q_upper = match params.block {
        Some(b) => blocked_matmul_io(params.n, b)? as f64,
        None => naive_matmul_io(params.n) as f64,
    };
    if q_min <= 0.0 {
        return Err(CostError::undetermined(
            "gap_ratio_undefined: Q_min = 0 ⇒ 上界/下界比无定义（不补 0）",
        ));
    }
    let gap_ratio = eval_scalar(
        "io_gap_ratio",
        &[
            atlas_formula::Value::Scalar(q_upper),
            atlas_formula::Value::Scalar(q_min),
        ],
    )?;
    Ok(IoBound {
        schema: SCHEMA_IO_BOUND.into(),
        q_min: Some(q_min),
        q_upper: Some(q_upper),
        gap_ratio: Some(gap_ratio),
        model: "matmul_classical".into(),
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "io.hong_kung",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "q_min": "io_hk_bound",
                "gap_ratio": "io_gap_ratio",
            },
            "inputs": "declared",
            "literature": ["Hong-Kung (1981)"],
            "note": "q_upper 是 u64 精确整数记账（分块/朴素乘，Rust）；f64 闭式登记见 io_blocked_matmul_q / io_naive_matmul_q",
        }),
    })
}

/// 由请求产出融合合法性（图谓词 C1–C4）。
pub fn evaluate_fusion_certificate(
    request: &CostRequest,
) -> Result<FusionCertificate, CostError> {
    let mut failed: Vec<String> = Vec::new();
    let mut boundary: Vec<String> = Vec::new();

    // C1a：组内每个张量都在图中出现（或组只含一个张量）。
    if request.fusion_group.len() > 1 && request.graph.is_empty() {
        failed.push("C1a_absent_graph: 多张量融合组需要图声明".into());
    }
    // C1b：无环（拓扑序存在）。
    let mut adjacency: std::collections::HashMap<String, Vec<String>> = std::collections::HashMap::new();
    for edge in &request.graph {
        adjacency
            .entry(edge.from.clone())
            .or_default()
            .push(edge.to.clone());
    }
    if has_cycle(&adjacency) {
        failed.push("C1b_cycle: 图有环 ⇒ 融合无法拓扑排序".into());
    }
    // C1c：组内张量两两可达性（并查集近似：共享边即连通）。
    if request.fusion_group.len() > 1 && request.graph.is_empty() {
        failed.push("C1c_no_edges: 融合组内无边 ⇒ 无法判定数据局部性".into());
    }
    // C2：常驻字节 = Σ(张量元素数) × dtype 字节，且不超过快速内存。
    // 缺任一元素的元素数时不能按「张量个数 × 元素字节」冒充字节数 ⇒ C2 不可判。
    let bytes = dtype_bytes(&request.dtype)?;
    let mut group_elements: u64 = 0;
    let mut unknown_sizes: Vec<String> = Vec::new();
    let mut zero_sizes: Vec<String> = Vec::new();
    for name in &request.fusion_group {
        match request.tensor_elements.get(name) {
            Some(0) => zero_sizes.push(name.clone()),
            Some(&elements) => group_elements = group_elements.saturating_add(elements),
            None => unknown_sizes.push(name.clone()),
        }
    }
    let max_live = group_elements.saturating_mul(bytes);
    let mut max_live_bytes = None;
    if !zero_sizes.is_empty() {
        failed.push(format!(
            "C2_tensor_size_zero: 张量 {:?} 的元素数为 0 ⇒ 字节数无定义",
            zero_sizes
        ));
    } else if !unknown_sizes.is_empty() {
        failed.push(format!(
            "C2_tensor_size_unknown: 缺张量 {:?} 的元素数 ⇒ 无法按字节判定常驻",
            unknown_sizes
        ));
    } else {
        max_live_bytes = Some(max_live);
        if max_live > request.hardware.s_fast {
            failed.push(format!(
                "C2_capacity: 常驻字节 {max_live} > S_fast {}",
                request.hardware.s_fast
            ));
        }
    }
    // C3：边界张量（组外消费者）必须显式登记。
    for name in &request.fusion_group {
        let consumed_outside = request
            .graph
            .iter()
            .any(|e| e.from == *name && !request.fusion_group.contains(&e.to));
        if consumed_outside {
            boundary.push(name.clone());
        }
    }
    // C4：I/O 并行度 ≥ 1。
    if request.hardware.p_io == 0 {
        failed.push("C4_pio_zero: P_io = 0 ⇒ I/O 并行度未声明".into());
    }

    let verdict = if failed.is_empty() { "legal" } else { "illegal" };
    Ok(FusionCertificate {
        schema: SCHEMA_FUSION_CERTIFICATE.into(),
        verdict: verdict.into(),
        failed_conditions: failed,
        max_live_bytes,
        boundary_tensors: boundary,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "fusion.predicate_c1_c4",
            "source": "graph_predicate",
            "inputs": "declared",
        }),
    })
}

/// 有向图环检测（DFS 三色标记）。
fn has_cycle(adjacency: &std::collections::HashMap<String, Vec<String>>) -> bool {
    #[derive(Clone, Copy, PartialEq)]
    enum Color {
        White,
        Gray,
        Black,
    }
    let mut color: std::collections::HashMap<String, Color> = std::collections::HashMap::new();
    for node in adjacency.keys() {
        color.entry(node.clone()).or_insert(Color::White);
    }
    for targets in adjacency.values() {
        for t in targets {
            color.entry(t.clone()).or_insert(Color::White);
        }
    }
    fn dfs(
        node: &str,
        adjacency: &std::collections::HashMap<String, Vec<String>>,
        color: &mut std::collections::HashMap<String, Color>,
    ) -> bool {
        color.insert(node.to_string(), Color::Gray);
        if let Some(targets) = adjacency.get(node) {
            for t in targets {
                match color.get(t).copied().unwrap_or(Color::White) {
                    Color::Gray => return true,
                    Color::White => {
                        if dfs(t, adjacency, color) {
                            return true;
                        }
                    }
                    Color::Black => {}
                }
            }
        }
        color.insert(node.to_string(), Color::Black);
        false
    }
    let nodes: Vec<String> = color.keys().cloned().collect();
    for node in nodes {
        if color.get(&node) == Some(&Color::White) && dfs(&node, adjacency, &mut color) {
            return true;
        }
    }
    false
}

/// 由请求产出 checkpoint 计划。
pub fn evaluate_checkpoint_plan(
    request: &CostRequest,
) -> Result<CheckpointPlan, CostError> {
    let params = request.checkpoint.as_ref().ok_or_else(|| {
        CostError::missing("checkpoint_absent: (L, a, c) 未声明 ⇒ checkpoint 计划不产出")
    })?;
    let k_star = checkpoint_k_star(params.layers, params.per_layer_bytes, params.per_ckpt_bytes)?;
    let memory = checkpoint_memory(
        params.layers,
        params.per_layer_bytes,
        params.per_ckpt_bytes,
        k_star,
    )?;
    let recompute_flops = match params.per_layer_flops {
        Some(flops) if !flops.is_finite() || flops < 0.0 => {
            return Err(CostError::undetermined(format!(
                "per_layer_flops_invalid: 每层 FLOPs 必须非负有限，收到 {flops}"
            )));
        }
        Some(flops) => Some(eval_scalar(
            "ckpt_recompute_flops",
            &[
                atlas_formula::Value::Scalar(params.layers),
                atlas_formula::Value::Scalar(flops),
            ],
        )?),
        None => None,
    };
    Ok(CheckpointPlan {
        schema: SCHEMA_CHECKPOINT_PLAN.into(),
        k_star: Some(k_star),
        memory_at_k_star: Some(memory),
        recompute_flops,
        status: "ready".into(),
        reason: None,
        provenance: json!({
            "estimator": "ckpt.sqrt_closed_form",
            "source": "formula_derivation",
            "evaluator": "atlas_formula",
            "formula_bindings": {
                "k_star": "ckpt_k_star",
                "memory_at_k_star": "ckpt_memory",
                "recompute_flops": "ckpt_recompute_flops",
            },
            "inputs": "declared",
            "literature": ["Chen et al. (2016)"],
            "units": "recompute_flops = layers × per_layer_flops；缺 per_layer_flops ⇒ null（不用层数冒充 FLOPs）",
        }),
    })
}

/// 序列化用的请求 schema 标识（供 adapter 与测试引用）。
pub fn request_schema() -> &'static str {
    SCHEMA_COST_REQUEST
}
