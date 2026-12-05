//! 结构子命令：拓扑结构、训练拓扑、共演化与涌现。

use super::*;

pub(super) fn architecture_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    // 纯结构模式：只给 --weights（无 config）→ 直接按真实张量形状输出结构，零 config 依赖。
    if args.positional.is_empty() {
        let weights = args.flag("weights").ok_or_else(|| {
            Fault::Usage("architecture 需要 <config.json>，或 --weights <模型文件/目录> 走纯结构模式".into())
        })?;
        let index = read_weight_index(Path::new(weights))?;
        let structure = structure_from_index(&index);
        let top_k = opt_number(&args, "top-k", 0) as i64;
        let active = active_params(&structure, top_k);
        crate::jsonio::emit(&args, &structure)?;
        eprintln!(
            "rsi architecture (structure-only): {} 层，{} 张量，n_params={}，active_params={}（top-k {}），is_moe={}，n_experts={}，{} 种层型",
            structure.n_layers, index.tensors.len(), structure.n_params, active, top_k,
            structure.is_moe, structure.n_experts, structure.layer_kinds.len(),
        );
        let roles = atlas_recursion::params_by_role(&structure);
        let mut ranked: Vec<(&String, &i64)> = roles.iter().collect();
        ranked.sort_by(|a, b| b.1.cmp(a.1));
        let breakdown = ranked.iter().take(8).map(|(r, p)| format!("{r}={p}")).collect::<Vec<_>>().join("，");
        eprintln!("  按角色分解（top8）：{breakdown}");
        return Ok(());
    }
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("architecture 需要 <config.json>（HF 风格架构 config，只读元数据）".into())
    })?;
    let config: serde_json::Value = crate::jsonio::read_json(Path::new(path))?;
    let map = config
        .as_object()
        .ok_or_else(|| Fault::Usage("config.json 必须是 JSON 对象".into()))?
        .clone();
    let request = TopologyRealRequest {
        source: args.flag("source").unwrap_or(path).to_string(),
        config: map,
        seed: opt_number(&args, "seed", 7),
        bytes_per_element: opt_number(&args, "bytes", 2),
    };
    let (report, violations) = match args.flag("weights") {
        Some(weights_path) => {
            let index = read_weight_index(Path::new(weights_path))?;
            let top_k = opt_number(&args, "top-k", 0) as i64;
            let report = run_topology_real_with_weights(&request, &index.tensors, top_k)
                .map_err(|error| Fault::Runtime(format!("形状驱动拓扑失败：{}", error.reason())))?;
            let violations = topology_real_weight_violations(&report, &index.tensors, top_k);
            (report, violations)
        }
        None => {
            let report = run_topology_real(&request)
                .map_err(|error| Fault::Runtime(format!("拓扑真实构造失败：{}", error.reason())))?;
            let violations = topology_real_violations(&report);
            (report, violations)
        }
    };
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "拓扑真实复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let first = &report.architecture.blocks[0];
    eprintln!(
        "rsi architecture: {} 层 hidden={} heads={}/kv={}；{} 条结构读数；种植 {} 张量；证书 params_mode={} loss_relevance={}",
        report.architecture.blocks.len(),
        first.d_model,
        first.heads,
        first.kv_heads.unwrap_or(first.heads),
        report.readouts.len(),
        report.planted_weights.len(),
        report.certificate.params_mode,
        report.certificate.loss_relevance,
    );
    Ok(())
}

/// 读模型真实结构（张量名→形状，无载荷）：.safetensors / .index.json / 含分片的目录。
/// 目录形态：有 `model.safetensors.index.json` 走分片；否则读其下 `model.safetensors`。
fn read_weight_index(path: &Path) -> Result<WeightIndex, Fault> {
    let name = path.to_string_lossy();
    let index = if name.ends_with(".gguf") {
        read_gguf_index(path)
    } else if path.is_dir() {
        if path.join("model.safetensors.index.json").exists() {
            read_sharded_safetensors(path)
        } else {
            read_safetensors_index(path.join("model.safetensors"))
        }
    } else if name.ends_with(".index.json") {
        read_sharded_safetensors(path)
    } else {
        read_safetensors_index(path)
    };
    index.map_err(|e| Fault::Runtime(format!("读取模型结构失败：{e}")))
}

pub(super) fn train_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("train 需要 <config.json>（HF 风格架构 config；小拓扑，内存受 vocab×hidden 限）".into())
    })?;
    let config: serde_json::Value = crate::jsonio::read_json(Path::new(path))?;
    let map = config
        .as_object()
        .ok_or_else(|| Fault::Usage("config.json 必须是 JSON 对象".into()))?
        .clone();
    let (architecture, _meta) = import_topology(&map, opt_number(&args, "bytes", 2))
        .map_err(|error| Fault::Runtime(format!("拓扑导入失败：{}", error.reason())))?;
    let request = TopologyTrainRequest {
        source: args.flag("source").unwrap_or(path).to_string(),
        architecture,
        seed: opt_number(&args, "seed", 7),
        learning_rate: opt_number(&args, "lr", 0.5),
        steps: opt_number(&args, "steps", 2),
        batch: opt_number(&args, "batch", 4),
        classes: opt_number(&args, "classes", 8),
        init_scale: opt_number(&args, "init-scale", 0.1),
    };
    let report = run_topology_train(&request)
        .map_err(|error| Fault::Runtime(format!("训练动力学测量失败：{}", error.reason())))?;
    let violations = topology_train_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "训练动力学复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi train: {} 层 hidden={} inter={}；loss {:.4} → {:.4}（loss 无关，测梯度结构）；逐层梯度范数 {:?}",
        report.layers,
        report.hidden,
        report.intermediate,
        report.initial_loss,
        report.final_loss,
        report.dynamics.iter().map(|d| d.grad_norm).collect::<Vec<_>>(),
    );
    Ok(())
}

pub(super) fn coevolve_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let request = if let Some(path) = args.positional.first() {
        crate::jsonio::read_json::<CoevolutionRequest, _>(Path::new(path))?
    } else {
        CoevolutionRequest::standard(opt_number(&args, "seed", 7u64))
    };
    let report = run_coevolution(&request)
        .map_err(|error| Fault::Runtime(format!("共进化失败：{}", error.reason())))?;
    let violations = coevolution_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "共进化复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    eprintln!(
        "rsi coevolve: 有效挑战 {}；Atlas 接受改进 {}；开放缺口 {}；构造投影接受 {}/{}；Atlas 投影接受 {}/{}",
        report.accepted_challenges,
        report.accepted_atlas_improvements,
        report.open_atlas_gaps,
        report.constructor_projection.accepted_transitions,
        report.constructor_projection.attempted_transitions,
        report.atlas_projection.accepted_transitions,
        report.atlas_projection.attempted_transitions,
    );
    Ok(())
}

pub(super) fn emerge_command(argv: &[String]) -> Result<(), Fault> {
    let args = Args::parse(argv, &[])?;
    let path = args.positional.first().ok_or_else(|| {
        Fault::Usage("emerge 需要 <request.json>（显式声明矩阵族/尺度/目标/扫描）".into())
    })?;
    let request: EmergenceRequest = crate::jsonio::read_json(Path::new(path))?;
    let report = run_emergence(&request)
        .map_err(|error| Fault::Runtime(format!("涌现实验失败：{}", error.reason())))?;
    let violations = emergence_violations(&report);
    if !violations.is_empty() {
        return Err(Fault::Runtime(format!(
            "涌现复算自检失败（Atlas 缺陷）：{}",
            violations.join("；")
        )));
    }
    crate::jsonio::emit(&args, &report)?;
    let accepted = report
        .conclusions
        .iter()
        .filter(|item| item.status == "accepted_held_out_scaling")
        .count();
    eprintln!(
        "rsi emerge: {} 族 × {} 目标，观测 {}；sealed 接受公式 {}/{}；二阶律 {}；扫描 {}",
        report.request.families.len(),
        report.request.targets.len(),
        report.observations.len(),
        accepted,
        report.conclusions.len(),
        report.exponent_meta_laws.len(),
        report.aspect_scans.len(),
    );
    Ok(())
}
