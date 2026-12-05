//! 「同一数学式只有一条登记行」的接线检查。
//!
//! 判的是**登记形状**：一条 id 持有算式，同式的另一条退化成到它的显式引用
//! （formula X(...) = Y(...)）。算式数值对不对由求值内核与各 crate 的值对照负责，
//! 本文件不重写任何数学，只把「哪条持有算式」这件事钉成可复跑的断言。
//!
//! normalize 的 dependencies 存的是被引用定义的**规范摘要**（不是名字），
//! 所以「引用关系」与「摘要不相同」这两条断言合起来就是：算式只在目标那条登记行里。

use std::collections::BTreeMap;

use crate::normalize::{normalize_sources, NormalizeOptions};
use crate::{library, Value};

/// 已收口的同式双登记：(退化成显式引用的 id, 持有算式的 id)。
const ALIASES: [(&str, &str); 5] = [
    ("rwalk_spectral_gap", "mc_spectral_gap"),
    ("estimator_mean", "train_mean"),
    ("regret_leading", "online_hedge_bound"),
    ("csbound_coherence", "csrec_l0_uniqueness_bound"),
    ("tensorid_cp_bound", "tensor_cp_rank_upper_bound"),
];

/// 生成清单里 port_bindings 的块（花括号内文本），用于逐字核验端口绑定。
fn port_binding_blocks(manifest: &str) -> Vec<&str> {
    let mut blocks = Vec::new();
    let mut at = 0usize;
    while let Some(rel) = manifest[at..].find("\"port_bindings\":") {
        let key_end = at + rel + "\"port_bindings\":".len();
        let open_rel = match manifest[key_end..].find('{') {
            Some(value) => value,
            None => break,
        };
        let open = key_end + open_rel;
        let bytes = manifest.as_bytes();
        let mut depth = 0usize;
        let mut index = open;
        let mut in_string = false;
        let mut escaped = false;
        while index < manifest.len() {
            let byte = bytes[index];
            if in_string {
                if escaped {
                    escaped = false;
                } else if byte == b'\\' {
                    escaped = true;
                } else if byte == b'"' {
                    in_string = false;
                }
            } else if byte == b'"' {
                in_string = true;
            } else if byte == b'{' {
                depth += 1;
            } else if byte == b'}' {
                depth -= 1;
                if depth == 0 {
                    break;
                }
            }
            index += 1;
        }
        if index > open {
            blocks.push(&manifest[open..index]);
            at = index + 1;
        } else {
            break;
        }
    }
    blocks
}

/// 一条摘要碰撞组的裁定。
struct Collision {
    /// 规范摘要（sha256:...）。
    digest: &'static str,
    /// 组内成员及其接线站点。
    members: &'static [Member],
}

/// 组内成员在生成产物里的接线站点。
struct Member {
    /// 公式 id。
    name: &'static str,
    /// 生产端口键；空 = 该成员不绑定生产端口。
    ports: &'static [&'static str],
    /// 端口的生产 crate；同一端口键由多个 crate 复用时靠它区分。
    producers: &'static [&'static str],
    /// 非端口站点。
    site: Site,
}

/// 非端口站点类别。
#[derive(PartialEq, Eq)]
enum Site {
    /// 绑定到生产端口（见 ports）。
    Ports,
    /// 登记在 formula_declared_not_produced。
    Declared,
    /// 登记在 formula_consumed_by。
    IrConsumer,
    /// 三份台账都没有绑定站点。
    None,
}

/// 摘要碰撞裁定台账：digest 相等只证明两条登记行 alpha-等价（同一算式），不证明它们是同一个量。
///
/// 每条成员记录它在生成产物里的接线站点：
///
/// * ports 非空：成员绑定到这些生产端口键，绑定对（端口键，公式 id）必须在
///   integration/formula_execution_manifest.json 的 port_bindings 块里逐字出现；
///   同一组内两个成员共用端口键时，producers 必须不同，否则接线事实无法区分它们。
/// * site = Declared：成员登记在 integration/formula_declared_not_produced.json。
/// * site = IrConsumer：成员登记在 integration/formula_consumed_by.json。
/// * site = None：成员在三份台账里都没有绑定站点；本测试核验它不出现在任何 port_bindings 块，
///   也不出现在两份例外/消费台账里。
const COLLISIONS: &[Collision] = &[
    Collision {
        digest: "sha256:6b8f8442ba0d1183bcb581864486f176fd57cb132f2600ae7109576f513d591a",
        members: &[
            Member { name: "actsparsity_dead_neurons", ports: &["dead_neuron_count"], producers: &["atlas-actsparsity"], site: Site::Ports },
            Member { name: "ad_full_jacobian_forward", ports: &["full_jacobian_forward_flops"], producers: &["atlas-adcost"], site: Site::Ports },
            Member { name: "ad_tape_io_bytes", ports: &["reverse_tape_io_bytes"], producers: &["atlas-adcost"], site: Site::Ports },
            Member { name: "analysis_fixpoint_bound", ports: &["fixpoint_iteration_bound"], producers: &["atlas-analysis"], site: Site::Ports },
            Member { name: "ckpt_recompute_flops", ports: &["recompute_flops"], producers: &["atlas-cost"], site: Site::Ports },
            Member { name: "dp_basic_composition", ports: &["basic_composition"], producers: &["atlas-dp"], site: Site::Ports },
            Member { name: "fem_cea", ports: &["cea_bound"], producers: &["atlas-fem"], site: Site::Ports },
            Member { name: "game_matrix_size", ports: &["matrix_size"], producers: &["atlas-game"], site: Site::Ports },
            Member { name: "modelcheck_ctl", ports: &["ctl_complexity", "state_exploration_bound"], producers: &["atlas-modelcheck"], site: Site::Ports },
            Member { name: "onlinesoftmax_roundoff", ports: &["roundoff_growth"], producers: &["atlas-online-softmax"], site: Site::Ports },
            Member { name: "parallel_communication", ports: &["communication_volume"], producers: &["atlas-parallel"], site: Site::Ports },
            Member { name: "qmc_koksma_hlawka", ports: &["koksma_hlawka_bound"], producers: &["atlas-qmc"], site: Site::Ports },
            Member { name: "race_detection_complexity", ports: &["detection_complexity"], producers: &["atlas-race"], site: Site::Ports },
            Member { name: "scaled_value", ports: &[], producers: &[], site: Site::IrConsumer },
            Member { name: "ssa_dominance_complexity", ports: &["dominance_complexity"], producers: &["atlas-ssa"], site: Site::Ports },
            Member { name: "ssm_state_dim", ports: &["state_dim"], producers: &["atlas-ssm"], site: Site::Ports },
            Member { name: "train_positions", ports: &["positions"], producers: &["atlas-train"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:898248c2efa6c5b91e9fd3479dbb8f2a1369a0e3bca9d5c8ae96d9bf6c02d0f9",
        members: &[
            Member { name: "causal_adjustment_terms", ports: &["adjustment_terms"], producers: &["atlas-causal"], site: Site::Ports },
            Member { name: "fmm_flops", ports: &["fmm_flops_order"], producers: &["atlas-fmm"], site: Site::Ports },
            Member { name: "format_lr_states", ports: &[], producers: &[], site: Site::None },
            Member { name: "iter_conv_stationary_rate", ports: &["rate_stationary"], producers: &["atlas-iterconv"], site: Site::Ports },
            Member { name: "lipschitz_product", ports: &["lipschitz_bound"], producers: &["atlas-lipschitz"], site: Site::Ports },
            Member { name: "mg_v_cycle_order", ports: &["v_cycle_order"], producers: &["atlas-mg"], site: Site::Ports },
            Member { name: "mm_strassen_error_factor", ports: &["strassen_error_factor"], producers: &["atlas-mmcomplex"], site: Site::Ports },
            Member { name: "optlegit_dependence_length", ports: &[], producers: &[], site: Site::None },
            Member { name: "pde_amplification_bound", ports: &[], producers: &[], site: Site::Declared },
            Member { name: "posenc_independent_frequencies", ports: &["independent_frequencies"], producers: &["atlas-posenc"], site: Site::Ports },
            Member { name: "progver_wp_depth", ports: &[], producers: &[], site: Site::None },
            Member { name: "repro_dependency_closure", ports: &["dependency_closure"], producers: &["atlas-repro"], site: Site::Ports },
            Member { name: "ssa_phi_bound", ports: &[], producers: &[], site: Site::Declared },
            Member { name: "typesys_derivation", ports: &[], producers: &[], site: Site::Declared },
        ],
    },
    Collision {
        digest: "sha256:fa1250c6b97e438ab7986202004c3c042c63ea7f1b4cb2526ffe44d1fa094d02",
        members: &[
            Member { name: "amortized_aggregate", ports: &["aggregate_amortized"], producers: &["atlas-amortized"], site: Site::Ports },
            Member { name: "approxratio_integrality_gap", ports: &["integrality_gap"], producers: &["atlas-approxratio"], site: Site::Ports },
            Member { name: "approxratio_ratio", ports: &["ratio"], producers: &["atlas-approxratio"], site: Site::Ports },
            Member { name: "cacheio_scan", ports: &["scan_io"], producers: &["atlas-cacheio"], site: Site::Ports },
            Member { name: "fmm_speedup_ratio", ports: &["speedup_ratio"], producers: &["atlas-fmm"], site: Site::Ports },
            Member { name: "io_gap_ratio", ports: &["gap_ratio"], producers: &["atlas-cost"], site: Site::Ports },
            Member { name: "parallel_speedup", ports: &["speedup"], producers: &["atlas-parallel"], site: Site::Ports },
            Member { name: "population_variance", ports: &[], producers: &[], site: Site::IrConsumer },
            Member { name: "streaming_competitive_ratio", ports: &["competitive_ratio"], producers: &["atlas-streaming"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:45430ffb0e41ed038b7f87fb8018ee6286d0708c3572ed84e8b6bdf55bad34e0",
        members: &[
            Member { name: "arch_gqa_compression_ratio", ports: &[], producers: &[], site: Site::None },
            Member { name: "cost_arithmetic_intensity", ports: &[], producers: &[], site: Site::None },
            Member { name: "cost_machine_balance", ports: &[], producers: &[], site: Site::None },
            Member { name: "mm_speedup_ratio", ports: &["speedup_ratio"], producers: &["atlas-mmcomplex"], site: Site::Ports },
            Member { name: "qmc_rate_ratio", ports: &["rate_ratio"], producers: &["atlas-qmc"], site: Site::Ports },
            Member { name: "train_effect_size", ports: &["chapter_effect_size"], producers: &["atlas-train"], site: Site::Ports },
            Member { name: "train_share", ports: &["active_fraction", "backward_share", "kl_share", "update_share"], producers: &["atlas-train"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:5bf79747f7b3dbe4462c95726dae57ed7453fe0c2af0b8d3f6bbb1c5b0899cb0",
        members: &[
            Member { name: "fmm_barnes_hut_error", ports: &["barnes_hut_error"], producers: &["atlas-fmm"], site: Site::Ports },
            Member { name: "fmm_direct_flops", ports: &["direct_flops_order"], producers: &["atlas-fmm"], site: Site::Ports },
            Member { name: "inv_tikhonov_bias_sq", ports: &["bias_sq"], producers: &["atlas-invreg"], site: Site::Ports },
            Member { name: "qtrain_bias", ports: &["gradient_bias"], producers: &["atlas-qtrain"], site: Site::Ports },
            Member { name: "rewrite_critical_pairs", ports: &["critical_pairs_bound"], producers: &["atlas-rewrite"], site: Site::Ports },
            Member { name: "square", ports: &[], producers: &[], site: Site::IrConsumer },
        ],
    },
    Collision {
        digest: "sha256:4016fe55a737982fc095871f639529c8b79f96c6c35fb088c9690ec3c9f4fdee",
        members: &[
            Member { name: "lp_klee_minty", ports: &["klee_minty_worst_case"], producers: &["atlas-lpcomplex"], site: Site::Ports },
            Member { name: "sparseatt_patterns", ports: &["pattern_count_bound"], producers: &["atlas-sparseatt"], site: Site::Ports },
            Member { name: "symexec_paths", ports: &["path_count_bound"], producers: &["atlas-symexec"], site: Site::Ports },
            Member { name: "synth_search_space", ports: &["search_space"], producers: &["atlas-synth"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:236e7809a0ad750133c5b171d78a2547b38a613a0213c209e0d546b5067861ae",
        members: &[
            Member { name: "arch_gqa_kv_cache_bytes", ports: &["kv_cache_bytes"], producers: &["atlas-attention"], site: Site::Ports },
            Member { name: "arch_gqa_mha_cache_bytes", ports: &["mha_cache_bytes"], producers: &["atlas-attention"], site: Site::Ports },
            Member { name: "cost_matmul_flops", ports: &[], producers: &[], site: Site::None },
        ],
    },
    Collision {
        digest: "sha256:b45c656b56cc538412898d5a694854d9a57992baa5301aaa4315f95c22ae23e3",
        members: &[
            Member { name: "distill_temperature_scaling", ports: &["temperature_scaling"], producers: &["atlas-distill"], site: Site::Ports },
            Member { name: "stationary_convex", ports: &["stationary_bound"], producers: &["atlas-stationary"], site: Site::Ports },
            Member { name: "streaming_heavy_hitter_space", ports: &["heavy_hitter_space"], producers: &["atlas-streaming"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:e0bdfcbbd7974f16fb453d082b8e78fe076af9a5e50678410d2021a02a215321",
        members: &[
            Member { name: "matfun_condition_number", ports: &["condition_number"], producers: &["atlas-matfun"], site: Site::Ports },
            Member { name: "mi_miller_madow", ports: &["miller_madow_bias"], producers: &["atlas-mi"], site: Site::Ports },
            Member { name: "pde_cfl", ports: &["cfl_number"], producers: &["atlas-pdestab"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:09d65b10c8fed53ceeacddc9e4562e6e2afb8dabb8266fea97fbbb8882311c2f",
        members: &[
            Member { name: "distill_error", ports: &["total_error"], producers: &["atlas-distill"], site: Site::Ports },
            Member { name: "inv_tikhonov_error", ports: &["total_error"], producers: &["atlas-invreg"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:1dda6fee95106cf9b8efa6655fc19c2c55a8ad936f4550a0f0237c2895207f85",
        members: &[
            Member { name: "qmc_mc_rate", ports: &["mc_rate"], producers: &["atlas-qmc"], site: Site::Ports },
            Member { name: "rff_error", ports: &["error_bound"], producers: &["atlas-rff"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:26b920086617098457a369efbf42fa9e95c78bb790be508a0332fbb7654aa3da",
        members: &[
            Member { name: "gnn_wl_rounds", ports: &["wl_rounds_bound"], producers: &["atlas-gnn"], site: Site::Ports },
            Member { name: "numeric_depth_serial", ports: &["topology.depth_k"], producers: &["atlas-numeric"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:45a6331c40114d413bb81891019679dc2a03a425d98d67beeb4aead863159bdc",
        members: &[
            Member { name: "fmm_truncation_factor", ports: &["truncation_error"], producers: &["atlas-fmm"], site: Site::Ports },
            Member { name: "inv_tikhonov_bias", ports: &["bias"], producers: &["atlas-invreg"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:474f32e1e069dc06e28f55f1337396705dc4ea33bcd5b85a2b72b92bf111dfdc",
        members: &[
            Member { name: "sde_em_weak_order", ports: &["em_weak_order"], producers: &["atlas-sde"], site: Site::Ports },
            Member { name: "sde_milstein_strong_order", ports: &["milstein_strong_order"], producers: &["atlas-sde"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:5b752be2d72af760db7420e7aad7f20f2fd9afedc6d90e68488193bb42be8afd",
        members: &[
            Member { name: "lp_duality_gap", ports: &["duality_gap"], producers: &["atlas-lpcomplex"], site: Site::Ports },
            Member { name: "netflow_duality_gap", ports: &["duality_gap"], producers: &["atlas-netflow"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:5f65464f64242a25abae7f1a139c6bdfca798aa3258690511989bb366b6336eb",
        members: &[
            Member { name: "oracle_nonsmooth", ports: &["nonsmooth_lower_bound"], producers: &["atlas-oracle"], site: Site::Ports },
            Member { name: "stationary_nonconvex", ports: &["stationary_bound"], producers: &["atlas-stationary"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:628b34bcec9ca44e2620d97f33ebd46da1e79362013978164a68e6156be1049b",
        members: &[
            Member { name: "moe_max_load_ratio", ports: &["max_load_ratio"], producers: &["atlas-moe"], site: Site::Ports },
            Member { name: "moe_min_zero_drop_capacity", ports: &[], producers: &[], site: Site::None },
        ],
    },
    Collision {
        digest: "sha256:7e8785e695d085ba3ec0034533c10f566bdb0d97c686653b8efe58d5927c3a32",
        members: &[
            Member { name: "nystrom_leverage_term", ports: &["leverage_term"], producers: &["atlas-nystrom"], site: Site::Ports },
            Member { name: "scaled_ratio", ports: &[], producers: &[], site: Site::IrConsumer },
        ],
    },
    Collision {
        digest: "sha256:928a220ecc4245d52b36f5960e32ba8423a806281d27bed9f785d07d8154f57b",
        members: &[
            Member { name: "actsparsity_rate", ports: &["sparsity"], producers: &["atlas-actsparsity"], site: Site::Ports },
            Member { name: "mc_spectral_gap", ports: &["spectral_gap"], producers: &["atlas-mixing"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:9d3022099aafe11ced4b78b7df365eaf2d74f5680610ac96b4cf7bbe1b58d48a",
        members: &[
            Member { name: "depthsep_advantage", ports: &["advantage"], producers: &["atlas-depthsep"], site: Site::Ports },
            Member { name: "matfun_exp_norm_bound", ports: &["exp_norm_bound"], producers: &["atlas-matfun"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:a9c605f0f1c459b901b01a6f572ab276dc28636fc2f98f21b4501bfdd1c3dab5",
        members: &[
            Member { name: "slice_stack_mean", ports: &[], producers: &[], site: Site::IrConsumer },
            Member { name: "train_mean_direction_matrix", ports: &["mean_human_wrong_direction"], producers: &["atlas-train"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:c5a38caa3c4ae66f1834ccabd7268471461945b5b2031026db1d72ad8a000a11",
        members: &[
            Member { name: "online_ftrl_bound", ports: &["ftrl_bound"], producers: &["atlas-online"], site: Site::Ports },
            Member { name: "scalar_sqrt", ports: &["chapter_sd_delta"], producers: &["atlas-train"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:d3c596a60504a02a94045b53b477b12da32bacabd4d9ec59afe99db2c84dffc7",
        members: &[
            Member { name: "fft_spectral_error", ports: &["spectral_error_bound"], producers: &["atlas-fft"], site: Site::Ports },
            Member { name: "ntk_convergence", ports: &["convergence_factor"], producers: &["atlas-ntk"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:e8e74b2f15b795d9310a80de2806d5b901dbc6d0f4e3820278d7f7f4c095b8b2",
        members: &[
            Member { name: "query_binary_search", ports: &["binary_search_queries"], producers: &["atlas-query"], site: Site::Ports },
            Member { name: "sparsefill_elimination_height", ports: &["elimination_height"], producers: &["atlas-sparsefill"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:ed91288ad9b141642d48b1312bfa7888f41b4b061fa4e1a55b9e81fda0c20405",
        members: &[
            Member { name: "numeric_measured_ratio", ports: &["measured_ratio"], producers: &["atlas-numeric"], site: Site::Ports },
            Member { name: "numeric_sum_condition", ports: &["condition_number"], producers: &["atlas-numeric"], site: Site::Ports },
        ],
    },
    Collision {
        digest: "sha256:f9046e12d86f93e73ebd75490c4e57ba2cda5c03f344629d513390f5398c36cb",
        members: &[
            Member { name: "nla_bound_lu_gepp", ports: &[], producers: &[], site: Site::None },
            Member { name: "nla_bound_normal_equations_ls", ports: &[], producers: &[], site: Site::None },
        ],
    },
];

#[test]
fn every_expression_has_exactly_one_registration_row() {
    let document = normalize_sources(&[], &[], &NormalizeOptions::default())
        .unwrap_or_else(|problem| panic!("分发公式库规范化失败：{problem}"));
    for (alias, owner) in ALIASES {
        let alias_row = document
            .get(alias)
            .unwrap_or_else(|| panic!("公式库里没有 {alias}"));
        let owner_row = document
            .get(owner)
            .unwrap_or_else(|| panic!("公式库里没有 {owner}"));
        // 引用这条登记行的体里必须出现目标定义的规范摘要。
        assert!(
            alias_row.dependencies.iter().any(|dep| dep == &owner_row.digest),
            "{alias} 必须显式引用 {owner}（其定义摘要），实际依赖 {:?}",
            alias_row.dependencies
        );
        assert!(
            !owner_row.dependencies.iter().any(|dep| dep == &alias_row.digest),
            "{owner} 反向依赖 {alias} ⇒ 循环登记"
        );
        // 摘要只认定义内容（名字不参与）：同摘要 ⇒ 同一算式被两条登记行各自声明。
        assert_ne!(
            alias_row.digest, owner_row.digest,
            "{alias} 与 {owner} 摘要相同 ⇒ 同一算式被两条登记行各自声明"
        );
    }
}

#[test]
fn aliased_rows_evaluate_to_the_definition_value() {
    let lib = library();
    let scalar = |name: &str, args: &[Value]| -> f64 {
        match lib.eval(name, args).unwrap().unwrap() {
            Value::Scalar(value) => value,
            other => panic!("{name} 应返回标量，得到 {other:?}"),
        }
    };
    for lambda2 in [0.25, 0.5, 0.9] {
        let by_alias = scalar("rwalk_spectral_gap", &[Value::Scalar(lambda2)]);
        let by_owner = scalar("mc_spectral_gap", &[Value::Scalar(lambda2)]);
        assert_eq!(by_alias, by_owner, "λ₂ = {lambda2} 上引用与定义必须同值");
    }
    for dims in [(3.0, 4.0, 5.0), (2.0, 7.0, 11.0)] {
        let (d1, d2, d3) = dims;
        let by_alias = scalar(
            "tensorid_cp_bound",
            &[Value::Scalar(d1), Value::Scalar(d2), Value::Scalar(d3)],
        );
        let by_owner = scalar(
            "tensor_cp_rank_upper_bound",
            &[Value::Scalar(d1), Value::Scalar(d2), Value::Scalar(d3)],
        );
        assert_eq!(
            by_alias, by_owner,
            "(d1,d2,d3) = {dims:?} 上引用与定义必须同值"
        );
    }
    let sample = vec![1.0, 2.0, 2.0, 7.0];
    let by_alias = scalar("estimator_mean", &[Value::Vector(sample.clone())]);
    let by_owner = scalar("train_mean", &[Value::Vector(sample)]);
    assert_eq!(by_alias, by_owner, "mean 的引用与定义必须同值");
    let (t, n_experts) = (16.0, 4.0);
    let by_alias = scalar(
        "regret_leading",
        &[Value::Scalar(t), Value::Scalar(n_experts)],
    );
    let by_owner = scalar(
        "online_hedge_bound",
        &[Value::Scalar(t), Value::Scalar(n_experts)],
    );
    assert_eq!(by_alias, by_owner, "Hedge 遗憾界的引用与定义必须同值");
    for mu in [0.25, 0.5, 0.9, 2.0] {
        let by_alias = scalar("csbound_coherence", &[Value::Scalar(mu)]);
        let by_owner = scalar("csrec_l0_uniqueness_bound", &[Value::Scalar(mu)]);
        assert_eq!(by_alias, by_owner, "μ = {mu} 上引用与定义必须同值");
    }
}

/// 任何摘要碰撞组都必须被裁定：要么整组在 COLLISIONS 台账里逐条给出接线站点，
/// 要么由 ALIASES 收口（组因此消失）。新出现的碰撞没有台账条目即失败。
#[test]
fn every_digest_collision_is_adjudicated() {
    let manifest = include_str!("../../../../integration/formula_execution_manifest.json");
    let declared = include_str!("../../../../integration/formula_declared_not_produced.json");
    let consumed = include_str!("../../../../integration/formula_consumed_by.json");
    let blocks = port_binding_blocks(manifest);
    let document = normalize_sources(&[], &[], &NormalizeOptions::default())
        .unwrap_or_else(|problem| panic!("分发公式库规范化失败：{problem}"));
    let mut groups: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for definition in &document.definitions {
        if definition.kind == "formula" {
            groups
                .entry(definition.digest.as_str())
                .or_default()
                .push(definition.name.as_str());
        }
    }
    let collisions: Vec<(&str, Vec<&str>)> = groups
        .into_iter()
        .filter(|(_, names)| names.len() > 1)
        .collect();
    for (digest, names) in &collisions {
        let entry = COLLISIONS
            .iter()
            .find(|collision| collision.digest == *digest)
            .unwrap_or_else(|| panic!("摘要碰撞组 {digest} 未裁定（成员 {names:?}）"));
        let mut expected: Vec<&str> = entry.members.iter().map(|member| member.name).collect();
        expected.sort_unstable();
        let mut actual: Vec<&str> = names.clone();
        actual.sort_unstable();
        assert_eq!(
            actual, expected,
            "碰撞组 {digest} 的台账成员必须与公式库逐字一致"
        );
    }
    for entry in COLLISIONS {
        assert!(
            collisions.iter().any(|(digest, _)| *digest == entry.digest),
            "台账条目 {} 已不再是碰撞组",
            entry.digest
        );
        for member in entry.members {
            match member.site {
                Site::Ports => {
                    assert!(
                        !member.ports.is_empty(),
                        "{} 声明了 Ports 站点却没有端口键",
                        member.name
                    );
                    for port in member.ports {
                        let key = format!("\"{}\"", port);
                        let owner = format!("\"{}\"", member.name);
                        assert!(
                            blocks
                                .iter()
                                .any(|block| block.contains(&key) && block.contains(&owner)),
                            "生成清单的 port_bindings 里找不到绑定对 {port} -> {}",
                            member.name
                        );
                    }
                }
                Site::Declared => {
                    assert!(
                        declared.contains(&format!("\"formula_id\": \"{}\"", member.name)),
                        "formula_declared_not_produced 里找不到 {}",
                        member.name
                    );
                }
                Site::IrConsumer => {
                    assert!(
                        consumed.contains(&format!("\"formula_id\": \"{}\"", member.name)),
                        "formula_consumed_by 里找不到 {}",
                        member.name
                    );
                }
                Site::None => {
                    let owner = format!("\"{}\"", member.name);
                    assert!(
                        !blocks.iter().any(|block| block.contains(&owner)),
                        "{} 声明为无绑定，但生成清单的 port_bindings 里有它",
                        member.name
                    );
                    assert!(
                        !declared.contains(&format!("\"formula_id\": \"{}\"", member.name)),
                        "{} 声明为无绑定，但 formula_declared_not_produced 里有它",
                        member.name
                    );
                    assert!(
                        !consumed.contains(&format!("\"formula_id\": \"{}\"", member.name)),
                        "{} 声明为无绑定，但 formula_consumed_by 里有它",
                        member.name
                    );
                }
            }
        }
        for (index, left) in entry.members.iter().enumerate() {
            for right in &entry.members[index + 1..] {
                let shared: Vec<&'static str> = left
                    .ports
                    .iter()
                    .filter(|port| right.ports.contains(port))
                    .copied()
                    .collect();
                if shared.is_empty() {
                    continue;
                }
                assert!(
                    !left
                        .producers
                        .iter()
                        .any(|producer| right.producers.contains(producer)),
                    "{} 与 {} 共用端口 {shared:?} 且生产 crate 相同，接线事实无法区分",
                    left.name,
                    right.name
                );
            }
        }
    }
}

