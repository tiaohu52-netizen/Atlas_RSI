//! 端口绑定：读数名 → 公式库登记行 id。
//!
//! 每个读数都由 [`crate::uq`] 经 `atlas_compute::eval_scalar` 从登记行取出；这张表记录委派事实，
//! 不是第二份实现——算术不在表里。没有登记行的端口如实列在 `unregistered`，不冒充已绑定。

/// 读数 → 公式行 id（`crates/atlas-formula/formulas/uq.atlas`）。
#[must_use]
pub fn formula_bindings() -> serde_json::Value {
    serde_json::json!({
        "formula_bindings": {
            "pce_variance": "pce_variance",
            "pce_truncation_residual": "pce_truncation_residual",
            "pce_residual_share": "sobol_share",
            "sobol_main_index": "sobol_share",
            "sobol_total_index": "sobol_share",
            "sobol_interaction_index": "sobol_share",
            "sobol_sum_check": "sobol_share",
            "morris_mu_star": "morris_mu_star",
            "morris_sigma": "morris_sigma",
            "morris_standard_error_std": "morris_sigma"
        },
        "unregistered": [
            "pce_coefficient: c_alpha = E[f·psi_alpha] 需要 expectation / quad 原语，公式语言没有 ⇒ 本 crate 张量求积",
            "morris_standard_error_scale: SE(mu*) = std(|EE|)/√r 的 1/√r 因子没有登记行",
            "sobol_total_numerator: S_Ti 的分子 V − V_(~i) 是差集，只有商由 sobol_share 登记",
            "morris_mu_star 的采样: 基点与基本效应由确定性 LCG 采样，公式语言没有随机源"
        ]
    })
}
