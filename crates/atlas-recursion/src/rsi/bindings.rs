//! 端口绑定：读数名 → 公式库登记行 id。
//!
//! 这张表只声明委派事实：`rsi` 树内的读数由 `atlas_compute::eval_scalar` /
//! `atlas_compute::eval_vector` 从登记行取出，算术不在表里，也不在第二处。

/// 端口 → 公式行 id（`crates/atlas-formula/formulas/`）。
#[must_use]
pub fn formula_bindings() -> serde_json::Value {
    serde_json::json!({
        "formula_bindings": {
            "nll": "nll",
            "readout_event_conditional": "readout_event_conditional",
            "readout_event_nll": "readout_event_nll",
            "readout_line_logits": "readout_line_logits",
            "readout_logit_velocity": "readout_logit_velocity",
            "readout_rank_one": "readout_rank_one",
            "readout_span_residual": "readout_span_residual",
            "readout_target_score": "readout_target_score",
            "readout_target_slope": "readout_target_slope",
            "spectrum": "spectrum",
            "estimator_median": "estimator_median",
            "principal_energy": "principal_energy",
            "attn": "attn",
            "weighted_observation_mean": "weighted_observation_mean",
            "specimen_retention_utility": "specimen_retention_utility"
        }
    })
}
