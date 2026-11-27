//! 读数构造与四个 operation 的求值器。

use super::arith::{
    atom_matches, coherence, dead_feature_count, decode, encode, feature_effect, finite, mean_l0,
    reconstruction_r2,
};
use super::types::*;
use crate::{SCHEMA_SPARSE_FEATURES, SCHEMA_SPARSE_FEATURES_REQUEST};

// ---------------------------------------------------------------------------
// 读数构造与溯源
// ---------------------------------------------------------------------------

fn reading(
    operation: &str,
    quantity: &str,
    value: Option<Payload>,
    reference: Reference,
    uncertainty: Uncertainty,
    provenance: &str,
    status: Status,
    unit: &str,
    reason: Option<&str>,
) -> Reading {
    Reading {
        schema: SCHEMA_SPARSE_FEATURES.into(),
        operation: operation.into(),
        quantity: quantity.into(),
        value,
        reference,
        uncertainty,
        provenance: provenance.into(),
        status,
        unit: unit.into(),
        reason: reason.map(Into::into),
    }
}

fn degraded(
    operation: &str,
    quantity: &str,
    status: Status,
    reason: &str,
    provenance: &str,
    unit: &str,
) -> Reading {
    reading(
        operation,
        quantity,
        None,
        Reference::Missing,
        Uncertainty::Undetermined,
        provenance,
        status,
        unit,
        Some(reason),
    )
}

fn provenance(request: &SparseFeaturesRequest, note: &str) -> String {
    let declared = match request.synthetic_only {
        Some(value) => format!("declared synthetic_only={value}"),
        None => "synthetic_only=undeclared".to_string(),
    };
    let mut out = format!("{declared}; {note}");
    if let Some(source) = &request.source {
        out.push_str(&format!("; source={source}"));
    }
    if let Some(seed) = request.seed {
        out.push_str(&format!("; seed={seed}"));
    }
    if let Some(lambda) = request.lambda {
        out.push_str(&format!("; lambda={lambda}"));
    }
    if let Some(algorithm) = &request.algorithm {
        out.push_str(&format!("; algorithm={algorithm}"));
    }
    if let Some(norm) = &request.norm_convention {
        out.push_str(&format!("; norm_convention={norm}"));
    }
    out.push_str("; pure arithmetic on declared inputs; not real_evidence");
    out
}

// ---------------------------------------------------------------------------
// 四个 operation 的求值器
// ---------------------------------------------------------------------------

/// `sparse_features.encode`：激活 + 声明字典 ⇒ 码 / 支持 / 重建 / 重建 R²。
///
/// 缺激活 / encoder / encoder_bias ⇒ `needs_backend`；维度 / 行对齐不一致 ⇒ 读数
/// `incomparable`；非法阈值 ⇒ 读数 `undetermined`（码仍保留）。
pub fn evaluate_encode(
    request: &SparseFeaturesRequest,
) -> Result<Reading, SparseFeaturesError> {
    let prov = provenance(
        request,
        "linear SAE encode f=max(0,W_e h+b_e); declared dictionary, no SAE training",
    );
    let activations = request.activations.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "activations_missing: 未注入 L2 激活矩阵；本组件不执行模型、不采集激活",
        )
    })?;
    let encoder = request.encoder.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "encoder_missing: 未注入声明的 encoder/字典；本组件不训练 SAE",
        )
    })?;
    let encoder_bias = request.encoder_bias.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "encoder_bias_missing: 声明的 encoder 没有偏置；请提供 encoder_bias（无偏置编码器填零）",
        )
    })?;

    let unit = "declared activation units";
    if activations.is_empty() || activations.iter().any(|r| r.is_empty()) {
        return Ok(degraded(
            "sparse_features.encode",
            "sparse_codes",
            Status::Incomparable,
            "activations_empty: 激活矩阵没有行或存在空行",
            &prov,
            unit,
        ));
    }
    let d = activations[0].len();
    if activations.iter().any(|r| r.len() != d) || !activations.iter().all(|r| finite(r)) {
        return Ok(degraded(
            "sparse_features.encode",
            "sparse_codes",
            Status::Incomparable,
            "activations_ragged_or_non_finite: 激活矩阵行宽不一致或含非有限值",
            &prov,
            unit,
        ));
    }
    if encoder.is_empty()
        || encoder.iter().any(|r| r.len() != d)
        || !encoder.iter().all(|r| finite(r))
    {
        return Ok(degraded(
            "sparse_features.encode",
            "sparse_codes",
            Status::Incomparable,
            "encoder_ragged_or_dimension_mismatch: encoder 行必须与激活维数一致且有限",
            &prov,
            unit,
        ));
    }
    if encoder_bias.len() != encoder.len() || !finite(encoder_bias) {
        return Ok(degraded(
            "sparse_features.encode",
            "sparse_codes",
            Status::Incomparable,
            "encoder_bias_length_mismatch: encoder_bias 长度必须等于 encoder 行数且有限",
            &prov,
            unit,
        ));
    }

    let mut codes = Vec::with_capacity(activations.len());
    for h in activations {
        codes.push(encode(h, encoder, encoder_bias)?);
    }

    let mut support = None;
    let mut status = Status::Ready;
    let mut reason = None;
    if let Some(tau) = request.threshold {
        if !tau.is_finite() || tau < 0.0 {
            status = Status::Undetermined;
            reason = Some(format!(
                "threshold_invalid: τ = {tau} 必须有限且非负"
            ));
        } else {
            support = Some(
                codes
                    .iter()
                    .map(|c| c.iter().map(|&x| x > tau).collect::<Vec<_>>())
                    .collect::<Vec<_>>(),
            );
        }
    }

    let mut reconstruction = None;
    let mut r2 = None;
    if let (Some(decoder), Some(decoder_bias)) = (&request.decoder, &request.decoder_bias) {
        if decoder.is_empty()
            || decoder.iter().any(|r| r.len() != d)
            || !decoder.iter().all(|r| finite(r))
            || decoder_bias.len() != d
            || !finite(decoder_bias)
        {
            return Ok(degraded(
                "sparse_features.encode",
                "sparse_codes",
                Status::Incomparable,
                "decoder_dimension_mismatch: decoder 行必须与激活维数一致，decoder_bias 必须与激活维数一致",
                &prov,
                unit,
            ));
        }
        let mut recon = Vec::with_capacity(codes.len());
        for c in &codes {
            match decode(c, decoder, decoder_bias) {
                Ok(r) => recon.push(r),
                Err(error) => {
                    return Ok(degraded(
                        "sparse_features.encode",
                        "sparse_codes",
                        Status::Incomparable,
                        error.reason(),
                        &prov,
                        unit,
                    ))
                }
            }
        }
        r2 = reconstruction_r2(activations, &recon);
        reconstruction = Some(recon);
    }

    Ok(reading(
        "sparse_features.encode",
        "sparse_codes",
        Some(Payload::Encoded(Encoded {
            codes,
            support,
            reconstruction,
            reconstruction_r2: r2,
        })),
        Reference::Missing,
        Uncertainty::Exact,
        &prov,
        status,
        unit,
        reason.as_deref(),
    ))
}

/// `sparse_features.dictionary_metrics`：激活 + 码 + decoder + 阈值 ⇒
/// `{r2, mean_l0, dead_features, coherence}`。
///
/// 缺激活 / 码 / decoder / decoder_bias ⇒ `needs_backend`；缺阈值 ⇒ `missing`；
/// 常数观测（`SST=0`）/ 零原子 ⇒ 读数 `undetermined`（未定义项留 `None`，不补 0）。
pub fn evaluate_dictionary_metrics(
    request: &SparseFeaturesRequest,
) -> Result<Reading, SparseFeaturesError> {
    let prov = provenance(
        request,
        "dictionary health: R^2=1-SSE/SST, mean_L0, dead features, atom coherence; no external labels",
    );
    let activations = request.activations.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "activations_missing: 未注入 L2 激活矩阵；本组件不执行模型、不采集激活",
        )
    })?;
    let codes = request.codes.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "codes_missing: 未注入稀疏码；本组件不会在没有声明 encoder 时编码",
        )
    })?;
    let decoder = request.decoder.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "decoder_missing: 未注入声明的 decoder/字典；本组件不训练 SAE",
        )
    })?;
    let decoder_bias = request.decoder_bias.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "decoder_bias_missing: 声明的 decoder 没有偏置；请提供 decoder_bias（无偏置解码器填零）",
        )
    })?;
    let threshold = request.threshold.ok_or_else(|| {
        SparseFeaturesError::missing("threshold_missing: dictionary_metrics 需要显式 L0 阈值 τ")
    })?;
    if !threshold.is_finite() || threshold < 0.0 {
        return Err(SparseFeaturesError::undetermined(format!(
            "threshold_invalid: τ = {threshold} 必须有限且非负"
        )));
    }

    let unit = "dimensionless (dead_features is a count)";
    if activations.is_empty() || codes.is_empty() || decoder.is_empty() {
        return Ok(degraded(
            "sparse_features.dictionary_metrics",
            "dictionary_metrics",
            Status::Undetermined,
            "empty_inputs: activations / codes / decoder 必须非空",
            &prov,
            unit,
        ));
    }
    let n = activations.len();
    let d = activations[0].len();
    let m = decoder.len();
    if codes.len() != n {
        return Ok(degraded(
            "sparse_features.dictionary_metrics",
            "dictionary_metrics",
            Status::Incomparable,
            &format!("codes_row_mismatch: codes 有 {} 行，activations 有 {n} 行", codes.len()),
            &prov,
            unit,
        ));
    }
    if activations.iter().any(|r| r.len() != d) || !activations.iter().all(|r| finite(r)) {
        return Ok(degraded(
            "sparse_features.dictionary_metrics",
            "dictionary_metrics",
            Status::Incomparable,
            "activations_ragged_or_non_finite: 激活矩阵行宽不一致或含非有限值",
            &prov,
            unit,
        ));
    }
    if decoder.iter().any(|r| r.len() != d)
        || !decoder.iter().all(|r| finite(r))
        || decoder_bias.len() != d
        || !finite(decoder_bias)
    {
        return Ok(degraded(
            "sparse_features.dictionary_metrics",
            "dictionary_metrics",
            Status::Incomparable,
            "decoder_dimension_mismatch: decoder 行与 decoder_bias 必须与激活维数一致",
            &prov,
            unit,
        ));
    }
    if codes.iter().any(|r| r.len() != m) || !codes.iter().all(|r| finite(r)) {
        return Ok(degraded(
            "sparse_features.dictionary_metrics",
            "dictionary_metrics",
            Status::Incomparable,
            "codes_ragged_or_dimension_mismatch: 码矩阵每行必须等于 decoder 行数且有限",
            &prov,
            unit,
        ));
    }

    let mut recon = Vec::with_capacity(n);
    for c in codes {
        match decode(c, decoder, decoder_bias) {
            Ok(r) => recon.push(r),
            Err(error) => {
                return Ok(degraded(
                    "sparse_features.dictionary_metrics",
                    "dictionary_metrics",
                    Status::Incomparable,
                    error.reason(),
                    &prov,
                    unit,
                ))
            }
        }
    }
    let r2 = reconstruction_r2(activations, &recon);
    let mean_l0 = mean_l0(codes, threshold);
    let dead_features = dead_feature_count(codes, threshold);
    let coherence = coherence(decoder);
    let metrics = DictionaryMetrics {
        r2,
        mean_l0,
        dead_features,
        coherence,
    };

    let mut undefined = Vec::new();
    if r2.is_none() {
        undefined.push("r2 (SST=0: constant observations)");
    }
    if mean_l0.is_none() {
        undefined.push("mean_L0");
    }
    if dead_features.is_none() {
        undefined.push("dead_features");
    }
    if coherence.is_none() {
        undefined.push("coherence (<2 atoms or a zero atom)");
    }
    let (status, reason) = if undefined.is_empty() {
        (Status::Ready, None)
    } else {
        (
            Status::Undetermined,
            Some(format!("metrics_undefined: {}", undefined.join(", "))),
        )
    };

    Ok(reading(
        "sparse_features.dictionary_metrics",
        "dictionary_metrics",
        Some(Payload::DictionaryMetrics(metrics)),
        Reference::Missing,
        Uncertainty::Undetermined,
        &prov,
        status,
        unit,
        reason.as_deref(),
    ))
}

/// `sparse_features.feature_effect`：声明读出 + 选定的原子 + Δ ⇒ `Δy = Δ·(w·a)`。
///
/// 缺读出 / 原子 ⇒ `needs_backend`；缺 Δ ⇒ `missing`；维度不一致 ⇒ 读数 `incomparable`。
/// 结果只是**声明线性读出下的算术**，不是模型因果。
pub fn evaluate_feature_effect(
    request: &SparseFeaturesRequest,
) -> Result<Reading, SparseFeaturesError> {
    let prov = provenance(
        request,
        "declared linear readout code edit: delta_y = delta * (w . atom); NOT a causal estimate without an X1 do-witness",
    );
    let w = request.readout_weights.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "readout_missing: 未注入声明的行为读出；本组件不消融、不干预",
        )
    })?;
    let atom = request.atom.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "atom_missing: 未选定要编辑的字典原子；请提供该原子",
        )
    })?;
    let delta = request
        .delta
        .ok_or_else(|| SparseFeaturesError::missing("delta_missing: feature_effect 需要显式 code 编辑量 Δ"))?;

    let unit = request.unit.as_deref().unwrap_or("declared readout units");
    if w.is_empty() || atom.is_empty() {
        return Ok(degraded(
            "sparse_features.feature_effect",
            "feature_effect",
            Status::Incomparable,
            "readout_or_atom_empty: 读出权重与原子必须非空",
            &prov,
            unit,
        ));
    }
    if w.len() != atom.len() {
        return Ok(degraded(
            "sparse_features.feature_effect",
            "feature_effect",
            Status::Incomparable,
            &format!(
                "readout_atom_dimension_mismatch: w 有 {} 项，atom 有 {} 项",
                w.len(),
                atom.len()
            ),
            &prov,
            unit,
        ));
    }
    if !finite(w) || !finite(atom) {
        return Ok(degraded(
            "sparse_features.feature_effect",
            "feature_effect",
            Status::Incomparable,
            "readout_or_atom_non_finite: 读出权重与原子必须有限",
            &prov,
            unit,
        ));
    }
    let effect = match feature_effect(w, atom, delta) {
        Ok(value) => value,
        Err(error) => {
            return Ok(degraded(
                "sparse_features.feature_effect",
                "feature_effect",
                Status::Incomparable,
                error.reason(),
                &prov,
                unit,
            ))
        }
    };

    Ok(reading(
        "sparse_features.feature_effect",
        "feature_effect",
        Some(Payload::Scalar(effect)),
        Reference::Missing,
        Uncertainty::Undetermined,
        &prov,
        Status::Ready,
        unit,
        None,
    ))
}

/// `sparse_features.identify`：learned 原子 + planted 真值 ⇒ 逐 planted 最佳方向匹配。
///
/// 缺 planted ⇒ 读数 `undetermined`（方向匹配无法识别特征，不是 0 匹配）；
/// 缺 learned ⇒ `needs_backend`；维度不一致 ⇒ 读数 `incomparable`。
pub fn evaluate_identify(
    request: &SparseFeaturesRequest,
) -> Result<Reading, SparseFeaturesError> {
    let prov = provenance(
        request,
        "planted direction matching: best |cos| per planted atom; direction-only, scale/permutation/coherence unresolved",
    );
    let learned = request.learned_atoms.as_ref().ok_or_else(|| {
        SparseFeaturesError::needs_backend(
            "learned_atoms_missing: 未注入声明的 learned 字典；本组件不训练 SAE",
        )
    })?;
    let planted = match request.planted_atoms.as_ref() {
        Some(planted) => planted,
        None => {
            return Ok(degraded(
                "sparse_features.identify",
                "atom_matches",
                Status::Undetermined,
                "planted_absent: 未声明 planted 真值；方向匹配无法识别特征",
                &prov,
                "dimensionless",
            ))
        }
    };

    let unit = "dimensionless";
    if learned.is_empty() {
        return Ok(degraded(
            "sparse_features.identify",
            "atom_matches",
            Status::Undetermined,
            "learned_atoms_empty: learned 字典为空",
            &prov,
            unit,
        ));
    }
    if planted.is_empty() {
        return Ok(degraded(
            "sparse_features.identify",
            "atom_matches",
            Status::Undetermined,
            "planted_atoms_empty: planted 真值为空",
            &prov,
            unit,
        ));
    }

    match atom_matches(learned, planted) {
        Ok(matches) => Ok(reading(
            "sparse_features.identify",
            "atom_matches",
            Some(Payload::AtomMatches(matches)),
            Reference::PlantedMatch(1.0),
            Uncertainty::Undetermined,
            &prov,
            Status::Ready,
            unit,
            None,
        )),
        Err(error) => Ok(degraded(
            "sparse_features.identify",
            "atom_matches",
            Status::Incomparable,
            error.reason(),
            &prov,
            unit,
        )),
    }
}

/// 由请求产出稀疏特征字典读数。未知 operation / 缺显式输入 ⇒ `Err`；
/// 估计量自身的降级状态（missing/undetermined/incomparable/needs_backend）走读数。
pub fn evaluate_sparse_features(
    request: &SparseFeaturesRequest,
) -> Result<Reading, SparseFeaturesError> {
    match request.operation.as_deref().unwrap_or("") {
        "encode" => evaluate_encode(request),
        "dictionary_metrics" => evaluate_dictionary_metrics(request),
        "feature_effect" => evaluate_feature_effect(request),
        "identify" => evaluate_identify(request),
        "" => Err(SparseFeaturesError::missing(
            "operation_missing: 请求未声明 operation",
        )),
        other => Err(SparseFeaturesError::undetermined(format!(
            "unknown_operation: {other:?} 不在四个已声明 operation 中"
        ))),
    }
}

/// 请求端口自报的载荷标识。
pub fn sparse_features_request_schema() -> &'static str {
    SCHEMA_SPARSE_FEATURES_REQUEST
}

/// 产物端口自报的载荷标识。
pub fn sparse_features_schema() -> &'static str {
    SCHEMA_SPARSE_FEATURES
}
