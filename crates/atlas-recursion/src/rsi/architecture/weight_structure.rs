// 把通用结构引擎的真实文件读取能力再导出，CLI/上层经 atlas_recursion 即可直接用。
pub use atlas_weights::{
    active_params, params_by_role, read_gguf_index, read_safetensors_index,
    read_sharded_safetensors, resolve_weight_structure, WeightIndex, WeightStructure,
};

/// 纯结构：直接用**读到的完整 `WeightIndex`**（保留 kind 与元数据 arch/width/heads/vocab）解析结构，
/// 不再抹掉 metadata。CLI 纯结构模式用它，GGUF/safetensors 的元数据派生的结构字段才正确。
pub fn structure_from_index(index: &WeightIndex) -> WeightStructure {
    resolve_weight_structure(index)
}

/// 纯结构解析：从张量形状直接得到结构（**不需 config**，形状即权威）。
/// CLI 的 `rsi architecture --weights`（无 config）用它直接输出 `atlas.weight_structure/1`。
pub fn structure_from_tensors(
    origin: &str,
    kind: &str,
    tensors: &std::collections::BTreeMap<String, Vec<i64>>,
) -> WeightStructure {
    let index = atlas_weights::WeightIndex {
        schema: atlas_weights::schema::SCHEMA_WEIGHT_INDEX.to_string(),
        origin: origin.to_string(),
        kind: kind.to_string(),
        metadata: Default::default(),
        tensors: tensors.clone(),
    };
    resolve_weight_structure(&index)
}
