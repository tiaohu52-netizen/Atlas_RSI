//! 开放词表：任何模型 / 数据 / 硬件都可以自报新的名字，Atlas 不拒收。
//!
//! 宗旨（ATLAS §3）：词表开放。角色、`kind`、`unit`、`scope`、`estimator`
//! 允许无限扩展；未知名保留为 `Other(OpenName)`，原样携带，不强行归类、
//! 不改写、不静默丢弃。已知名仍然映射到单元变体，老产物在 wire 上完全不变。
//!
//! 为什么不用 `#[serde(other)]`：它只能把未知值折叠成一个无内容的占位，
//! 未知名本身（模型自报的真实字符串）会丢失 —— 那就等于把模型提供的
//! 真实信息扔掉了。这里保留原字符串。
//!
//! 为什么不给 `Other` 做校验：校验属于下游（能否计算、有没有后端），
//! 契约层只负责「接受并原样携带」。在入口处拒绝未知名，等于用 Atlas
//! 的知识边界去裁剪模型的表达边界。

use schemars::{gen::SchemaGenerator, schema::Schema, JsonSchema};
use serde::{Deserialize, Serialize};

/// 一个开放的、原样保留的名字。
///
/// `OpenName` 只保证「是字符串且原样往返」；语义由消费方解释。
/// 空字符串也接受：是否是有效名字，由使用它的通路判断，不由契约层判断。
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct OpenName(String);

impl OpenName {
    /// 从任意字符串构造。
    pub fn new(name: impl Into<String>) -> Self {
        Self(name.into())
    }

    /// 原样取出名字。
    pub fn as_str(&self) -> &str {
        &self.0
    }

    /// 是否为空名。
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}

impl std::fmt::Display for OpenName {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl From<&str> for OpenName {
    fn from(value: &str) -> Self {
        Self::new(value)
    }
}

impl From<String> for OpenName {
    fn from(value: String) -> Self {
        Self::new(value)
    }
}

impl JsonSchema for OpenName {
    fn schema_name() -> String {
        "OpenName".to_string()
    }

    fn json_schema(gen: &mut SchemaGenerator) -> Schema {
        // 开放词表在 schema 层就是 string：不枚举取值，避免把 Atlas 的
        // 已知集合写成模型必须遵守的封闭世界。
        gen.subschema_for::<String>()
    }
}

/// 声明一个「已知变体 + 任意未知名」的开放枚举。
///
/// 生成的类型：
/// - `as_str()` / `from_name()` 完成往返；
/// - `is_known()` 区分 Atlas 是否认识这个名字（不代表能不能算）；
/// - serde 在 wire 上仍是裸字符串，老产物逐字节兼容；
/// - JSON Schema 是 `string`，因为词表不封闭。
///
/// 宏必须由 atlas-core 导出，因为 `Other(OpenName)` 的 canonical 位置在这里；
/// 其它 crate 只应扩展自己领域的词表，不应复制一份 `OpenName`。
#[macro_export]
macro_rules! open_enum {
    (
        $(#[$meta:meta])*
        pub enum $name:ident {
            $(
                $(#[$variant_meta:meta])*
                $variant:ident => $wire:literal
            ),* $(,)?
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, PartialEq, Eq, Hash)]
        pub enum $name {
            $(
                $(#[$variant_meta])*
                $variant,
            )*
            /// Atlas 不认识的合法名字；原样保留，交由消费方解释。
            Other($crate::open::OpenName),
        }

        impl $name {
            /// wire 上的字符串（已知名或原样携带的未知名）。
            pub fn as_str(&self) -> &str {
                match self {
                    $(
                        Self::$variant => $wire,
                    )*
                    Self::Other(name) => name.as_str(),
                }
            }

            /// 从字符串构造；未知名进入 `Other`，不报错。
            pub fn from_name(name: &str) -> Self {
                match name {
                    $(
                        $wire => Self::$variant,
                    )*
                    other => Self::Other($crate::open::OpenName::new(other)),
                }
            }

            /// Atlas 是否认识这个名字（认识 ≠ 在当前后端能算）。
            pub fn is_known(&self) -> bool {
                !matches!(self, Self::Other(_))
            }

            /// 是否来自开放词表（Atlas 不认识）。
            pub fn is_open(&self) -> bool {
                matches!(self, Self::Other(_))
            }
        }

        impl ::std::fmt::Display for $name {
            fn fmt(&self, f: &mut ::std::fmt::Formatter<'_>) -> ::std::fmt::Result {
                f.write_str(self.as_str())
            }
        }

        impl ::serde::Serialize for $name {
            fn serialize<S>(&self, serializer: S) -> ::std::result::Result<S::Ok, S::Error>
            where
                S: ::serde::Serializer,
            {
                serializer.serialize_str(self.as_str())
            }
        }

        impl<'de> ::serde::Deserialize<'de> for $name {
            fn deserialize<D>(deserializer: D) -> ::std::result::Result<Self, D::Error>
            where
                D: ::serde::Deserializer<'de>,
            {
                let name = <::std::string::String as ::serde::Deserialize>::deserialize(deserializer)?;
                Ok(Self::from_name(&name))
            }
        }

        impl ::schemars::JsonSchema for $name {
            fn schema_name() -> ::std::string::String {
                ::std::string::String::from(stringify!($name))
            }

            fn json_schema(
                gen: &mut ::schemars::gen::SchemaGenerator,
            ) -> ::schemars::schema::Schema {
                gen.subschema_for::<::std::string::String>()
            }
        }
    };
}

open_enum! {
    /// 值的数值类型。
    ///
    /// 已知类型给出确定的字节宽度；未知类型**不猜宽度**（`byte_len()` 返回
    /// `None`），下游必须报 `needs_backend`，而不是按 8 字节硬读。
    #[allow(non_camel_case_types)]
    pub enum DType {
        /// 32 位浮点。
        F32 => "f32",
        /// 64 位浮点。
        F64 => "f64",
        /// 64 位整数。
        I64 => "i64",
        /// 32 位整数。
        I32 => "i32",
        /// 8 位无符号整数（量化权重 / token 字节）。
        U8 => "u8",
        /// 布尔。
        Bool => "bool",
        /// 16 位浮点。
        F16 => "f16",
        /// bfloat16。
        Bf16 => "bf16",
    }
}

impl DType {
    /// 单个元素占几个字节；Atlas 不认识时返回 `None`。
    pub fn byte_len(&self) -> Option<u64> {
        match self {
            DType::F32 => Some(4),
            DType::F64 => Some(8),
            DType::I64 => Some(8),
            DType::I32 => Some(4),
            DType::U8 => Some(1),
            DType::Bool => Some(1),
            DType::F16 => Some(2),
            DType::Bf16 => Some(2),
            DType::Other(_) => None,
        }
    }
}

open_enum! {
    /// bundle 的形状类别。
    pub enum BundleKind {
        /// 标量。
        Scalar => "scalar",
        /// 向量。
        Vector => "vector",
        /// 矩阵。
        Matrix => "matrix",
        /// 表。
        Table => "table",
    }
}

open_enum! {
    /// 值的单位。
    ///
    /// 不再把单位当成封闭集合：模型可以自报 `bits/token`、`joule` 等任何
    /// 真实量纲；Atlas 不认识的单位照样接收，只在跨单位比较时拒绝。
    pub enum Unit {
        /// 概率。
        Probability => "probability",
        /// 负对数似然。
        Nll => "nll",
        /// 自然对数单位。
        Nat => "nat",
        /// 占比。
        Share => "share",
        /// 计数。
        Count => "count",
        /// 比值。
        Ratio => "ratio",
        /// 余弦。
        Cosine => "cosine",
        /// 范数。
        Norm => "norm",
        /// 无量纲标量。
        Scalar => "scalar",
        /// 文本。
        Text => "text",
        /// 表。
        Table => "table",
        /// 布尔。
        Boolean => "boolean",
    }
}

open_enum! {
    /// 口径的作用域；`n/a` 是协议里的写法。
    pub enum Scope {
        /// 训练集口径。
        Train => "train",
        /// 留出（泛化）口径。
        Generalization => "generalization",
        /// 不适用。
        NotApplicable => "n/a",
    }
}

open_enum! {
    /// 请求的种类。
    pub enum WorkerOp {
        /// 跑一个探针。
        Probe => "probe",
        /// 声明（模型 / 行集的自述）。
        Declare => "declare",
        /// 探活。
        Ping => "ping",
        /// 跑一份观测计划（嵌入式节点层）。
        Observe => "observe",
    }
}

open_enum! {
    /// 探针名。
    pub enum ProbeKind {
        /// 读出探针。
        Readout => "readout",
        /// 注意力探针。
        Attn => "attn",
        /// 内部表示探针。
        Inner => "inner",
        /// 空间探针。
        Space => "space",
        /// 传输（挂载物）探针。
        Transport => "transport",
    }
}

#[cfg(test)]
mod tests;
