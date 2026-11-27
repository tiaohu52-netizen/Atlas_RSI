//! 可寻址张量引用：权重、激活、方向与响应张量的统一地址。
//!
//! 为什么单独一层：大数组不应该内联进 JSON 产物。引用把「读哪一份载荷、
//! 哪个 key、什么 dtype / shape、在哪个 frame」固定下来，计算与查询只传递地址，
//! 真正的取值由能读该容器的后端负责。`frame` 是必填的：同一份数值换个基就是
//! 另一个量，缺帧身份的张量引用无法比较。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::Unit;

/// 一个张量地址；不含载荷本身。
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
pub struct TensorRef {
    /// 载荷容器定位符（safetensors / blob / store key / 任意）。
    pub source: String,
    /// 容器内的张量名。
    pub key: String,
    /// 载荷摘要；没有摘要就无法证明读的是同一份数据。
    pub digest: String,
    /// 元素类型（开放词表，如 `f32` / `bf16` / `int64`）。
    pub dtype: String,
    /// 形状；维度语义由 `frame` 与宿主产物解释，Atlas 不猜。
    pub shape: Vec<u64>,
    /// 坐标帧身份。
    pub frame: String,
    /// 单位；与承载它的输入或端口单位一致，不做隐式换算。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<Unit>,
    /// 自由补充（分片、offset、gauge 提示……）。
    #[serde(default)]
    pub meta: Map<String, Value>,
}

impl TensorRef {
    /// 跨字段违规；`at` 是它在宿主产物里的位置。
    pub fn violations(&self, at: &str) -> Vec<String> {
        let mut out = Vec::new();
        for (field, value) in [
            ("source", self.source.as_str()),
            ("key", self.key.as_str()),
            ("digest", self.digest.as_str()),
            ("dtype", self.dtype.as_str()),
            ("frame", self.frame.as_str()),
        ] {
            if value.trim().is_empty() {
                out.push(format!(
                    "{at}.{field} 是空字符串；张量地址必须能指回真实载荷"
                ));
            }
        }
        if self.shape.is_empty() {
            out.push(format!("{at}.shape 为空；没有形状的张量无法被后端切片"));
        }
        if self.shape.contains(&0) {
            out.push(format!("{at}.shape 含 0 维；空维度不是可寻址张量"));
        }
        out
    }
}

#[cfg(test)]
mod tests;
