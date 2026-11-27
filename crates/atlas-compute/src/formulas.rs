//! 计算包携带的公式源：与工程公式一起编译，随派发包原样传递。

use std::ops::Deref;

use atlas_formula::{FormulaError, Library};

use crate::contract::Computation;

/// 将用户公式与工程公式一起编译，拒绝覆盖 Atlas 的内建节点。
pub fn compile_formula_sources(sources: &[&str]) -> Result<Library, FormulaError> {
    let mut all: Vec<&str> = atlas_formula::shipped_sources().to_vec();
    // 逐字节相同的「额外源」就是那份分发文件本身，不是第二个定义。去重按**内容**：
    // 内容相同 ⇒ 规范形与摘要都相同，不存在「静默替换分发定义」的空间。
    // 为什么要有这一句：`atlas formula check` 是把用户源叠在分发库上编译的，于是直接检查
    // `crates/atlas-formula/formulas/*.atlas` 自己会把同一份源加两次，报「公式重复定义」——
    // 「改公式不改 Rust」的工作流里，最该能被检查的恰恰是分发库自己的文件。
    for source in sources {
        if !all.contains(source) {
            all.push(source);
        }
    }
    let library = Library::from_sources(&all)?;
    for name in library.names() {
        let op = format!("atlas.{name}");
        if crate::op_meta::is_primitive(&op, &library) {
            return Err(FormulaError::new(
                "syntax",
                usize::MAX,
                format!("公式 `{name}` 与内建节点 `{op}` 同名；请改名"),
            ));
        }
    }
    Ok(library)
}

/// 不携带自定义公式的计算包共享只读库；每个有自定义公式的包拥有独立库。
pub(crate) enum FormulaLibrary {
    Builtin,
    Local(Library),
}

impl Deref for FormulaLibrary {
    type Target = Library;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Builtin => atlas_formula::library(),
            Self::Local(library) => library,
        }
    }
}

/// 本地公式源的规模上限：运行期编译用户提供的表达式，必须有一个明确的边界
/// （防的是编译耗时/内存被无限放大，不是「猜一个大概值」）。超限直接拒绝。
const MAX_LOCAL_SOURCES: usize = 16;
const MAX_LOCAL_BYTES: usize = 256 * 1024;

/// 一组公式源的内容摘要（`sha256:<hex>`）；空列表返回 `None`。
///
/// 长度前缀避免拼接歧义（`["ab","c"]` 与 `["a","bc"]` 不能得到同一个摘要）。
/// `atlas formula pack` 与求值结果的 `local_formulas_digest` 都走这一个算法，
/// 所以「先 pack 拿摘要」和「结果里的摘要」可以直接对照。
pub fn local_formulas_digest_of(sources: &[&str]) -> Option<String> {
    if sources.is_empty() {
        return None;
    }
    use sha2::{Digest, Sha256};

    let mut hasher = Sha256::new();
    for source in sources {
        hasher.update((source.len() as u64).to_be_bytes());
        hasher.update(source.as_bytes());
    }
    Some(format!("sha256:{:x}", hasher.finalize()))
}

impl Computation {
    /// 本次求值用到的本地公式源摘要（`sha256:<hex>`）；没有本地公式时 `None`。
    ///
    /// 结果里记摘要而不是全文：结果文档不膨胀，原文仍在计算包里，
    /// 「计算包 + 结果」合起来可复算。长度前缀避免拼接歧义
    /// （`["ab","c"]` 与 `["a","bc"]` 不能得到同一个摘要）。
    /// 来源与 `formula_library()` 一致：正式字段优先，旧 `meta` 兼容。
    pub(crate) fn local_formulas_digest(&self) -> Option<String> {
        let sources: Vec<&str> = if self.local_formulas.is_empty() {
            self.meta
                .get("formula_sources")
                .and_then(|raw| raw.as_array())
                .map(|items| items.iter().filter_map(|item| item.as_str()).collect())
                .unwrap_or_default()
        } else {
            self.local_formulas.iter().map(String::as_str).collect()
        };
        local_formulas_digest_of(&sources)
    }

    /// 本次求值要用的公式库：正式字段 `local_formulas` 优先。
    ///
    /// `meta.formula_sources` 是**过渡期兼容**（既有 IR 文档里已经在用）。
    /// 两个来源同时出现时直接拒绝，而不是静默合并 —— 「算术定义只有一个来源」
    /// 不能靠调用方自觉。
    pub(crate) fn formula_library(&self) -> Result<FormulaLibrary, String> {
        let legacy = self.meta.get("formula_sources");
        if !self.local_formulas.is_empty() && legacy.is_some() {
            return Err(
                "local_formulas 与 meta.formula_sources 同时声明：公式源只能有一个来源，\
                 请把 meta.formula_sources 迁到 local_formulas"
                    .to_string(),
            );
        }
        let mut texts: Vec<String> = self.local_formulas.clone();
        if texts.is_empty() {
            let Some(raw) = legacy else {
                return Ok(FormulaLibrary::Builtin);
            };
            let sources = raw
                .as_array()
                .ok_or_else(|| "meta.formula_sources 必须是公式源字符串数组".to_string())?;
            for (index, source) in sources.iter().enumerate() {
                texts.push(
                    source
                        .as_str()
                        .ok_or_else(|| format!("meta.formula_sources[{index}] 必须是字符串"))?
                        .to_string(),
                );
            }
        }
        if texts.is_empty() {
            return Ok(FormulaLibrary::Builtin);
        }
        if texts.len() > MAX_LOCAL_SOURCES {
            return Err(format!(
                "本地公式源最多 {MAX_LOCAL_SOURCES} 份（现在是 {} 份）",
                texts.len()
            ));
        }
        let total: usize = texts.iter().map(String::len).sum();
        if total > MAX_LOCAL_BYTES {
            return Err(format!(
                "本地公式源总长度 {total} 字节超过上限 {MAX_LOCAL_BYTES} 字节"
            ));
        }
        // 错误信息指回实际来源：旧文档报 `meta.formula_sources`，新文档报
        // `local_formulas`，调用方一眼知道该改哪一处。
        let label = if self.local_formulas.is_empty() {
            "meta.formula_sources"
        } else {
            "local_formulas"
        };
        let references: Vec<&str> = texts.iter().map(String::as_str).collect();
        compile_formula_sources(&references)
            .map(FormulaLibrary::Local)
            .map_err(|err| format!("{label} 编译失败：{err}"))
    }
}

/// 只有 `atlas.` 命名空间中的注册公式走公式求值，其他 op 留给后端。
pub(crate) fn contains_formula(library: &Library, op: &str) -> bool {
    op.strip_prefix("atlas.")
        .and_then(|name| library.get(name))
        .is_some()
}
