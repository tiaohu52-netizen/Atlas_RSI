//! token 流的二进制读写。
//!
//! 格式由 Python 分词侧写出、Rust 统计侧读取，因此必须严格校验：
//! 头部声明的章节数/长度与文件实际字节数不一致时报错，而不是静默截断，
//! 否则画像会悄悄建立在半份语料上。空章节是合法的（有些语料会保留
//! 只有标题的章节），所以 `n=0` 不做拒绝。
//!
//! 布局（全部 little-endian）：
//! - 10 字节 ASCII magic `ATLSTREAM1`
//! - u32 章节数
//! - u32 vocab_size
//! - 每章：u32 长度 n，随后 n 个 u32 token id

use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

/// 流文件 magic，Python 写入方必须逐字节一致。
pub const STREAM_MAGIC: &[u8; 10] = b"ATLSTREAM1";

/// 一次读入的完整 token 流。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenStream {
    /// 流声明的词表大小；所有 token id 都必须小于它。
    pub vocab_size: usize,
    /// 按文件顺序排列的章节；空章节保留为空 `Vec`。
    pub chapters: Vec<Vec<u32>>,
    /// 整个文件字节的 sha256，小写 hex；用作语料指纹。
    pub sha256: String,
    /// 文件总字节数。
    pub n_bytes: usize,
}

/// `atlas.token_stream/1` 的 schema 标识。
pub const SCHEMA_TOKEN_STREAM: &str = "atlas.token_stream/1";

/// 带指纹的完整 token 流。
///
/// 与 `atlas.token_streams/1`（`atlas-tokens`：裸章序列 `[[u32]]`，无身份）分开：
/// 统计类操作（覆盖、n-gram 评估）只要章节；而 ideal / ideal_traj / audit 要把流本身
/// 绑定到语料指纹、词表大小与字节数上，缺一样就无法核对「读的是不是同一份语料」。
/// 两者的章节形状一致，但身份字段让它们不是同一种产物。
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct TokenStreamArtifact {
    /// schema 标识。
    pub schema: String,
    /// 流声明的词表大小；所有 token id 都必须小于它。
    pub vocab_size: usize,
    /// 按文件顺序排列的章节；空章节保留为空 `Vec`。
    pub chapters: Vec<Vec<u32>>,
    /// 整个文件字节的 sha256，小写 hex（不含前缀）。
    pub sha256: String,
    /// 文件总字节数。
    pub n_bytes: usize,
}

impl TokenStreamArtifact {
    /// Recompute the ATLSTREAM1 byte identity before using externally supplied rows for edits.
    pub fn verify_bytes(&self) -> Result<(), String> {
        let count = u32::try_from(self.chapters.len()).map_err(|_| "too many chapters")?;
        let vocab = u32::try_from(self.vocab_size).map_err(|_| "vocabulary exceeds ATLSTREAM1")?;
        if self.schema != SCHEMA_TOKEN_STREAM || vocab == 0 { return Err("invalid token stream identity".into()); }
        let mut hash = Sha256::new();
        hash.update(STREAM_MAGIC);
        hash.update(count.to_le_bytes());
        hash.update(vocab.to_le_bytes());
        let mut bytes = STREAM_MAGIC.len() as u64 + 8;
        for chapter in &self.chapters {
            let len = u32::try_from(chapter.len()).map_err(|_| "chapter exceeds ATLSTREAM1")?;
            bytes = bytes.checked_add(4 + 4 * u64::from(len)).ok_or("token stream length overflow")?;
            hash.update(len.to_le_bytes());
            for &token in chapter {
                if token >= vocab { return Err(format!("token {token} outside vocabulary {vocab}")); }
                hash.update(token.to_le_bytes());
            }
        }
        if bytes != self.n_bytes as u64 || hex::encode(hash.finalize()) != self.sha256 {
            return Err("token contents differ from declared ATLSTREAM1 size or sha256".into());
        }
        Ok(())
    }

    /// 转成内核用的 [`TokenStream`]。
    pub fn to_stream(&self) -> TokenStream {
        TokenStream {
            vocab_size: self.vocab_size,
            chapters: self.chapters.clone(),
            sha256: self.sha256.clone(),
            n_bytes: self.n_bytes,
        }
    }
}

/// 读取 token 流时的失败原因。
#[derive(Debug, thiserror::Error)]
pub enum StreamError {
    /// 文件读取失败。
    #[error("读取 {path} 失败：{source}")]
    Io {
        /// 出问题的路径。
        path: PathBuf,
        /// 底层 IO 错误。
        #[source]
        source: std::io::Error,
    },
    /// magic 与 [`STREAM_MAGIC`] 不一致，通常意味着写错了格式或字节序。
    #[error("文件 {path} 的 magic 不是 ATLSTREAM1（得到 {found:?}）")]
    BadMagic {
        /// 出问题的路径。
        path: PathBuf,
        /// 实际读到的 10 字节头部。
        found: [u8; 10],
    },
    /// 头部声明的数据在文件中不存在。
    #[error("文件 {path} 在偏移 {offset} 处截断：需要 {needed} 字节，只剩 {available} 字节")]
    Truncated {
        /// 出问题的路径。
        path: PathBuf,
        /// 开始读取该字段时的字节偏移。
        offset: usize,
        /// 声明的字节数。
        needed: usize,
        /// 文件中剩余的字节数。
        available: usize,
    },
    /// 所有章节读完后还剩字节，说明章节计数与内容不一致。
    #[error("文件 {path} 结尾多出 {extra} 字节（章节计数与内容不一致）")]
    TrailingBytes {
        /// 出问题的路径。
        path: PathBuf,
        /// 多出的字节数。
        extra: usize,
    },
    /// token id 超出流声明的词表范围。
    #[error("token id {id} ≥ vocab_size {vocab_size}（流与词表不一致）")]
    OutOfVocab {
        /// 越界的 token id。
        id: u32,
        /// 流声明的词表大小。
        vocab_size: usize,
    },
}

/// 读取并按格式校验一个 token 流文件。
///
/// 读取完成后再计算 sha256，保证指纹与解析出的章节来自同一份字节。
pub fn read_token_stream(path: impl AsRef<Path>) -> Result<TokenStream, StreamError> {
    let path = path.as_ref();
    let bytes = std::fs::read(path).map_err(|source| StreamError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let sha256 = hex::encode(Sha256::digest(&bytes));
    let n_bytes = bytes.len();
    let (vocab_size, chapters) = parse_stream(path, &bytes)?;
    Ok(TokenStream {
        vocab_size,
        chapters,
        sha256,
        n_bytes,
    })
}

fn take_u32(bytes: &[u8], offset: &mut usize, path: &Path) -> Result<u32, StreamError> {
    let available = bytes.len().saturating_sub(*offset);
    if available < 4 {
        return Err(StreamError::Truncated {
            path: path.to_path_buf(),
            offset: *offset,
            needed: 4,
            available,
        });
    }
    let chunk = &bytes[*offset..*offset + 4];
    *offset += 4;
    Ok(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
}

fn parse_stream(path: &Path, bytes: &[u8]) -> Result<(usize, Vec<Vec<u32>>), StreamError> {
    if bytes.len() < STREAM_MAGIC.len() {
        return Err(StreamError::Truncated {
            path: path.to_path_buf(),
            offset: 0,
            needed: STREAM_MAGIC.len(),
            available: bytes.len(),
        });
    }
    let mut found = [0u8; 10];
    found.copy_from_slice(&bytes[..STREAM_MAGIC.len()]);
    if &found != STREAM_MAGIC {
        return Err(StreamError::BadMagic {
            path: path.to_path_buf(),
            found,
        });
    }
    let mut offset = STREAM_MAGIC.len();
    let n_chapters = take_u32(bytes, &mut offset, path)? as usize;
    let vocab_size = take_u32(bytes, &mut offset, path)? as usize;

    // 每章至少还有一个 u32 长度前缀，先做一次粗检查，避免按坏计数预分配。
    let remaining = bytes.len().saturating_sub(offset);
    if n_chapters > remaining / 4 {
        return Err(StreamError::Truncated {
            path: path.to_path_buf(),
            offset,
            needed: n_chapters.saturating_mul(4),
            available: remaining,
        });
    }

    let mut chapters = Vec::with_capacity(n_chapters);
    for _ in 0..n_chapters {
        let n = take_u32(bytes, &mut offset, path)? as usize;
        let available = bytes.len().saturating_sub(offset);
        let needed = n.saturating_mul(4);
        if needed > available {
            return Err(StreamError::Truncated {
                path: path.to_path_buf(),
                offset,
                needed,
                available,
            });
        }
        let mut chapter = Vec::with_capacity(n);
        for chunk in bytes[offset..offset + needed].chunks_exact(4) {
            let id = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if id as usize >= vocab_size {
                return Err(StreamError::OutOfVocab { id, vocab_size });
            }
            chapter.push(id);
        }
        offset += needed;
        chapters.push(chapter);
    }

    if offset != bytes.len() {
        return Err(StreamError::TrailingBytes {
            path: path.to_path_buf(),
            extra: bytes.len() - offset,
        });
    }
    Ok((vocab_size, chapters))
}

#[cfg(test)]
mod tests;
