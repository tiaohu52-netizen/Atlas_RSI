//! 全工作区唯一的 sha256 惯用法实现。
//!
//! 各 crate 不再各写 `Sha256::digest + hex::encode` 或私有 `sha256_hex`，
//! 更不允许手写哈希原语：字节进、十六进制出，输出始终是小写 hex。
//! `sha256:<hex>` 前缀形态与 `atlas-core::Digest` 的可接受前缀一致，
//! 由 [`sha256_prefixed`] 提供。

use sha2::{Digest, Sha256};

/// SHA-256，小写十六进制（裸 hex，无前缀）。
pub fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

/// `sha256:<hex>` 形态（与 `atlas-core` 的摘要前缀规则一致）。
pub fn sha256_prefixed(bytes: &[u8]) -> String {
    format!("sha256:{}", sha256_hex(bytes))
}

#[cfg(test)]
mod tests;
