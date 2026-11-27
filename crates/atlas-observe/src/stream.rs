//! 流式观测状态：把 Python 侧的推进回传到 Rust 契约。
//!
//! 逐 step / 逐 token 的观测是**流**：每一条记录读的是同一份状态的某一版本。
//! Python 侧负责推进（跑一步、读一次），Rust 侧只保留**可复核的账**：
//! 状态 id、版本、已推进的偏移、最后一次检查点的摘要。
//!
//! 这里有意的取舍：
//!
//! - **纯 Rust、无 IO**：不写文件、不开 socket、不碰模型。检查点摘要是对
//!   「id + 版本 + 偏移 + 显式 salt」做的 sha256，不是对张量内容做的——
//!   张量内容摘要属于后端，这里只需要一个**稳定、可比较**的指纹，
//!   用来回答「这条记录读的状态是不是我以为的那一版」；
//! - **`salt` 由调用方给**：同一状态在不同设备 / dtype / 数据分片上的副本
//!   摘要必须不同，否则跨副本回放会被误判成「同一版」；
//! - **推进只能向前**：[`StreamState::advance`] 用 `checked_add`；溢出时返回
//!   [`ObserveError::StreamOverflow`] 且状态不变，绝不回绕成一个小数字。

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::violation::Violation;
use crate::ObserveError;

/// 流式观测状态。
///
/// ```ignore
/// let mut state = StreamState::new("attn.residual", 0, Some("cuda:0/f32".into()));
/// state.advance(1);
/// let digest = state.checkpoint_digest();
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
pub struct StreamState {
    /// 状态 id（对应计划里的 `state.id`）。
    pub id: String,
    /// 当前版本号；每次 `checkpoint_now` 递增。
    pub version: u64,
    /// 已推进的偏移（拍 / token / step 数）。
    pub offset: u64,
    /// 最近一次检查点的摘要（sha256 十六进制）；从未检查点时为 `None`。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint: Option<String>,
    /// 副本标识 / 额外熵（设备、dtype、分片……）；参与摘要，不参与推进。
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub salt: Option<String>,
}

impl StreamState {
    /// 从零开始的一份状态。
    pub fn new(id: impl Into<String>, version: u64, salt: Option<String>) -> Self {
        Self {
            id: id.into(),
            version,
            offset: 0,
            checkpoint: None,
            salt,
        }
    }

    /// 推进 `n` 拍。
    ///
    /// `offset + n` 超过 `u64::MAX` 时返回 [`ObserveError::StreamOverflow`]，
    /// 且 `offset` 保持不变（不回绕、不饱和成假数字）。
    pub fn advance(&mut self, n: u64) -> Result<(), ObserveError> {
        let next = self.offset.checked_add(n).ok_or_else(|| {
            ObserveError::StreamOverflow(format!(
                "状态 `{}` 的 offset {} + {n} 溢出 u64；说明推进计数已经失去意义，\
                 请重置 StreamState 或改用更小的计量粒度",
                self.id, self.offset
            ))
        })?;
        self.offset = next;
        Ok(())
    }

    /// 当前状态的计算摘要（sha256 十六进制，64 字符）。
    ///
    /// 摘要覆盖 `id`、`version`、`offset` 与 `salt`；`checkpoint` 字段本身
    /// **不参与**（否则摘要无法稳定复算）。字段之间用分隔字节隔开，
    /// 避免 `("a", "bc")` 与 `("ab", "c")` 撞摘要。
    pub fn checkpoint_digest(&self) -> String {
        let mut hasher = Sha256::new();
        hasher.update(b"atlas.observe.stream/1");
        hasher.update([0x1f]);
        hasher.update(self.id.as_bytes());
        hasher.update([0x1f]);
        hasher.update(self.version.to_le_bytes());
        hasher.update([0x1f]);
        hasher.update(self.offset.to_le_bytes());
        hasher.update([0x1f]);
        match &self.salt {
            Some(salt) => {
                hasher.update([1u8]);
                hasher.update(salt.as_bytes());
            }
            None => hasher.update([0u8]),
        }
        hex::encode(hasher.finalize())
    }

    /// 打检查点：版本 +1，写入当前摘要。
    ///
    /// 返回写入的摘要。版本溢出返回 [`ObserveError::StreamOverflow`]。
    pub fn checkpoint_now(&mut self) -> Result<String, ObserveError> {
        let next = self.version.checked_add(1).ok_or_else(|| {
            ObserveError::StreamOverflow(format!(
                "状态 `{}` 的 version {} 溢出 u64；请换一个 id 重新开始",
                self.id, self.version
            ))
        })?;
        self.version = next;
        let digest = self.checkpoint_digest();
        self.checkpoint = Some(digest.clone());
        Ok(digest)
    }

    /// 把状态翻译成一条记录可回填的 `(state_version, freshness)`。
    ///
    /// `freshness` 取检查点摘要；从未检查点时为 [`Self::checkpoint_digest`] 的
    /// 实时摘要（记录读数时的状态指纹），保证「记录有新鲜度可查」。
    pub fn record_stamp(&self) -> (u64, String) {
        let freshness = self
            .checkpoint
            .clone()
            .unwrap_or_else(|| self.checkpoint_digest());
        (self.version, freshness)
    }

    /// 校验自身：id 非空；`checkpoint` 若存在必须是 64 位十六进制的小写串。
    pub fn violations(&self) -> Vec<Violation> {
        let mut out = Vec::new();
        if self.id.trim().is_empty() {
            out.push(Violation::new(
                "observe.state",
                "StreamState.id",
                "为空（阈值：非空）；流式状态必须有稳定名字",
            ));
        }
        if let Some(checkpoint) = &self.checkpoint {
            let hex_ok = checkpoint.len() == 64
                && checkpoint
                    .chars()
                    .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c));
            if !hex_ok {
                out.push(Violation::new(
                    "observe.state",
                    "StreamState.checkpoint",
                    format!(
                        "为 `{checkpoint}`（阈值：64 位十六进制小写串）；\
                         检查点摘要必须来自 checkpoint_digest()，不得手写"
                    ),
                ));
            }
        }
        out
    }
}
