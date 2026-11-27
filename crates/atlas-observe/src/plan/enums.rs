//! 开放词表：目标寻址、观测模式 / 阶段、采集策略、端口种类、记录推进状态。

use atlas_core::open_enum;

open_enum! {
    /// 目标寻址方式。
    ///
    /// 已知三种：`module`（按模块名）/ `role`（按角色）/ `path`（按结构化路径）。
    /// 未知寻址方式由后端解释，Atlas 不拒收。
    pub enum TargetKind {
        /// 按模块名寻址（`blocks.3.attn.q_proj`）。
        Module => "module",
        /// 按角色寻址（`residual_pre` / `attn_out` 等模型自报名）。
        Role => "role",
        /// 按结构化路径寻址（`layers[0].mlp`）。
        Path => "path",
    }
}

open_enum! {
    /// 节点的观测模式。
    ///
    /// - `observe`：只读。不改网络、不改状态；可以在任何阶段发生。
    /// - `transform`：允许在 `pre` / `forward` 改写张量（只写不读回）。
    ///   改写会改变模型实际行为，所以必须指向真实 `target`，且不得声明
    ///   `state`（否则「临时改写」就成了「持久化状态写入」）。
    pub enum ObservationMode {
        /// 只读观测（默认）。
        Observe => "observe",
        /// 前向改写。
        Transform => "transform",
    }
}

open_enum! {
    /// 观测发生的阶段。
    pub enum ObservationPhase {
        /// 前向之前（加载 / 构造 / 预处理后）。
        Pre => "pre",
        /// 前向中（默认）。
        Forward => "forward",
        /// 反向中。
        Backward => "backward",
        /// 优化器步之后。
        Step => "step",
        /// 逐 token 的解码步中。
        Token => "token",
    }
}

open_enum! {
    /// 采集 / 保留策略。
    ///
    /// 这是「保留」而不是「计算」：统计量永远可以算，但**保留张量**要花显存 /
    /// 内存，所以必须显式声明，默认只留标量统计。
    pub enum CapturePolicy {
        /// 只保留标量统计（默认）：丢张量，只留 sum / mean / norm 等。
        StatsOnly => "stats_only",
        /// 反传到 CPU 后脱离计算图保留。
        DetachCpu => "detach_cpu",
        /// 反传到 GPU 后脱离计算图保留。
        DetachGpu => "detach_gpu",
        /// 固定页内存（CPU），避免再次拷贝。
        PinnedCpu => "pinned_cpu",
        /// 保留计算图，供后续反向 / 二阶使用；只允许 `backward` / `step` 阶段。
        RetainGraph => "retain_graph",
    }
}

open_enum! {
    /// 输出端口的种类。
    ///
    /// primary 是「主值」：必须被下游引用，否则是装饰值。side / event /
    /// artifact 是**合法 sink**：旁路统计、事件、落盘附件，不需要下游消费者。
    /// 这是本 crate 与算术包的差别 —— 观测的旁路结果本身有意义。
    pub enum PortKind {
        /// 主值：观测的核心产出，必须有消费方。
        Primary => "primary",
        /// 旁路值：诊断 / 辅助统计，允许无消费方。
        Side => "side",
        /// 事件：训练 / 推理过程中的信号（loss spike、NaN、路由切换……）。
        Event => "event",
        /// 附件：落盘产物（直方图、序列化张量、trace 文件）的句柄。
        Artifact => "artifact",
    }
}

impl PortKind {
    /// 是否是合法 sink（无下游消费方也不算孤儿）。
    pub fn is_sink(&self) -> bool {
        matches!(self, Self::Side | Self::Event | Self::Artifact)
    }

    /// 是否必须被消费（`primary`；未知种类由读者自己解释，不在这里判违规）。
    pub fn requires_consumer(&self) -> bool {
        matches!(self, Self::Primary)
    }
}

open_enum! {
    /// 记录的推进状态：这一条是「算完了」「还在流」「被丢了」还是「没到」。
    ///
    /// 只有到达终态（`done`）的结论才参与计划状态推导；`pending` / `running`
    /// 是**流式中间态**，绝不能被折算成 `missing` —— 没到 ≠ 没有。
    pub enum RecordProgress {
        /// 已到达终态（看记录的 `status` 字段）。
        Done => "done",
        /// 还没开始（排队中）。
        Pending => "pending",
        /// 正在流式产出。
        Running => "running",
        /// 被显式丢弃（预算 / 采样 / 用户取消）。
        Dropped => "dropped",
    }
}

/// 是否是已知的寻址方式（未知时不判违规）。
pub fn is_known_target_kind(kind: &str) -> bool {
    TargetKind::from_name(kind).is_known()
}
