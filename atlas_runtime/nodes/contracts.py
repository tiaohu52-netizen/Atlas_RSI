from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Optional, Sequence


class ObservationMode(str, Enum):
    OBSERVE = "observe"
    TRANSFORM = "transform"


class Phase(str, Enum):
    """观测相位。

    ``PRE`` / ``FORWARD`` 由模块 hook 触发（:class:`AtlasAttachment` 管）；
    ``LOSS`` / ``BACKWARD`` / ``STEP`` / ``TOKEN`` 由会话对象
    （:class:`TrainingSession` / :class:`GenerationSession`）或后端显式触发，
    走到聚合器时可能与钩子事件交错，顺序由 ``sequence`` 决定。
    """

    PRE = "pre"
    FORWARD = "forward"
    LOSS = "loss"
    BACKWARD = "backward"
    STEP = "step"
    TOKEN = "token"


class CapturePolicy(str, Enum):
    STATS_ONLY = "stats_only"
    DETACH_CPU = "detach_cpu"
    DETACH_GPU = "detach_gpu"
    PINNED_CPU = "pinned_cpu"
    RETAIN_GRAPH = "retain_graph"


def normalize_port(port: Optional[str]) -> str:
    """端口名规范化：``in``/``args``/``input`` → ``input``，``out``/``result`` → ``output``。

    未知端口名抛 ``ValueError``（端口语义只在这里定义一次，resolver 不管端口）。
    """
    key = (port or "output").strip().lower()
    if key in ("output", "out", "result", "outputs"):
        return "output"
    if key in ("input", "in", "args", "inputs"):
        return "input"
    raise ValueError("unknown node port: %r（只接受 input / output）" % (port,))


@dataclass(frozen=True)
class NodeSpec:
    id: str
    target: str
    target_kind: str = "module"
    port: str = "output"
    mode: ObservationMode = ObservationMode.OBSERVE
    phase: Phase = Phase.FORWARD
    capture: CapturePolicy = CapturePolicy.STATS_ONLY
    every: int = 1
    window: int = 1
    roles: Sequence[str] = ()
    transform: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    # 解析收窄：``int``（层号）/ 数字串 / 名字正则；见 resolver.parse_selector。
    # 放在末尾并带默认值，保证位置参数构造的旧调用不受影响。
    selector: Optional[Any] = None

    def __post_init__(self) -> None:
        if not self.id or not self.target:
            raise ValueError("node id and target are required")
        if self.every < 1 or self.window < 1:
            raise ValueError("every and window must be positive")
        if self.mode == ObservationMode.TRANSFORM and self.capture == CapturePolicy.RETAIN_GRAPH:
            raise ValueError("transform nodes cannot retain an observation graph")
        # 尽早把端口名规范化错误的节点挡在 attach 之前（fail-closed 的第一道）。
        normalize_port(self.port)


@dataclass
class ObservationEvent:
    """一条观测事件。

    ``status`` 是对这次观测的**显式**判定（``ok`` / ``missing`` / ``dropped`` /
    ``needs_backend`` / ``error``）；``None`` 表示“没有显式判定，由聚合器按载荷
    推断”。端口与窗口等定位信息在 ``provenance`` 里。
    """

    node_id: str
    phase: Phase
    sequence: int
    value: Any = None
    stats: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)
    dropped: bool = False
    reason: Optional[str] = None
    status: Optional[str] = None
