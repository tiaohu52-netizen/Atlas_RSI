"""Embedded Atlas observation nodes.

The node layer is deliberately independent of any model family. Adapters expose
roles and module paths; nodes attach to those declared boundaries and reduce
observations online instead of retaining full activation tapes.

各文件的职责：

* ``contracts`` —— 节点规格与事件（``NodeSpec`` / ``ObservationEvent``）；
* ``resolver`` —— 模块解析（``TreeIndex`` / ``NodeResolver``），一次遍历建索引；
* ``hooks`` —— 钩子归属（``HookSession``）；
* ``store`` —— 有界捕获存储（``CaptureStore`` / ``Captured``）；
* ``stream`` —— 在线统计（``StreamingObserver`` / ``GradientMoments``）；
* ``attachment`` —— 挂载（``AtlasAttachment``）；
* ``sessions`` —— 生成 / 训练生命周期（``GenerationSession`` / ``TrainingSession``）；
* ``aggregate`` —— ``ObservationEvent`` → ``atlas.observation/1``（``Aggregator``）。
"""

from .aggregate import Aggregator, aggregate_events
from .api import observe
from .attachment import AtlasAttachment
from .contracts import (CapturePolicy, NodeSpec, ObservationEvent, ObservationMode, Phase,
                        normalize_port)
from .hooks import HookSession
from .plan import describe, load_plan
from .resolver import NodeResolver, TreeIndex, parse_selector
from .sessions import GenerationSession, TrainingSession
from .store import Captured, CaptureStore
from .stream import (GradientMoments, KahanSum, OnlineMoments, StreamingObserver,
                     WindowedStats, WindowStats)

__all__ = [
    "Aggregator",
    "AtlasAttachment",
    "CapturePolicy",
    "Captured",
    "CaptureStore",
    "GradientMoments",
    "GenerationSession",
    "HookSession",
    "KahanSum",
    "NodeResolver",
    "NodeSpec",
    "ObservationEvent",
    "ObservationMode",
    "OnlineMoments",
    "Phase",
    "StreamingObserver",
    "TrainingSession",
    "TreeIndex",
    "WindowedStats",
    "WindowStats",
    "aggregate_events",
    "describe",
    "load_plan",
    "normalize_port",
    "observe",
    "parse_selector",
]
