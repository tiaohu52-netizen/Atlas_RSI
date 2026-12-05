"""Worker 作业台：模型装载与驻留、行集选择、批次装配与请求分派。"""

from __future__ import annotations
import argparse
import json
import os
import sys
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from worker_inputs import arm_label, batch_sample_identity, cut_ids, event_status, finite_number, int_ids, intervention_arms, layer_index, load_measure_plan, measure_qty_meta, measure_rows_from_ids, optional_int, read_intervene_request_keys, reject_unsupported_primitives
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version
from worker_model_cache import ModelCache
from atlas_runtime.device import resolve_device
from worker_adapters import mount_adapter
from worker_paths import _ENTRY
from worker_probes import PROBE_NAMES, _accepts_primitives, _call_op, _condition_cache, _probe_extra

# --------------------------------------------------------------------------- worker
class Worker:
    """一个 worker 进程 = 一台模型的作业台；每个 op 在自己的模块里执行。

    **为什么缓存已装载的模型**：27B 的装载要几分钟；
    一个会话里跑多个探针（readout → attn → inner）不该每条请求重载一次。
    驻留上限可由运行者设置。模型也可以通过 `op=unload` 显式释放。
    **为什么这里只留装载与批次装配**：测量语义在各 op 模块里，入口不碰算术（PY-1）。
    """

    #: 入口模块（python/atlas_worker.py）的命名空间：入口用它自己的子类绑定。
    #:
    #: 探针族装配的替身接缝落在**入口模块**上（外部按模块替换 build_registry /
    #: discovered_probe_classes），所以 Worker 必须回**入口的命名空间**取那个名字；
    #: 绑的是命名空间本身而不是函数对象，入口上的替换立刻生效。
    #: 每个入口实例各有一份自己的命名空间 ⇒ 绑定放在子类上，不放在本模块的全局。
    FACADE_NAMESPACE: Optional[Dict[str, Any]] = None

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._models = ModelCache()
        self.load_counts = dict(attempts=0, loads=0, hits=0)
        # op=command 用它承载命令自己的退出码语义（0/1/2）；其它 op 恒为 0。
        self.exit_code = 0
        self._atlas_context: Any = None
        #: 每条 spec 的**设备协商记录**（请求的 / 声明的 / 采用的 / 试过的）——回执里可见。
        self.device_negotiations: Dict[str, Dict[str, Any]] = {}
        #: 协商后**实际使用**的设备（还没协商过就是 None ⇒ 用请求的那个）。
        self._effective_device: Optional[str] = None
        #: **请求里的** device 字段（每条请求刷新；空串 = 这条请求没写）。
        self._request_device: str = ""

    def atlas_context(self) -> Any:
        """Lazy handle to Atlas native Store, Catalog, and Formula engine."""
        if self._atlas_context is None:
            from atlas_runtime.native_context import AtlasContext

            self._atlas_context = AtlasContext()
        return self._atlas_context

    @cached_property
    def requested_device(self) -> str:
        """调用方**请求**的设备（--device / ATLAS_DEVICE / 本机后端）——协商的输入。"""
        return resolve_device(self.args.device)

    @property
    def device(self) -> str:
        """执行设备：协商之后是**实际跑的那个**；没协商过就是请求的那个。"""
        return self._effective_device or self.requested_device

    @property
    def known_device(self) -> Optional[str]:
        """Control-plane receipts can report the device already selected, or leave it unknown."""
        if self._effective_device:
            return self._effective_device
        if "requested_device" in self.__dict__:
            return self.requested_device
        return None if self.args.device in (None, "", "auto") else self.args.device

    # ---- 装载 ----
    def load(self, spec: str, adapter: str = "") -> Any:
        """按 model spec 装载模型（**只有注册表这一条路**：认领它的适配器负责装载）。

        以前这里在适配器报错后再去 import 运行时的 `loaders` 兜一层 —— 那个模块已经
        删掉了（`atlas_runtime.adapters` 是唯一装载入口），而那一层吞掉的是**真原因**。
        """
        from atlas_runtime.adapters.base import resolve_request_device
        wanted = resolve_request_device(
            {"device": self._request_device} if self._request_device else {},
            self.requested_device)
        key = ModelCache.key(spec, adapter)
        cached = self._models.get(key)
        if cached is not None:
            cached_device = str((getattr(cached, "meta", None) or {}).get("device") or "")
            if self._request_device and cached_device and cached_device != wanted:
                # 请求**点名**了设备，而缓存里的模型声明自己在别的设备上 ⇒ 不静默复用。
                # 没点名设备时沿用会话默认：缓存命中语义与从前一致，不会因为协商回退而反复重载。
                self._models.pop(key)
                ModelCache.drop(cached)
            else:
                self.load_counts["hits"] += 1
                return cached
        self._models.prepare_load()
        self.load_counts["attempts"] += 1
        loaded = self._load_negotiated(spec, wanted)
        self.load_counts["loads"] += 1
        # 记下**协商后实际使用**的设备：请求点名设备时缓存命中判断要读得到它；
        # 适配器没自报就由协商记录补上（不猜、不编）。
        _meta = getattr(loaded, "meta", None)
        if isinstance(_meta, dict) and not _meta.get("device"):
            _selected = str(self._effective_device or "")
            if _selected:
                _meta["device"] = _selected
        try:
            ModelCache.admit(loaded, spec)
            if adapter:
                mount_adapter(loaded, adapter, self.device)
        except Exception:
            ModelCache.drop(loaded)
            raise
        self._models.put(key, loaded)
        return loaded

    def _load_negotiated(self, spec: str, wanted: str = "") -> Any:
        """按**适配器自己声明的**设备能力装载；协商过程写进回执，不静默换路。

        默认设备（``--device`` / ``ATLAS_DEVICE`` / 本机后端）只是**请求**：认领这条
        spec 的适配器若自己声明了可行设备，就按它的声明选；它没声明就先按请求试，被它
        以设备原因拒绝时显式记录这次拒绝、再按它给的可行集合重试。
        """
        from atlas_runtime import adapters as AD
        from atlas_runtime.device import negotiate_device

        requested = str(wanted or self.requested_device)
        adapter = AD.adapter_for(spec).adapter
        try:
            loaded, record = negotiate_device(
                adapter, requested,
                attempt=lambda device: AD.load(spec, device=device))
        except Exception as exc:
            record = getattr(exc, "device_negotiation", None)
            if record is not None:
                self.device_negotiations[str(spec)] = record
            raise
        self.device_negotiations[str(spec)] = record
        self._effective_device = record["selected"]
        return loaded

    def unload(self, spec: str, adapter: str = "") -> bool:
        """显式卸载一条 spec；返回它是否原本驻留。"""
        return self._models.unload(ModelCache.key(spec, adapter))

    def resident(self) -> List[str]:
        """当前驻留的 spec（最久未用在前）。"""
        return self._models.resident()

    # ---- 行集 ----
    def row_source(self, rowset: str) -> Any:
        """行集来源（复用运行时自己的 RowSource，不另写一套读文件的逻辑）。"""
        from atlas_runtime.adapters.base import RowSource

        path = self.args.rows or os.environ.get("ATLAS_ROWS") or ""
        if not path:
            raise ValueError("没有行集：给 --rows <rows.jsonl>（或设 ATLAS_ROWS）")
        if not os.path.exists(path):
            raise ValueError("行集文件不存在：%s" % path)
        return RowSource(rows_path=path,
                         template_path=self.args.template or "",
                         tokenizer_path=self.args.tokenizer or "",
                         rowset=rowset)

    def select_rows(self, rs: Any, want: Sequence[str]) -> List[Dict[str, Any]]:
        """按请求里的行 id 取行；不给就取行集前 N 行（PROTOCOL §1.1）。"""
        rows = rs.rows(0)
        if not rows:
            raise ValueError("行集是空的：%s" % rs.rows_path)
        if want:
            keep = {str(w) for w in want}
            picked = [r for r in rows if str(r.get("id")) in keep]
            missing = keep - {str(r.get("id")) for r in picked}
            if missing:
                raise ValueError("请求里的行 id 在行集中不存在：%s" % ", ".join(sorted(missing)[:8]))
            return picked
        return rows[: max(1, int(self.args.n))]

    # ---- 探针运行台（op=probe 用）----
    def probe_names(self) -> Sequence[str]:
        return PROBE_NAMES

    def registry_for(self, probe: str) -> Any:
        namespace = self.FACADE_NAMESPACE
        if namespace is None:
            raise RuntimeError("worker 入口命名空间未装配：python/atlas_worker.py 用子类绑定它")
        return namespace["build_registry"](probe)

    def probe_extra(self, req: Dict[str, Any]) -> Dict[str, Any]:
        return _probe_extra(req)

    def condition_cache(self, req: Dict[str, Any], device: str) -> Dict[str, Dict[str, Any]]:
        return _condition_cache(req, device)

    # ---- 请求分派：每个 op 一个模块（PY-10），op 名由目录发现（PY-4）----
    def handle(self, req: Dict[str, Any], *,
               emit_observation: Optional[Callable[[Dict[str, Any]], None]] = None) -> List[Dict[str, Any]]:
        """处理一条请求 ⇒ 一串响应行（bundle…，最后 done 或 error）。"""
        op = str(req.get("op") or "")
        module = load_op_module(op)
        if not callable(module) and not _accepts_primitives(module):
            # 只有声明执行 primitives 的 op 才收非空数组；其余带着臂进来就是错。
            reject_unsupported_primitives(req)
        # 请求里的 device：**不许被静默丢弃**。装载时按它选设备（见 load）。
        self._request_device = str(req.get("device") or "")
        return _call_op(module, op, self, req, emit_observation)

    # ---- 干预与测量的批次装配 ----
    def batch_for(self, ids: Sequence[int], rowset: str, sample_id: str = "row") -> Any:
        """请求里的一串 token ⇒ 探针的 ``Batch``（FC0：移位只做一次）。

        **这里不再 ``torch.roll`` 目标**：``target_ids = ids``，next-token 的对齐由
        读数层 / IR 做一次（logits[:, :-1] 对 target[:, 1:]）。两处都移就变成双移位
        （每行少一个预测位、且配错一个 token）—— 这正是 FC0 对账抓到的读数偏差来源。
        位置掩码覆盖**全部** T 个位置：切 [1:] 后正好剩 T-1 个预测位，一个都不少。
        """
        import torch

        from atlas_runtime.probes.base import Batch

        row = [int(v) for v in ids]
        if not row:
            raise ValueError("批次是空的：干预前向至少要一个 token（不补零、不猜）")
        if len(row) < 2:
            raise ValueError("批次只有 1 个 token：next-token 读数需要至少 2 个位置")
        device = self.device if self.device not in ("", None) else "cpu"
        ids_tensor = torch.tensor([row], dtype=torch.long, device=device)
        return Batch(sample_id=sample_id,
                     input_ids=ids_tensor,
                     target_ids=ids_tensor.clone(),   # 不移位：移位只由读数层做一次
                     seg_ids=None,
                     seg_names=[],
                     positions=torch.ones_like(ids_tensor, dtype=torch.bool),
                     extra={"rowset": rowset, "scope": "n/a", "render_source": "request"})

    def measure_inputs(self, req: Dict[str, Any]) -> Tuple[List[List[int]], str]:
        """op=measure / intervene 的输入 token 行 ⇒ ([[id,...], ...], 行集名)。

        **为什么不给默认值**：op=observe 用 ``[0]`` 探活没关系，测量不行 ——
        给一行不属于任何评测集的 token 会得到一个「合法但无意义」的读数。
        """
        cut = optional_int(req.get("cut") if req.get("cut") is not None else self.args.cut, "cut")
        rowset = str(req.get("rowset") or self.args.rowset or "")
        raw = req.get("input_ids")
        if raw is not None:
            if not rowset:
                raise ValueError("input_ids 不能绕过 rowset 身份：必须同时提供 rowset")
            rows = measure_rows_from_ids(raw)
            return [cut_ids(r, cut) for r in rows], rowset
        rs = self.row_source(rowset or "?")
        picked = self.select_rows(rs, [str(r) for r in (req.get("rows") or [])])
        rows: List[List[int]] = []
        for row in picked:
            ids = row.get("ids")
            if ids is None:
                ids = row.get("input_ids")
            if not ids:
                raise ValueError("行 %r 没有 ids：测量不补 token" % row.get("id"))
            rows.append(cut_ids(int_ids(ids, "row %r ids" % row.get("id")), cut))
        return rows, rs.rowset or rowset or "?"

    def load_tokenizer(self, rs: Any) -> Any:
        """装分词器（行里已预渲染 ids 时可以没有）。"""
        path = rs.tokenizer_path
        if not path or not os.path.exists(path):
            return None
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(path)

    @staticmethod
    def load_template(rs: Any) -> str:
        path = rs.template_path
        if not path or not os.path.exists(path):
            return ""
        with open(path, encoding="utf-8") as fh:
            return fh.read()

    def seg_names(self, row: Dict[str, Any]) -> List[str]:
        """段名（段轴的标签）。

        **为什么它决定有没有段量**：探针只在「有段名」时才产出分段读数；
        没有段名就不产出对应 bundle（而不是产出空段）。
        """
        if self.args.seg_names:
            return [s for s in self.args.seg_names.split(",") if s]
        names = row.get("seg_names")
        if isinstance(names, (list, tuple)):
            return [str(s) for s in names]
        seg_tokens = row.get("seg_tokens")
        if isinstance(seg_tokens, dict) and seg_tokens:
            # 真行集把段名放在 seg_tokens（段名 → 该段 token 数），
            # 插入顺序就是段 id 顺序 ⇒ 取键序即段名表。
            return [str(k) for k in seg_tokens]
        return []

    def script_line(self, req: Dict[str, Any]) -> str:
        """可复跑的命令（PROTOCOL §1.3.5：provenance.script 必须指向可复跑的命令）。"""
        parts = [sys.executable, os.path.abspath(_ENTRY)]
        if self.args.rows:
            parts += ["--rows", self.args.rows]
        if self.args.rowset:
            parts += ["--rowset", self.args.rowset]
        parts += ["--device", self.device, "--n", str(self.args.n), "--cut", str(self.args.cut)]
        parts += ["--request", json.dumps(req, ensure_ascii=False)]
        return " ".join(parts)
