#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atlas 的 NDJSON Worker 入口。

请求中的 op 对应 worker_op_<op> 模块。带 quantity 的后端请求由声明的后端处理。
操作可以复用加载的模型、分块张量计算、调用原生公式，或直接处理已有观测。
读数与研究结果由各操作返回，执行记录随请求保存。stdout 只写协议响应，日志发往 stderr。"""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import os
import sys
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# 找 atlas_runtime 与 worker 的 op 模块
# ---------------------------------------------------------------------------
# worker 位于工作区的 python/ 下；运行时目录与 python/ 同级。
# 目录不同时可用 ATLAS_RUNTIME_ROOT 指定运行时所在的父目录。
_HERE = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_HERE)
_RUNTIME_ROOT = os.environ.get("ATLAS_RUNTIME_ROOT") or _PARENT
if _RUNTIME_ROOT and os.path.isdir(os.path.join(_RUNTIME_ROOT, "atlas_runtime")):
    if _RUNTIME_ROOT not in sys.path:
        sys.path.insert(0, _RUNTIME_ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from worker_inputs import (arm_label, batch_sample_identity, cut_ids, event_status,
                           finite_number, int_ids, intervention_arms, layer_index,
                           load_measure_plan, measure_qty_meta, measure_rows_from_ids,
                           optional_int, read_intervene_request_keys,
                           reject_unsupported_primitives)
from worker_protocol import (MAX_ROW_ERRORS, OP_MODULE_PREFIX,
                             adapt_stream_row, bundle_to_protocol, digest_json, emit,
                             encode_value, error_line, load_op_module, now,
                             operation_index, plain_bundle, schema_id, worker_ops,
                             wire_value, worker_protocol_version)
from worker_receipts import ExecutionCost, ir_reference, ir_root, sha256_of_file
from worker_model_cache import ModelCache
from atlas_runtime.device import resolve_device

#: worker op 的模块命名约定与发现逻辑在 `worker_protocol`（PY-10「一个 op 一个模块」
#: + PY-4「入口不写算子名单」）；这里只消费它，不留第二份。

class ProtocolVersionError(ValueError):
    """请求声明的线格式版本不受支持。"""


def require_supported_version(req: Dict[str, Any]) -> None:
    """请求可以缺省 version（调用方未声明），但声明了就必须是当前版本。"""
    declared = req.get("version")
    current = worker_protocol_version()
    if declared is not None and declared != current:
        raise ProtocolVersionError(
            "worker 只支持 version %s，请求声明了 %r" % (current, declared))

#: 探针族的登记表是**数据**（`python/worker_probe_groups.json`）：
#: 族名 ⇒ 该族包含的探针 `Probe.key`（每个探针类自己声明）。名字表写进 Python
#: 就是 PY-4/PY-5 违例（算子名单 + 模型内部名字面量）。
PROBE_GROUP_FILE = "worker_probe_groups.json"

#: 探针包：可寻址探针由**自己的声明**（``Probe.key``）进入注册表。
PROBE_PACKAGE = "atlas_runtime.probes"
PROBE_KEY_ATTRIBUTE = "key"
#: `Probe` 基类的默认 key 不是声明 ⇒ 没显式声明 key 的类不可寻址。
PROBE_UNDECLARED_KEY = "probe"

#: bundle / plan / computation / 组件索引的 id 一律从生成的登记表取
#: （`worker_protocol.schema_id`，PY-7）。原先自造的 `atlas.self_index/1` 已退役：
#: `atlas component index` 用的注册 kind 就是 `component_index`，同一个东西不该有两个契约名。

# --------------------------------------------------------------------------- 兼容别名
# 旧测试与外部脚本用下划线名调用 worker 内部的适配函数。拆分（PY-10）之后实现搬到
# worker_inputs / worker_protocol / worker_receipts，这里只保留**同一份实现**的别名，
# 不是第二套代码：改实现只需要改那三个模块。
_batch_sample_identity = batch_sample_identity
_arm_label = arm_label
_bundle_to_protocol = bundle_to_protocol
_cut_ids = cut_ids
_encode_value = encode_value
_event_status = event_status
_finite_number = finite_number
_int_ids = int_ids
_intervention_arms = intervention_arms
_ir_reference = ir_reference
_layer_index = layer_index
_load_measure_plan = load_measure_plan
_measure_qty_meta = measure_qty_meta
_measure_rows_from_ids = measure_rows_from_ids
_now = now
_operation_index = operation_index
_optional_int = optional_int
_plain_bundle = plain_bundle
_reject_unsupported_primitives = reject_unsupported_primitives
_read_intervene_request_keys = read_intervene_request_keys
_sha256_of_file = sha256_of_file
_ir_root = ir_root
_execution_cost = ExecutionCost


# --------------------------------------------------------------------------- 依赖缺失（是数据，不是沉默）
class MissingDependency(RuntimeError):
    """重依赖在这台机器上不可用：原因与修法一起进 error 行，不静默降级、不假装跑得动。"""

    def __init__(self, cause: ModuleNotFoundError) -> None:
        super().__init__(str(cause))
        self.where = "worker / import"
        self.hint = f"在该 Worker 的 Python 环境中提供缺少的模块 {cause.name or str(cause)}"


# --------------------------------------------------------------------------- 探针族（数据 + 声明）
def probe_group_table() -> Dict[str, List[str]]:
    """族名 ⇒ 该族包含的探针 key。登记表是数据；读不到就明说缺哪个文件。"""
    path = os.path.join(_HERE, PROBE_GROUP_FILE)
    if not os.path.isfile(path):
        raise ValueError("探针族登记表不存在：%s（PROTOCOL §1.1 的 `probe` 字段由它解释）" % path)
    with open(path, encoding="utf-8") as handle:
        table = json.load(handle)
    groups = table.get("groups")
    if not isinstance(groups, dict) or not groups:
        raise ValueError("探针族登记表 %s 里没有非空的 `groups` 对象" % path)
    return {str(name): [str(key) for key in keys] for name, keys in groups.items()}


class _DeclaredProbeNames:
    """PROTOCOL §1.1 的探针族名，**首次访问时**才从数据文件读（导入无副作用，PY-10）。

    留这个只读视图是因为旧测试与 `worker_op_probe` 的报错文案要用 `probe_names`；
    它不复制名单：内容永远是那份数据文件。
    """

    __slots__ = ()

    def _names(self) -> List[str]:
        try:
            return sorted(probe_group_table())
        except Exception:
            return []

    def __iter__(self):
        return iter(self._names())

    def __len__(self) -> int:
        return len(self._names())

    def __getitem__(self, index: Any) -> Any:
        return self._names()[index]

    def __contains__(self, name: object) -> bool:
        return name in self._names()


#: 遗留名兼容：`worker.PROBE_NAMES` 仍是可迭代的族名视图。
PROBE_NAMES = _DeclaredProbeNames()


def discovered_probe_classes() -> Dict[str, Any]:
    """探针包里的**可寻址探针**：``{Probe.key: 类}``，名字由每个类自己声明（PY-5）。

    只认在该模块里定义的 ``Probe`` 子类；没有显式 key（还是基类默认值）的类不可寻址。
    两个类声明同一个 key ⇒ 说清楚冲突，不后写覆盖前写。
    """
    import pkgutil

    from atlas_runtime.probes import base as probe_base

    package = importlib.import_module(PROBE_PACKAGE)
    package_path = list(getattr(package, "__path__", None) or [])
    if not package_path:
        package_path = [os.path.abspath(os.path.join(_HERE, "..", "atlas_runtime", "probes"))]
    found: Dict[str, Any] = {}
    for info in pkgutil.iter_modules(package_path):
        if info.name == "base":
            continue
        module = importlib.import_module("%s.%s" % (PROBE_PACKAGE, info.name))
        for attribute in vars(module).values():
            if not inspect.isclass(attribute) or not issubclass(attribute, probe_base.Probe):
                continue
            if attribute.__module__ != module.__name__:
                continue          # 从别处导入的类归它自己的模块管
            key = str(getattr(attribute, PROBE_KEY_ATTRIBUTE, "") or "")
            if not key or key == PROBE_UNDECLARED_KEY:
                continue          # 没声明 key 的基类 / 混入不是可寻址探针
            if key in found and found[key] is not attribute:
                raise ValueError("探针 key %r 被 %s 和 %s 同时声明；同一口径不该有两个实现"
                                 % (key, found[key].__name__, attribute.__name__))
            found[key] = attribute
    return found


def _accepts_primitives(module: Any) -> bool:
    """op 模块是否声明自己执行 primitives（入口不写 op 名字链，PY-4）。"""
    return bool(getattr(module, "accepts_primitives", False))


def _call_op(module: Any, op: str, worker: Any, req: Dict[str, Any],
             emit_observation: Optional[Callable[[Dict[str, Any]], None]]) -> List[Dict[str, Any]]:
    """调用包提供的研究函数，或运行提供流式回执的 Worker 模块。"""
    if callable(module):
        value = module(worker, req)
        return [{"done": {"output": {"schema": getattr(module, "output_schema", "application/json"),
                                     "value": value}}}]
    handler = getattr(module, "op_%s" % op, None)
    if not callable(handler):
        raise ValueError("op 模块 %s 没有可调用的 op_%s(worker, req)" % (module.__name__, op))
    parameters = inspect.signature(handler).parameters
    if len(parameters) <= 1:
        return handler(worker)
    if emit_observation is not None and "emit_observation" in parameters:
        return handler(worker, req, emit_observation=emit_observation)
    return handler(worker, req)


def _probe_extra(req: Dict[str, Any]) -> Dict[str, Any]:
    """请求 ⇒ 探针的 batch.extra（口径参数从这里进来，不在探针里写死）。"""
    from atlas_runtime.worker_probe import probe_extra

    return probe_extra(req)


def _condition_cache(req: Dict[str, Any], device: str) -> Dict[str, Dict[str, Any]]:
    """请求 ⇒ 条件消融的批次表。"""
    from atlas_runtime.worker_probe import condition_cache

    return condition_cache(req, device)


# --------------------------------------------------------------------------- 探针注册表
def build_registry(probe: str) -> Any:
    """PROTOCOL §1.1 的探针族名 ⇒ atlas_runtime 的探针对象。

    **族名到探针的对应关系是数据**（`worker_probe_groups.json`），**探针的名字是声明**
    （每个类自己的 ``Probe.key``）；这里既没有名单也没有按名字的 if 链（PY-4 / PY-5）。
    登记了族里有的 key 但探针包里没有类声明它 ⇒ 直接说漂移在哪，不静默少跑一个探针。
    """
    from atlas_runtime.probes.base import ProbeRegistry

    groups = probe_group_table()
    if probe not in groups:
        raise ValueError("未知探针 %r（登记表 %s 里的族：%s）"
                         % (probe, PROBE_GROUP_FILE, ", ".join(sorted(groups))))
    declared = discovered_probe_classes()
    reg = ProbeRegistry()
    for key in groups[probe]:
        klass = declared.get(key)
        if klass is None:
            raise ValueError("探针族 %r 要求 key %r，但 %s 里没有声明该 key 的 Probe 子类"
                             "（数据与代码漂移）" % (probe, key, PROBE_PACKAGE))
        reg.register(klass())
    return reg


def self_index() -> Dict[str, Any]:
    """遗留的机器可读 self-index（适配器 + operation + 执行器读数契约）。"""
    from atlas_runtime.adapters.registry import self_index as adapter_index
    from atlas_runtime.measure import REGISTRY

    # 信封与条目都用注册 kind `component_index`（与 `atlas component index` 同形状：
    # 契约必填 id）；Python 自造的 atlas.self_index/1 没有 Rust 契约，字段级校验整体落空。
    return {"schema": schema_id("component_index"), "id": "worker.self_index",
            "components": adapter_index() + operation_index() + REGISTRY.self_index()}


# --------------------------------------------------------------------------- worker
class Worker:
    """一个 worker 进程 = 一台模型的作业台；每个 op 在自己的模块里执行。

    **为什么缓存已装载的模型**：27B 的装载要几分钟；
    一个会话里跑多个探针（readout → attn → inner）不该每条请求重载一次。
    驻留上限可由运行者设置。模型也可以通过 `op=unload` 显式释放。
    **为什么这里只留装载与批次装配**：测量语义在各 op 模块里，入口不碰算术（PY-1）。
    """

    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._models = ModelCache()
        self.load_counts = dict(attempts=0, loads=0, hits=0)
        # op=command 用它承载命令自己的退出码语义（0/1/2）；其它 op 恒为 0。
        self.exit_code = 0
        self._atlas_context: Any = None

    def atlas_context(self) -> Any:
        """Lazy handle to Atlas native Store, Catalog, and Formula engine."""
        if self._atlas_context is None:
            from atlas_runtime.native_context import AtlasContext

            self._atlas_context = AtlasContext()
        return self._atlas_context

    @cached_property
    def device(self) -> str:
        """Probe the execution device when a backend first needs one."""
        return resolve_device(self.args.device)

    @property
    def known_device(self) -> Optional[str]:
        """Control-plane receipts can report the device already selected, or leave it unknown."""
        if "device" in self.__dict__:
            return self.device
        return None if self.args.device in (None, "", "auto") else self.args.device

    # ---- 装载 ----
    def load(self, spec: str, adapter: str = "") -> Any:
        """按 model spec 装载模型（**只有注册表这一条路**：认领它的适配器负责装载）。

        以前这里在适配器报错后再去 import 运行时的 `loaders` 兜一层 —— 那个模块已经
        删掉了（`atlas_runtime.adapters` 是唯一装载入口），而那一层吞掉的是**真原因**。
        """
        key = ModelCache.key(spec, adapter)
        cached = self._models.get(key)
        if cached is not None:
            self.load_counts["hits"] += 1
            return cached
        from atlas_runtime import adapters as AD

        self._models.prepare_load()
        self.load_counts["attempts"] += 1
        loaded = AD.load(spec, device=self.device)
        self.load_counts["loads"] += 1
        try:
            ModelCache.admit(loaded, spec)
            if adapter:
                mount_adapter(loaded, adapter, self.device)
        except Exception:
            ModelCache.drop(loaded)
            raise
        self._models.put(key, loaded)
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
        return build_registry(probe)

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
        parts = [sys.executable, os.path.abspath(__file__)]
        if self.args.rows:
            parts += ["--rows", self.args.rows]
        if self.args.rowset:
            parts += ["--rowset", self.args.rowset]
        parts += ["--device", self.device, "--n", str(self.args.n), "--cut", str(self.args.cut)]
        parts += ["--request", json.dumps(req, ensure_ascii=False)]
        return " ".join(parts)


# ---------------------------------------------------------------------------
# 挂载物（adapter）
# ---------------------------------------------------------------------------
def _lora_ckpt_location(loaded: Any, step: int, spec: str) -> str:
    """这一步增量权重放在哪儿：**环境变量是显式覆盖**，否则问认领这个模型的家族
    （`has_incremental_checkpoint` / `adapter_path` 是适配器自己声明的事实）。
    两处都给不出 ⇒ 说清楚缺哪一个，不编一个默认路径。
    """
    ckpt = os.environ.get("ATLAS_LORA_CKPT")
    if ckpt:
        return ckpt
    from atlas_runtime import adapters as AD

    name = str((loaded.meta or {}).get("adapter") or "")
    if not name:
        raise ValueError("adapter 字段 %r 要挂增量权重，但装载结果里没有出处说明这是哪一族"
                         "（loaded.meta 无 adapter）⇒ 设 ATLAS_LORA_CKPT=<ckpt 路径>" % spec)
    ad = AD.get(name)
    if not ad.has_incremental_checkpoint:
        raise ValueError("适配器 %s 声明它没有可挂载的增量权重 ⇒ adapter 字段 %r 挂不上"
                         % (name, spec))
    return ad.adapter_path(step)


def mount_adapter(loaded: Any, spec: str, device: str) -> None:
    """按协议 §1.1 的 ``adapter`` 字段挂上东西（LoRA step / 量化底座）。

    这个字段有**它自己的语法** ``<kind>[:参数][@角色]``（它不是模型 spec，spec 的
    拆解只在注册表里做一次）。kind 之外的参数不给就明说缺哪一项 —— 不替请求编事实。

    **为什么复用运行时自己的槽机制**：挂载是「模型之外、但影响模型的东西」，
    运行时已经有槽（atlas_runtime.slots）声明了挂哪、怎么生效、谁能测到；
    自己另写一套挂载会让同一个东西在两处有不同定义。
    """
    from atlas_runtime import slots as SL

    text = spec.strip()
    if not text:
        return
    body, _, role = text.partition("@")           # 角色写在最后：…@<role>
    kind, has_param, param = body.partition(":")  # 参数写在冒号后：kind:<param>
    role = role or "all"

    def _mount(slot_spec: Any, build) -> None:
        registry = SL.SlotRegistry()
        registry.register(slot_spec)
        # 注册表按 slot 自己声明的 kind 找 builder；不注册就会报「槽类型没有 builder」
        # ——那是配置漏了，不是模型的问题。
        registry.register_builder(slot_spec.kind, build)
        registry.load(slot_spec.key, loaded.model, loaded.manifest)
        loaded.meta["slots"] = registry.manifest()

    if kind == SL.LoRAGroupSlot.kind:
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺步数：写 lora:<step>[@角色]"
                             "（挂哪一步由请求说，这里不默认某一步）" % spec)
        step = int(param.strip())
        slot_spec = SL.SlotSpec(
            key="%s.%d" % (SL.LoRAGroupSlot.kind, step), kind=SL.LoRAGroupSlot.kind,
            attach={"role": role}, effect="forward", applies_at="both",
            visible=[], metric={"estimator": "atlas_runtime.slots.LoRAGroupSlot",
                                "quantity": "||ΔW x||/||W x||"},
            params={"ckpt": _lora_ckpt_location(loaded, step, spec), "step": step,
                    "group": role, "device": device},
            note="协议 adapter 字段：lora[:step][@role]")
        _mount(slot_spec, lambda sp: SL.LoRAGroupSlot(sp))
        return
    # peft:<adapter目录>[@角色] —— 外部 PEFT 适配器目录（如 LlamaFactory saves/*）。
    # 这是生态事实标准；挂载即挂上，不 merge（权重是否烘焙由调用方另说），
    # 挂载事实写进 meta.slots，可被后续读数引用。
    if kind == "peft":
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺路径：写 peft:<adapter目录>[@角色]" % spec)
        import os as _os
        path = param.strip()
        if not _os.path.isdir(path):
            raise ValueError("peft 适配器目录不存在：%r" % path)
        from peft import PeftModel
        loaded.model = PeftModel.from_pretrained(loaded.model, path)
        loaded.model.eval()
        loaded.meta.setdefault("slots", {})["peft"] = {"path": path, "role": role or "all"}
        return
    # 协议里量化底座写作 quantized:<bits>（简写 quant:<bits>）；
    # 槽层对它的声明是 QuantizedBaseSlot.kind，slot_spec 用那个名字。
    if kind in ("quantized", "quant"):
        if not has_param or not param.strip():
            raise ValueError("adapter 字段 %r 缺位宽：写 quantized:<bits>（这里不默认某个位宽）" % spec)
        bits = int(param.strip())
        if bits != 4:
            # 运行时的量化底座槽只实现了 4bit NF4（atlas_runtime.quant）；
            # 别的位宽它会**默默按 4bit 做** ⇒ 这里直接说清楚，不让请求假装生效。
            raise ValueError(
                "量化底座只实现了 4bit NF4（收到 %d bit）；要别的位宽得先改 atlas_runtime.quant" % bits
            )
        from atlas_runtime import quant as AQ
        slot_spec = SL.SlotSpec(
            key="%s.%d" % (SL.QuantizedBaseSlot.kind, bits), kind=SL.QuantizedBaseSlot.kind,
            attach={"role": "all"}, effect="forward", applies_at="both",
            visible=[], metric={"estimator": "atlas_runtime.slots.QuantizedBaseSlot",
                                "quantity": "weight relative error"},
            params={"bits": bits, "device": device,
                    "block": AQ.DEFAULT_BLOCK,
                    "double_quant": AQ.DEFAULT_DOUBLE_QUANT,
                    "skip_roles": list(AQ.DEFAULT_SKIP_ROLES)},
            note="协议 adapter 字段：quantized:<bits>")
        _mount(slot_spec, lambda sp: SL.QuantizedBaseSlot(sp))
        return
    raise ValueError(
        "认不出挂载物 %r（kind=%r）；协议支持的写法：lora[:step][@role]、quantized:<bits>，"
        "对应槽层声明的 kind %s" % (spec, kind, ", ".join(
            sorted({SL.LoRAGroupSlot.kind, SL.QuantizedBaseSlot.kind}))))


# ---------------------------------------------------------------------------
# 声明层的 numpy 补丁（不改 atlas_runtime 的文件）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        prog="atlas_worker",
        description="atlas 引擎的 Python worker（PROTOCOL §1：stdin 进 NDJSON 请求，stdout 出 NDJSON 响应）")
    ap.add_argument("--rows", default=os.environ.get("ATLAS_ROWS", ""),
                    help="行集 jsonl（协议请求里的 rows 只是行 id，行本身在这里）")
    ap.add_argument("--rowset", default=os.environ.get("ATLAS_ROWSET", ""), help="行集名（写进 caliber）")
    ap.add_argument("--template", default=os.environ.get("ATLAS_TEMPLATE", ""), help="chat template 路径")
    ap.add_argument("--tokenizer", default=os.environ.get("ATLAS_TOKENIZER", ""), help="分词器路径")
    ap.add_argument("--n", type=int, default=int(os.environ.get("ATLAS_N", "32")),
                    help="请求里没给 rows 时，取行集前 N 行")
    ap.add_argument("--cut", type=int, default=int(os.environ.get("ATLAS_CUT", "256")),
                    help="每行正文取前多少 token")
    ap.add_argument("--device", default=os.environ.get("ATLAS_DEVICE", "auto"),
                    help="torch 设备：auto / cuda / cpu")
    ap.add_argument("--seg-names", default=os.environ.get("ATLAS_SEG_NAMES", ""),
                    help="段名（逗号分隔）；不给则用行里的 seg_names")
    ap.add_argument("--snapshot-id", default=os.environ.get("ATLAS_SNAPSHOT_ID", ""),
                    help="快照 id（写进 provenance）")
    ap.add_argument("--guard-pct", type=float, default=float(os.environ.get("ATLAS_GUARD_PCT", "92.0")),
                    help="显存守限（超过就跳过该行，不硬杀别人的进程）")
    ap.add_argument("--request", default="", help="单发一条请求后退出（不读 stdin）")
    return ap.parse_args(argv)


def _backend_rows(req: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """认出一条 backend 请求 ⇒ (单条结果行, 是否直发)。

    ``atlas.backend/1`` 的 exec 传输要求 stdout **只有一个 JSON 文档**，
    所以这条路径不套 NDJSON 的 stream 引用（见 `worker_op_backend`）。
    """
    from worker_op_backend import backend_response_line, is_backend_request

    if not is_backend_request(req):
        return [], False
    return [backend_response_line(req)], True


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    # Backend/plugin discovery and control requests run with the standard library.
    state: Dict[str, Any] = {"worker": None}

    def station() -> Worker:
        if state["worker"] is None:
            state["worker"] = Worker(args)
        return state["worker"]

    def emit_operation(req: Dict[str, Any]) -> None:
        def send(row: Dict[str, Any]) -> None:
            emit(adapt_stream_row(row, req))

        try:
            rows = station().handle(req, emit_observation=send)
        except ModuleNotFoundError as exc:
            raise MissingDependency(exc) from exc
        for row in rows:
            send(row)

    if args.request:
        try:
            req = json.loads(args.request)
        except Exception as exc:
            emit(error_line(exc, where="worker / --request", hint="--request 必须是一个 JSON 对象"))
            return 1
        try:
            require_supported_version(req)
            rows, direct = _backend_rows(req)
            if direct:
                emit(rows[0])
            else:
                emit_operation(req)
        except Exception as exc:
            emit(adapt_stream_row(error_line(
                exc, where=getattr(exc, "where", "") or where_of(req),
                hint=getattr(exc, "hint", "") or hint_of(req)), req))
            worker = state["worker"]
            return (worker.exit_code if worker else 0) or 1
        worker = state["worker"]
        return worker.exit_code if worker else 0

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception as exc:
            emit(error_line(exc, where="worker / request", hint="每行必须是一个 JSON 对象"))
            continue
        if not isinstance(req, dict):
            emit(error_line(ValueError("请求必须是 JSON 对象"), where="worker / request",
                            hint="PROTOCOL §1.1 的请求形状是 {op, probe, model, ...}"))
            continue
        if state["worker"] is not None:
            state["worker"].exit_code = 0
        code = 0
        try:
            require_supported_version(req)
            rows, direct = _backend_rows(req)
            if direct:
                # 外部后端请求：一条结果就是整条 stdout（PROTOCOL §5）。
                emit(rows[0])
                return code
            emit_operation(req)
        except Exception as exc:
            # 异常是数据，不是沉默：一条 error 行说清是什么、在哪、怎么修。
            emit(adapt_stream_row(error_line(
                exc, where=getattr(exc, "where", "") or where_of(req),
                hint=getattr(exc, "hint", "") or hint_of(req)), req))
        # op=command 的退出码是这条请求的结果；流式会话以最后一条为准。
        worker = state["worker"]
        code = (worker.exit_code if worker else 0) or code
    return code


# --------------------------------------------------------------------------- 错误定位（归各 op 模块）
def _op_hook(req: Dict[str, Any], hook: str) -> Optional[Any]:
    """请 op 自己的模块回答它的诊断（模块不认识就返回 None）。"""
    op = str(req.get("op") or "")
    if not op:
        return None
    try:
        module = load_op_module(op)
    except Exception:
        return None
    found = getattr(module, hook, None)
    return found if callable(found) else None


def where_of(req: Dict[str, Any]) -> str:
    """错误发生在哪儿：**由那条 op 自己说**，入口只给通用形状（PROTOCOL §1.2）。"""
    told = _op_hook(req, "where_of")
    if told is not None:
        return str(told(req))
    op = str(req.get("op") or "?")
    return "%s / %s" % (op, req.get("model") or "?")


def hint_of(req: Dict[str, Any]) -> str:
    """怎么修：**由那条 op 自己说**（协议字段在它自己的模块里，不在入口复制一遍）。"""
    told = _op_hook(req, "hint_of")
    if told is not None:
        return str(told(req))
    return "按 PROTOCOL §1.1 检查请求字段"


if __name__ == "__main__":
    sys.exit(main())
