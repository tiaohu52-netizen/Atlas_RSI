#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Atlas 的 NDJSON Worker 入口。

请求中的 op 对应 worker_op_<op> 模块。带 quantity 的后端请求由声明的后端处理。
操作可以复用加载的模型、分块张量计算、调用原生公式，或直接处理已有观测。
读数与研究结果由各操作返回，执行记录随请求保存。stdout 只写协议响应，日志发往 stderr。"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# 入口引导：路径事实由 worker_paths 独占（worker 目录 / 运行时根 / sys.path）。
# worker_paths 与本入口同目录，但此刻 python/ 未必在 sys.path 里 -> 先临时放进去
# 把它 import 进来，随后撤掉，让 install_runtime_paths 按拆分前的同一口径装配。
# ---------------------------------------------------------------------------
import os
import sys

_ENTRY_DIR = os.path.dirname(os.path.abspath(__file__))
_ENTRY_DIR_ADDED = _ENTRY_DIR not in sys.path
if _ENTRY_DIR_ADDED:
    sys.path.insert(0, _ENTRY_DIR)

from worker_paths import install_runtime_paths  # noqa: E402

if _ENTRY_DIR_ADDED:
    sys.path.remove(_ENTRY_DIR)
install_runtime_paths()

import argparse
import importlib
import inspect
import json
from functools import cached_property
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from worker_inputs import arm_label, batch_sample_identity, cut_ids, event_status, finite_number, int_ids, intervention_arms, layer_index, load_measure_plan, measure_qty_meta, measure_rows_from_ids, optional_int, read_intervene_request_keys, reject_unsupported_primitives
from worker_protocol import MAX_ROW_ERRORS, OP_MODULE_PREFIX, adapt_stream_row, bundle_to_protocol, digest_json, emit, encode_value, error_line, load_op_module, now, operation_index, plain_bundle, schema_id, worker_ops, wire_value, worker_protocol_version
from worker_receipts import ExecutionCost, ir_reference, ir_root, sha256_of_file, with_done_status
from worker_model_cache import ModelCache
from atlas_runtime.device import resolve_device

from worker_paths import _HERE, _PARENT, _RUNTIME_ROOT
from worker_guard import ProtocolVersionError, require_supported_version, MissingDependency
from worker_probes import PROBE_GROUP_FILE, PROBE_PACKAGE, PROBE_KEY_ATTRIBUTE, PROBE_UNDECLARED_KEY, probe_group_table, _DeclaredProbeNames, PROBE_NAMES, discovered_probe_classes, _accepts_primitives, _call_op, _probe_extra, _condition_cache, self_index
from worker_compat import _batch_sample_identity, _arm_label, _bundle_to_protocol, _cut_ids, _encode_value, _event_status, _finite_number, _int_ids, _intervention_arms, _ir_reference, _layer_index, _load_measure_plan, _measure_qty_meta, _measure_rows_from_ids, _now, _operation_index, _optional_int, _plain_bundle, _reject_unsupported_primitives, _read_intervene_request_keys, _sha256_of_file, _ir_root, _execution_cost
import worker_session
from worker_adapters import _lora_ckpt_location, mount_adapter
from worker_dispatch import _backend_rows, _op_hook, where_of, hint_of

class Worker(worker_session.Worker):
    """入口层的 Worker：探针族装配回**本模块**的命名空间取名。

    外部按模块替换 build_registry / discovered_probe_classes 是既有接缝，
    而入口可以被多次装载（测试按路径装载同一份文件）⇒ 每个入口实例各有一份
    自己的命名空间，所以把它绑在本子类上，而不是绑在共享的 worker_session 上。
    """

    FACADE_NAMESPACE = globals()

# ---------------------------------------------------------------------------
# 声明层的 numpy 补丁（不改 atlas_runtime 的文件）
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# 主循环
# ---------------------------------------------------------------------------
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
            emit(adapt_stream_row(with_done_status(row), req))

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


if __name__ == "__main__":
    sys.exit(main())
