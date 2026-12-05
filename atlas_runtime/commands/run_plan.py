#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""run_plan.py -- **零探针观测**：声明 v3 ⇒ 观测计划 ⇒ 通用执行器取量 ⇒ 出数

这条链就是「模型自己声明自己、自己剖开自己」的实现：

  1. 载模型 ⇒ ``declare()`` 拿到 v2 manifest（角色表）
  2. manifest ⇒ **声明 v3**（内部通路 + 可观测量；``decl_v3.to_v3``）
  3. 声明 v3 ⇒ **观测计划**（``atlas selfmeasure plan``；纯函数、可复算）
  4. 计划 ⇒ **通用执行器**（``measure.run_plan``：按 computes 取量）
  5. 每条读数一个 bundle（带口径：估计器 / 行集 / n / 聚合 / scope）

**探针代码不随模型变**：这一整条里没有一个家族专属的探针文件。
新家族进来只要能被 declare() 出角色表，就能出数。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。
这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op（``atlas`` ⇒ ``python/atlas_worker.py``）。
调用形态：``main(RunPlanArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败）。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


from atlas_runtime import paths as _paths      # 机器相关路径的唯一解析处

ROOT = str(_paths.project_root())
sys.path.insert(0, ROOT)

from atlas_runtime import adapters as AD                              # noqa: E402
from atlas_runtime import decl_v3                                    # noqa: E402
from atlas_runtime import measure                                    # noqa: E402
from atlas_runtime.contract import (Axis, Bundle, Caliber,            # noqa: E402
                                    Provenance, Snapshot)
from atlas_runtime.declaration import declare                        # noqa: E402
from ..contract.generated import artifact_id
from ..device import resolve_device

SCRIPT = "atlas_runtime/commands/run_plan.py"


def _reading_unit(name: str) -> Optional[str]:
    """读数名 ⇒ 单位标签（与 python/worker_op_measure.py 的 reading_unit 同一组标签：
    logits / activations 是数本身，target 是词表下标）。查不到 = 没有声明，不猜。"""
    units = {"logits": "scalar", "activations": "scalar", "target": "index"}
    return units.get(str(name))


# --------------------------------------------------------------------- 载模型
def load_model(spec: str, device=None):
    """载模型：**spec 归谁由注册表判定**，装载方式由认领它的适配器说（这里不认前缀）。

    返回 ``(model, tok, meta)``：
      * 模型由 `res.adapter.load(..., **res.adapter.load_kwargs(device))` 装载
        HF 检查点的默认精度来自其存储张量。
      * tokenizer 只在适配器给出的行来源里写了 tokenizer 位置时才有，否则 ``None``
        （``make_inputs`` 会明确报「没有行集也没有 tokenizer」，不静默换路）；
      * meta 带解析出处（spec/adapter/location），供 provenance 用。
    """
    device = resolve_device(device)
    res = AD.adapter_for(spec).require()
    adapter = res.adapter
    loaded = adapter.load(res.spec, device=device, **adapter.load_kwargs(device))
    tok = None
    src = loaded.row_source
    if src is not None and src.tokenizer_path:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(src.tokenizer_path)
    return loaded.model, tok, {"spec": res.spec, "adapter": adapter.name,
                               "location": res.location, "path": res.location, "row_source": src}


# --------------------------------------------------------------------- 出计划
def make_plan(declaration_path: str) -> Dict[str, Any]:
    """调 Rust 的 atlas selfmeasure plan 出观测计划（Rust 是这条链的单一作者）。

    声明以**文件**交给 --declaration（selfmeasure plan 的入参是文件路径）。
    """
    proc = subprocess.run([_paths.native_executable(), "selfmeasure", "plan",
                           "--declaration", declaration_path],
                          capture_output=True, encoding="utf8", check=False)
    if proc.returncode != 0:
        raise RuntimeError("atlas selfmeasure plan 失败：%s" % proc.stderr[:400])
    return json.loads(proc.stdout)


# --------------------------------------------------------------------- 输入
def make_inputs(tok, source, n_rows: int, cut: int, input_ids=None, text=None):
    if n_rows <= 0 or cut < 0:
        raise ValueError("n must be positive and cut nonnegative")
    if input_ids is not None and text is not None:
        raise ValueError("select input_ids or text for this observation")
    if input_ids is not None:
        ids_list, rowset = input_ids[:n_rows], "request.input_ids"
    elif text is not None:
        if tok is None:
            raise ValueError("text needs a tokenizer; input_ids can be used directly")
        ids_list, rowset = [tok(text)["input_ids"]], "request.text"
    elif source is not None and source.rows_path:
        ids_list = [row["ids"] for row in source.rows(n_rows)]
        rowset = source.rowset
    else:
        raise ValueError("provide input_ids, text, or an adapter row source")
    if not ids_list or any(not row or any(type(i) is not int or i < 0 for i in row) for row in ids_list):
        raise ValueError("expected nonempty rows of nonnegative token IDs")
    return [row[:cut] if cut else row for row in ids_list], rowset


# --------------------------------------------------------------------- 主流程

@dataclass(frozen=True)
class RunPlanArgs:
    """零探针观测：声明 v3 ⇒ 观测计划 ⇒ 通用执行器 ⇒ 出数。"""
    model: str
    out: str
    n: int
    cut: int
    device: str
    input_ids: Optional[List[List[int]]] = None
    text: Optional[str] = None


def main(a: RunPlanArgs) -> int:

    import numpy as np
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    import torch

    device = resolve_device(a.device)
    model, tok, info = load_model(a.model, device=device)
    print("[load] %s 用时 %.1fs" % (a.model, time.time() - t0), flush=True)

    # ---- 1) v2 manifest → 声明 v3 ----
    manifest = declare(model, name=os.path.basename(str(info.get("path") or a.model)))
    declaration = decl_v3.to_v3(manifest, model_spec=a.model)
    with open(os.path.join(a.out, "declaration_v3.json"), "w", encoding="utf-8") as fh:
        json.dump(declaration, fh, ensure_ascii=False, indent=1)
    print("[decl] %s" % json.dumps(decl_v3.summarize(declaration), ensure_ascii=False), flush=True)

    # ---- 2) 声明 → 观测计划（Rust）----
    plan = make_plan(os.path.join(a.out, "declaration_v3.json"))
    with open(os.path.join(a.out, "plan.json"), "w", encoding="utf-8") as fh:
        json.dump(plan, fh, ensure_ascii=False, indent=1)
    print("[plan] %d 项（可执行 %d）" % (plan["n_items"], plan["n_ready"]), flush=True)

    # ---- 3) 输入 ----
    ids_list, rowset = make_inputs(tok, info["row_source"], a.n, a.cut, a.input_ids, a.text)
    print("[rows] %d 行（行集 %s）" % (len(ids_list), rowset), flush=True)

    # ---- 4) 通用执行器取量（按通路分组，不把不同层平均掉）----
    values: Dict[str, Dict[str, List[float]]] = {}
    missing: List[Dict[str, Any]] = []
    items = plan.get("items") or []
    for row_ids in ids_list:
        ids_t = torch.tensor([row_ids], device=device)
        vals, miss = measure.run_plan(model, ids_t, items)
        for qty, per_path in vals.items():
            for pid, v in per_path.items():
                values.setdefault(qty, {}).setdefault(pid, []).append(v)
        missing.extend(miss)
    print("[measure] 出数 %d 个量（%d 条通路读数），缺失 %d 项"
          % (len(values), sum(len(v) for v in values.values()), len(missing)), flush=True)

    # ---- 5) 出 bundle（带口径）----
    cal = Caliber(estimator="atlas_runtime.measure", rowset=rowset, n=len(ids_list),
                  aggregation="mean_over_rows", scope="n/a",
                  extra={"plan": artifact_id("plan", 1), "model": a.model,
                         "declaration": declaration.get("schema"),
                         "cut_tokens": a.cut,
                         "note": "零探针：声明 v3 ⇒ 观测计划 ⇒ 通用执行器"})
    snap = Snapshot(a.out, snapshot_id="plan",
                    model={"name": str(info.get("path") or a.model), "arm": "plan",
                           "model_kind": "probe"})
    prov = Provenance(artifact=a.out, script=SCRIPT,
                      model_hash=manifest.get("weight_hash", ""), snapshot_id="plan")

    estimator_by_qty = {o.get("quantity"): o.get("estimator", "")
                        for o in declaration.get("observables") or []}
    role_of = {p.get("id"): p.get("role", "?")
               for p in declaration.get("pathways") or []}

    # 每条读数**原样出 bundle**：measure.run_plan 交的是
    # {quantity: {pathway: {"readings": {名: 数组}}}}。把读数名或行混成一个均值
    # 就是把 L2 折叠回 Python（PY-1），也正是这里以前 float(v) 想干的事。
    for qty, per_path in sorted(values.items()):
        for pid, readings_per_row in sorted(per_path.items()):
            role = role_of.get(pid, "?")
            n_rows = len(readings_per_row)
            for row_index, result in enumerate(readings_per_row):
                if not isinstance(result, dict):
                    missing.append({"quantity": qty, "path": pid,
                                    "reason": "读数结果不是 dict（实际是 %s）"
                                              % type(result).__name__})
                    continue
                readings = result.get("readings")
                if not isinstance(readings, dict) or not readings:
                    missing.append({"quantity": qty, "path": pid,
                                    "reason": "读数结果没有 readings（实际是 %s）"
                                              % type(readings).__name__})
                    continue
                row_suffix = "" if n_rows == 1 else "@r%d" % row_index
                for name, raw in sorted(readings.items()):
                    arr = np.asarray(raw)
                    if arr.size == 0:
                        missing.append({"quantity": qty, "path": pid,
                                        "reason": "读数 %s 是空数组" % name})
                        continue
                    unit = _reading_unit(name)
                    if unit is None:
                        missing.append({"quantity": qty, "path": pid,
                                        "reason": "读数 %s 没有声明的单位标签" % name})
                        continue
                    axes: Dict[str, Axis] = {}
                    if arr.ndim == 0:
                        kind = "scalar"
                    elif arr.ndim == 1:
                        kind = "vector"
                        axes["position"] = Axis("position",
                                                list(range(int(arr.shape[0]))))
                    elif arr.ndim == 2:
                        kind = "matrix"
                        axes["position"] = Axis("position",
                                                list(range(int(arr.shape[0]))))
                        axes["feature"] = Axis("feature",
                                               list(range(int(arr.shape[-1]))))
                    else:
                        missing.append({"quantity": qty, "path": pid,
                                        "reason": "读数 %s 的维度是 %d，没有可声明的轴"
                                                  % (name, int(arr.ndim))})
                        continue
                    c = Caliber(estimator=estimator_by_qty.get(qty) or cal.estimator,
                                rowset=cal.rowset,
                                n=int(arr.shape[0]) if arr.ndim else 1,
                                aggregation="none", scope=cal.scope,
                                extra=dict(cal.extra, pathway=pid, reading=name,
                                           row_index=row_index, level="l1",
                                           source_dtype=str(arr.dtype)))
                    snap.put(Bundle(
                        key="measure.%s.%s@%s%s" % (qty, name, pid, row_suffix),
                        value=arr, kind=kind, unit=unit, axes=axes, caliber=c,
                        provenance=prov,
                        meta={"meaning": "通路 %s 的 L1 读数 %s（角色 %s，第 %d 行）"
                                         % (pid, name, role, row_index),
                              "primary_axis": "position" if arr.ndim else "",
                              "pathway": pid, "role": role, "reading": name,
                              "row_index": row_index, "n_rows": n_rows,
                              "ir_formula": str(result.get("ir_formula") or ""),
                              "ir_inputs": str(result.get("ir_inputs") or ""),
                              "needs_formula": str(result.get("needs_formula") or "")}))
    with open(os.path.join(a.out, "missing.json"), "w", encoding="utf-8") as fh:
        json.dump(missing, fh, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "run_meta.json"), "w", encoding="utf-8") as fh:
        json.dump({"model": a.model, "rowset": rowset, "n_rows": len(ids_list),
                   "cut_tokens": a.cut, "device": device,
                   "n_plan_items": plan["n_items"],
                   "n_ready": plan["n_ready"],
                   "n_measured": len(values), "n_missing": len(missing),
                   "elapsed_sec": time.time() - t0, "script": SCRIPT},
                  fh, ensure_ascii=False, indent=1)
    snap.save()
    print("[done] %d 个 bundle，用时 %.1fs" % (len(snap.bundles), time.time() - t0), flush=True)
    for k in sorted(snap.bundles):
        b = snap.bundles[k]
        print("  %-56s %-7s %s %s"
              % (k, b.kind, list(np.asarray(b.value).shape), b.unit), flush=True)
    if missing:
        print("[missing] %d 项（取不到就说取不到）" % len(missing), flush=True)
        for m in missing[:8]:
            print("  %s ← %s" % (m.get("quantity"), m.get("reason")), flush=True)
    return 0
