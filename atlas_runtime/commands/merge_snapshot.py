#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""merge_snapshot.py -- 把"声明"和"剖面"合成一个快照目录。

为什么要有它：声明可以来自**权重文件**（GGUF/safetensors 自己声明自己），
剖面来自**跑批**（模型自己算出来的量）。两者合成一个目录后，
服务端 `/api/scene?snapshot=<id>` 一次就能给出"结构 + 场"。

**本模块不是第二进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。
这是**执行类**命令的函数形态（typed 入参 + 可调用函数）：命令行表面属于唯一的 ``atlas`` 二进制，落地形态是 worker op（``atlas`` ⇒ ``python/atlas_worker.py``）；待迁 op 清单见 ``work/ir_python_standard_20261101/retired/MANIFEST.md``。
调用形态：``main(MergeSnapshotArgs(...)) -> int``（int 是退出码语义：0 成功 / 非 0 明确失败）。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Optional, List
import shutil
import sys

# 仓库根由这个文件自己的位置决定（不在源码里写死某台机器的绝对路径）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from atlas_runtime.contract import Snapshot  # noqa: E402



@dataclass(frozen=True)
class MergeSnapshotArgs:
    """声明 + 若干剖面目录 ⇒ 一个快照目录。"""
    out: str
    decl: str = ""
    srcs: Optional[List[str]] = None


def main(a: MergeSnapshotArgs) -> int:
    """声明 + 若干剖面目录 ⇒ 一个快照目录（合并层不改写溯源）。"""
    merged_from = [] if a.srcs is None else list(a.srcs)
    os.makedirs(a.out, exist_ok=True)
    snap = Snapshot(a.out, snapshot_id=os.path.basename(a.out.rstrip("/")))
    total = 0
    srcs = list(merged_from)
    source_model = {}          # 每个来源快照**自己声明的** model 段（这里不替它判定）
    # 目标目录里已有的 bundle 也带上（⇒ 可以往一个现成快照里再并一次）
    if os.path.exists(os.path.join(a.out, "manifest.json")):
        try:
            old = Snapshot.load(a.out)
            print("[merge] 目标已有 %d 个 bundle，一并保留" % len(old.bundles))
            srcs.insert(0, a.out)
        except Exception as e:
            print("[merge] 目标旧快照读不了（忽略）：%s" % e)
    for src in srcs:
        s = Snapshot.load(src)
        source_model[os.path.basename(src.rstrip("/"))] = s.model
        for k, b in s.bundles.items():
            src_id = b.provenance.snapshot_id or s.snapshot_id
            snap.put(b)
            # 溯源不许被合并动作改写：保留原来的 snapshot_id，另记 merged_into
            b.provenance.snapshot_id = src_id
            b.meta = dict(b.meta or {})
            b.meta["merged_into"] = snap.snapshot_id
            b.meta["merged_from_snapshot"] = s.snapshot_id
            total += 1
        print("[merge] %-44s → %d 个 bundle" % (os.path.basename(src.rstrip("/")), len(s.bundles)))
    snap.model = {"name": os.path.basename(a.out.rstrip("/")),
                   "merged_from": [os.path.basename(x.rstrip("/")) for x in merged_from],
                   # 合并这一层不判定「这是哪一族、是真模型还是夹具」——那是产出这些
                   # bundle 的那一次运行声明的事，这里原样带过来。
                   "source_model": source_model}
    man = snap.save()
    if a.decl:
        shutil.copyfile(a.decl, os.path.join(a.out, "declaration.json"))
        with open(a.decl, "r", encoding="utf-8") as fh:
            d = json.load(fh)
        snap.model["name"] = d.get("name") or snap.model["name"]
        snap.model["n_layers"] = d.get("n_layers")
        snap.model["n_params"] = (d.get("capabilities") or {}).get("n_params")
        with open(man, "w", encoding="utf-8") as fh:
            json.dump({"schema": snap.SCHEMA, "snapshot_id": snap.snapshot_id,
                       "created": snap.created, "model": snap.model,
                       "n_bundles": len(snap.bundles),
                       "bundles": sorted(snap.bundles.keys())}, fh, ensure_ascii=False, indent=1)
        print("[merge] 声明：%s（%d 层）" % (a.decl, d.get("n_layers")))
    print("[merge] 共 %d 个 bundle ⇒ %s" % (total, man))
    print("[merge] bundle: %s" % ", ".join(sorted(snap.bundles.keys())))
    return 0
