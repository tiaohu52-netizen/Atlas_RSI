#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""build_ngram_table.py -- 从语料 token 建**真人 n-gram 候选表**（纯 CPU，零 GPU）

表是什么：上下文（最近 n 个 token）→ 真人写过的后继 token 及其次数。
它不是 tokenizer 词表，也不是人写的词条；它是**语料里真实发生过的局部搭配**。

口径（写进 meta，由上层带进 bundle 的 caliber）：
  * n：上下文长度（当前支持 1/2；键精确打包，无哈希碰撞）
  * scope：train = 全量表（含评测行自己那条）；generalization = 章节级 LOO
  * sources：语料来源文件

落盘：<out>.npz + <out>.meta.json，含内容摘要 sha256 ⇒ 同一份语料建出的表永远同一 digest。

**本模块是 IR 生产者**（设计 §3.1 / §3.2 PY-8）：把模型或已有产物转成 IR / 展示文档，位置在核心之外、与人类用户同级 —— 只能通过写 IR、调用 ``atlas`` 与 Atlas 交互；生产者自己不持有第二入口：不解析 argv、没有 argparse。
调用形态：``main(BuildNgramTableArgs(...)) -> int``。
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import List
import sys
import time

from atlas_runtime import paths as _paths      # 机器相关路径的唯一解析处

ROOT = str(_paths.project_root())
sys.path.insert(0, ROOT)

from atlas_runtime.ngram_table import (  # noqa: E402
    NgramTable, build_table_from_token_files)

SCRIPT = "atlas_runtime/commands/build_ngram_table.py"



@dataclass(frozen=True)
class BuildNgramTableArgs:
    """语料 token 文件 ⇒ 真人 n-gram 候选表（.npz + .meta.json，带内容摘要）。"""
    corpus: List[str]
    out: str
    n: int
    scope: str = "train"


def main(a: BuildNgramTableArgs) -> int:

    t0 = time.time()
    print("[table] 读语料：%s" % ", ".join(a.corpus), flush=True)
    table = build_table_from_token_files(a.corpus, n=a.n, scope=a.scope)
    print("[table] 建表完成 %.1fs：%d 行 / %d token / %d 键 / %d 对"
          % (time.time() - t0, table.meta["n_rows"], table.meta["n_tokens"],
             table.n_keys, table.n_pairs), flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    digest = table.save(a.out)
    print("[table] 落盘：%s.npz（%s）" % (a.out, digest), flush=True)
    print(json.dumps({k: v for k, v in table.meta.items() if k != "sources"},
                     ensure_ascii=False, indent=1), flush=True)
    return 0
