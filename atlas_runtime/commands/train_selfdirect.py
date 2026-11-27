"""atlas_runtime.commands.train_selfdirect -- **兼容别名**（自导向训练已退役：PY-2/PY-3/PY-4）

原文件 1686 行 = 「自选训练目标 + 护栏 + 停机 + 训练循环」，同时踩中：
  * PY-2：目标选择与停机是**决策**（Python 产出动作/裁定）；
  * PY-3：包内把损失反传并步进优化器；
  * PY-4：消费 ``atlas_runtime.selfdirect`` 的表达式 DSL（已删除的第二门语言）。
整份原文已移到 ``work/ir_python_standard_20261101/retired/atlas_runtime/commands/
train_selfdirect.py``，理由与恢复条件写在 ``retired/MANIFEST.md``。

这里只保留被**非训练**模块引用的数据装载符号（真实现在
``atlas_runtime.commands.corpus_inputs``），并按原名给出该文件的历史口径：
``build_batches`` = **跨章不接**的章内整段 batch（不是 train_lora 的接尾巴流口径）。

**本模块没有训练、没有入口、没有判决、没有指标求值。**
"""
from __future__ import annotations

from atlas_runtime.commands.corpus_inputs import (   # noqa: F401
    build_chunks,
    build_batches_within_chapters as build_batches,
    corpus_fingerprint,
    dump_json,
    load_chapters,
    pack_chunks,
    path_of,
    read_json,
)
