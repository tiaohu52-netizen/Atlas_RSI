"""atlas_runtime.commands.train_lora -- **兼容别名**（训练循环已迁出：PY-3）

设计 §3.2 PY-3 规定 Atlas 的 Python 包内不执行训练。本模块原先的
``main()``（bf16/4bit 底座 + LoRA 的 AdamW 循环、梯度裁剪、早停回滚）
已整份迁到 **外部执行器** ``external/executors/train_lora.py``；
LoRA 因子导出在 ``external/executors/lora_artifact.py``。

这里只剩两件仍然合法的事：
  * 数据装载（真正住在 ``atlas_runtime.commands.corpus_inputs``）；
  * 给既有实验脚本（``scripts/*.py`` 里十几处 ``from
    atlas_runtime.commands.train_lora import build_batches``）保留原引用名，
    免得一次机制迁移顺手打断历史复现路径。

**本模块没有训练、没有入口、没有判决。**
命名残留（文件还叫 train_*）登记在
``work/ir_python_standard_20261101/retired/MANIFEST.md`` 的「遗留」一节。
"""
from __future__ import annotations

from atlas_runtime.commands.corpus_inputs import (   # noqa: F401
    build_batches,
    corpus_fingerprint,
    dump_json,
    load_chapters,
    pack_chunks,
    path_of,
    read_json,
)

#: 原 ``train_lora`` 里这份装载函数的旧名字（同一份逻辑，同一个口径）。
load_corpus = load_chapters
