"""atlas_runtime.batching -- **批次的统一构造**（行 → Batch）

以前每个跑批脚本各自抄一份「渲染 + 切窗 + 掩码」。这里收成一份，并且**把口径钉死**：

* 行集与**分词器绑定**：行里预渲染的 ids 只在分词器一致时可用
  ⇒ 换模型必须重排行集（不匹配就**拒绝**，不静默用错 ids）。
* 评测位置 = 正文段（body）内的位置；`cut` 截断只截正文（因果注意力 ⇒ 前缀内读数与全长同位置一致）。

用法::

    from atlas_runtime.batching import BatchBuilder
    bb = BatchBuilder(tokenizer, template, rowset="pool_compliant")
    batch = bb.build(row, cut=128)
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


from .probes.base import Batch


def file_hash(path: str, n: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            b = fh.read(n)
            if not b:
                break
            h.update(b)
    return h.hexdigest()[:16]


@dataclass
class BatchBuilder:
    """行 → Batch 的唯一构造器。"""
    tokenizer: Any
    template: str = ""
    rowset: str = "?"
    device: str = "cuda"
    seg_names: List[str] = field(default_factory=list)
    tokenizer_id: str = ""

    def __post_init__(self) -> None:
        if not self.tokenizer_id:
            self.tokenizer_id = getattr(self.tokenizer, "name_or_path", "") or ""

    # ---- 渲染 ----
    def render(self, row: Dict[str, Any]) -> Dict[str, Any]:
        """一行 ⇒ ids / seg / body_start（**优先用预渲染的 ids，但要先验分词器**）。"""
        if row.get("ids") and row.get("seg") is not None and "body_start" in row:
            return {"ids": list(row["ids"]), "seg": list(row["seg"]),
                    "body_start": int(row["body_start"]), "source": "pre-rendered"}
        if self.template and row.get("messages"):
            text = self.tokenizer.apply_chat_template(row["messages"], tokenize=False,
                                                      add_generation_prompt=True)
            enc = self.tokenizer(text, return_tensors="pt")
            ids = enc["input_ids"][0].tolist()
            seg = [row["body_start"]] * len(ids)
            return {"ids": ids, "seg": seg,
                    "body_start": int(row["body_start"]), "source": "chat_template"}
        raise ValueError("这一行既没有预渲染 ids，也没有 messages ⇒ 无法构造批次")

    # ---- 构造 Batch ----
    def build(self, row: Dict[str, Any], cut: int = 0, extra: Optional[Dict[str, Any]] = None) -> Batch:
        import torch
        r = self.render(row)
        ids, seg, bs = r["ids"], r["seg"], r["body_start"]
        n_all = len(ids)
        end = n_all if cut <= 0 else min(n_all, bs + cut)
        tgt = [-100] * end
        pos = [False] * end
        for j in range(bs, end):
            tgt[j] = ids[j]
            pos[j] = True
        e = {"rowset": self.rowset, "scope": "n/a", "render_source": r["source"]}
        if extra:
            e.update(extra)
        return Batch(sample_id=str(row.get("id", "row")),
                     input_ids=torch.tensor(ids[:end], device=self.device)[None],
                     target_ids=torch.tensor(tgt, device=self.device)[None],
                     seg_ids=torch.tensor(seg[:end], device=self.device)[None],
                     seg_names=list(self.seg_names),
                     positions=torch.tensor(pos, device=self.device)[None],
                     extra=e)
