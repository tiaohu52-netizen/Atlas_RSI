"""Hash the model weights associated with a token-level observation declaration."""
from __future__ import annotations

import hashlib
from typing import Optional


def declaration_weight_hash(model: "torch.nn.Module",
                            cast_dtype: Optional["torch.dtype"] = None) -> str:
    """复刻 ``atlas_runtime.declaration.declare`` 的 weight_hash 口径。

    ``declare`` 对每个参数（≤401 个）哈希：参数名 + shape + 前 8 个 float32 值。
    该哈希**依赖 dtype**：Track A/C 在 cuda 上用 bfloat16 加载，故其
    ``weight_hash`` 是 bf16 口径。函数默认直接哈希当前模型（本轨 float32），
    传 ``cast_dtype=torch.bfloat16`` 可复算其他轨道报出的共同指纹。
    """
    import numpy as np
    h = hashlib.sha256()
    cnt = 0
    for _mname, m in model.named_modules():
        for pn, p in m.named_parameters(recurse=False):
            h.update(pn.encode("utf-8"))
            h.update(str(tuple(p.shape)).encode("utf-8"))
            vals = p.detach().float().reshape(-1)[:8]
            if cast_dtype is not None:
                vals = vals.to(cast_dtype).float()
            h.update(np.asarray(vals.cpu()).tobytes())
            cnt += 1
            if cnt > 400:
                break
        if cnt > 400:
            break
    return h.hexdigest()[:16]
