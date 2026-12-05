"""模型 spec 的**唯一拆解处**（ATLAS.md §1.4「不得按名字判能力 / 前缀不得散在入口」）。

适配器自己声明 ``kinds``（它认哪些写法）与 ``name``；这里只做三件事：
剥声明过的前缀、剥等于适配器名的冒号头、或把裸位置交给适配器的
``claims_artifact`` 去**读工件本身**（不认后缀、不认文件名、不认家族名）。

没有第四种路径，也没有「认不出来就当默认」：返回 ``None`` 由注册表给出
结构化的「没有适配器认领」。
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Tuple


def split_scheme(spec: str) -> Tuple[str, str, str]:
    """spec 的**冒号头拆解**（唯一实现）：``"scheme:location"`` ⇒ ``(head, sep, rest)``。

    「spec 怎么拆」只有这一处实现：``claim()`` 用它判归属，适配器给拒绝理由时
    也调它——任何地方都不许自己再写一遍 ``partition(":")``（纪律规则
    ``spec_claim_has_one_implementation``：判据只允许落在这一个文件里）。
    """
    return str(spec).partition(":")


def claim(
    spec: str,
    kinds: Sequence[str],
    adapter_name: str,
    artifact_claim: Optional[Callable[[str], bool]] = None,
) -> Optional[Tuple[str, str]]:
    """这条 spec 是否归这个适配器？是 ⇒ ``(scheme, location)``，否则 ``None``。

    ``artifact_claim`` 为 ``None`` 时不做裸工件探测（用于「适配器已声明、
    但依赖导入失败」的记录：这时读工件会变成猜，不是准入判断）。
    """
    s = str(spec)
    for kind in kinds:
        if s.startswith(kind):
            return kind, s[len(kind):]
    head, sep, rest = split_scheme(s)
    if sep and head == adapter_name:
        return head + ":", rest
    if artifact_claim is not None and artifact_claim(s):
        return "", s
    return None
