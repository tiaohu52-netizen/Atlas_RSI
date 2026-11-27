"""规定转述卡（prescribed narration card）：agent 填内容，Atlas 定合同。

三方分工里前端负责观察/分析/理解（桌面时间线与检视区渲染），外部 agent 负责
帮用户理解与决策——只许填本合同的字段，不许自造 HTML 或改样式；Atlas 负责
约束：证据摘要绑定、层级跟注、三态不折叠。

对应 `atlas_core::dynamics::NarrationReading`；emit 经事件流进入桌面时间线。
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from event_stream import publish  # noqa: E402

#: 证据摘要绑定：sha256:<64 位十六进制>，指向真实回执/制品/事件。
_DIGEST_RE = re.compile(r"^sha256:[0-9a-f]{64}$")

#: 状态取自证据本身；undetermined 与 needs_backend 是合法终态，不折叠。
STATUSES = ("certified", "proposed", "undetermined", "needs_backend",
            "observed", "refuted", "rejected")
#: 认证层级跟注：P3/P4 的卡片在桌面渲染时只作提议/对照，不作证书。
PRECISIONS = ("P0", "P1", "P2", "P3", "P4")


def build(subject: str, evidence_digest: str, precision: str, status: str,
          title: str, body: str, next_action: str | None = None,
          conditions: Dict[str, str] | None = None) -> Dict[str, Any]:
    """构造并校验一张规定转述卡；缺约束就 fail-closed，不猜。"""
    for name, value in (("subject", subject), ("title", title), ("body", body)):
        if not str(value or "").strip():
            raise ValueError("%s 不能为空" % name)
    if not _DIGEST_RE.match(evidence_digest or ""):
        raise ValueError("evidence_digest 必须是 sha256:<64 位十六进制>，绑定真实证据")
    if precision not in PRECISIONS:
        raise ValueError("precision 必须是 %s 之一" % (PRECISIONS,))
    if status not in STATUSES:
        raise ValueError("status 必须是 %s 之一" % (STATUSES,))
    if precision in ("P3", "P4") and status == "certified":
        raise ValueError("P3/P4 只能提议或对照，不能标记为 certified")
    card: Dict[str, Any] = {
        "subject": str(subject).strip(),
        "evidence_digest": evidence_digest,
        "precision": precision,
        "status": status,
        "title": str(title).strip(),
        "body": str(body).strip(),
    }
    normalized = {}
    for key, value in (conditions or {}).items():
        if not str(key or "").strip() or not str(value or "").strip():
            raise ValueError("conditions 的键和值都不能为空")
        normalized[str(key).strip()] = str(value).strip()
    if not normalized:
        raise ValueError("conditions 不能为空：至少写出对象、测量语言或运行条件")
    card["conditions"] = normalized
    if next_action is not None and str(next_action).strip():
        card["next"] = str(next_action).strip()
    return card


def narrate(card: Dict[str, Any], evidence: str | Path, *, atlas_bin: str | None = None,
            root: str | Path | None = None, timeout: float = 30.0) -> Dict[str, Any]:
    """让运行中的 Atlas 宿主核对证据字节并把卡片送入时间线。

    宿主是唯一能置 `verified` 的一方；本函数只负责调用 Agent 面命令。
    """
    binary = atlas_bin or os.environ.get("ATLAS_BIN") or "atlas"
    command = [binary, "agent", "narrate", "-", "--evidence", str(evidence), "--json"]
    if root is not None:
        command.extend(["--root", str(root)])
    result = subprocess.run(
        command,
        input=json.dumps(card, ensure_ascii=False),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or "atlas agent narrate 失败")
    return json.loads(result.stdout) if result.stdout.strip() else {}


def emit(stream_path: str | Path, card: Dict[str, Any]) -> None:
    """把规定转述卡经事件流发进桌面时间线（跨进程文件锁由 publish 承担）。"""
    publish(str(stream_path), {"narration": card})


def sha256_of_text(text: str) -> str:
    """文本证据的摘要绑定（与协议 little-endian 摘要口径一致的小工具）。"""
    import hashlib
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
