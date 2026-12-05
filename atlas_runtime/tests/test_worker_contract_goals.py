"""worker 契约的目标短语必须齐备：操作要能被「按目标检索」。

目录（`atlas catalog`）用 `operation_goals` 拼操作描述；目标为空时，外部模型
只能靠操作名猜这个操作能干什么。每个已注册 worker 操作都必须声明自己的
`operation_goals`，且每条都是非空字符串。
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))


def _declared_operations():
    from worker_protocol import load_op_module, worker_ops

    return [(op, load_op_module(op)) for op in worker_ops()]


def _missing_goal_operations():
    missing = []
    for op, module in _declared_operations():
        goals = getattr(module, "operation_goals", None)
        if not goals:
            missing.append(op)
    return missing


def test_every_registered_worker_operation_declares_non_empty_goals():
    missing = _missing_goal_operations()
    assert not missing, (
        "%d 个 worker 操作没有声明 operation_goals，目录里因此没有描述：%s"
        % (len(missing), ", ".join(missing))
    )


def test_declared_worker_goals_are_non_empty_strings():
    for op, module in _declared_operations():
        goals = getattr(module, "operation_goals", None) or []
        for goal in goals:
            assert isinstance(goal, str), "%s 的 operation_goals 里有非字符串项" % op
            assert goal.strip(), "%s 的 operation_goals 里有空目标短语" % op


def test_declared_worker_ports_use_registered_schema_ids():
    """端口声明的 schema id 必须是仓库里真实登记的契约 id（或是 JSON 兜底）。"""
    from atlas_runtime.contract.generated.schema_ids import SCHEMA_IDS

    known = set(SCHEMA_IDS.values()) | {"application/json"}
    for op, module in _declared_operations():
        ports = getattr(module, "operation_ports", None) or {}
        entries = dict(ports.get("inputs") or {})
        output = ports.get("output")
        if output is not None:
            entries["output"] = output
        for name, spec in entries.items():
            schema = spec.get("schema") if isinstance(spec, dict) else spec
            assert isinstance(schema, str) and schema.strip(), (
                "%s 的端口 %s 没有声明 schema" % (op, name)
            )
            assert schema in known, (
                "%s 的端口 %s 使用了未注册的契约 id：%s" % (op, name, schema)
            )
