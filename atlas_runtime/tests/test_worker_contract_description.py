"""worker 契约的一句话说明与反例边界必须齐备。

`operation_description` 是一句人话（目录描述优先用它，没有就退回 goals 短语），
`operation_when_not` 是反例边界：这个操作什么时候**不该**用。

W3b 之后，**每个**已注册 worker 操作都必须成对声明这两个属性。还没声明的
操作只能出现在 `PENDING` 里，并且必须写清「为什么还没写」与「谁负责写」；
一旦补上，`PENDING` 里还留着它就算漂移，测试会失败。
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

#: 还没补语义的操作 → (为什么还没补, 负责的批次)。补上之后必须从这里删掉。
#: W3b 三组补齐后这里必须保持为空：每个已注册操作都成对声明了语义；
#: 任何新操作若不声明，由 test_every_registered_worker_operation_declares_its_contract 直接判红。
PENDING: dict[str, tuple[str, str]] = {}


def _declared_operations():
    from worker_protocol import load_op_module, worker_ops

    return [(op, load_op_module(op)) for op in worker_ops()]


def _contract(module):
    return (
        getattr(module, "operation_description", None),
        getattr(module, "operation_when_not", None),
    )


def _missing_contract_operations():
    missing = []
    for op, module in _declared_operations():
        description, when_not = _contract(module)
        if not (isinstance(description, str) and description.strip()):
            missing.append(op)
        elif not (isinstance(when_not, str) and when_not.strip()):
            missing.append(op)
    return missing


def test_every_registered_worker_operation_declares_its_contract():
    missing = sorted(_missing_contract_operations())
    assert not missing, (
        "%d 个 worker 操作没有成对声明 operation_description / operation_when_not，"
        "目录里因此只能靠操作名猜：%s" % (len(missing), ", ".join(missing))
    )


def test_pending_entries_are_still_pending():
    """PENDING 里的操作一旦补上语义就必须从这里删掉，否则是漂移。"""
    still_missing = set(_missing_contract_operations())
    drifted = sorted(op for op in PENDING if op not in still_missing)
    assert not drifted, (
        "这些操作已经补上语义，请从 PENDING 移除：%s" % ", ".join(drifted)
    )


def test_pending_reasons_are_documented():
    for op, entry in PENDING.items():
        assert isinstance(entry, tuple) and len(entry) == 2, op
        why, owner = entry
        assert isinstance(why, str) and why.strip(), op
        assert isinstance(owner, str) and owner.strip(), op


def test_a_half_declared_contract_is_not_allowed():
    for op, module in _declared_operations():
        description, when_not = _contract(module)
        assert (description is None) == (when_not is None), op


def test_the_description_is_not_a_copy_of_the_goal_phrases():
    for op, module in _declared_operations():
        if op in PENDING:
            continue
        description, _ = _contract(module)
        goals = getattr(module, "operation_goals", None) or []
        assert description not in goals, op
