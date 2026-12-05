"""atlas_runtime.adapters -- 执行能力自述的**统一形状**。

适配器在 manifest 里自述「这次能不能进执行路径」：形状固定，读的人不必逐个
适配器读源码。

覆盖：
  E1 统一的三个键：status / surface / reason。
  E2 进不去必须自述原因（缺失不折叠）。
  E3 状态词只有 ready / not_ready。
  E4 登记在册的每个适配器模块都写这一块（接线）。
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import adapters                    # noqa: E402
from atlas_runtime import data_tables                # noqa: E402


def test_execution_declaration_has_one_shape():
    block = adapters.execution_declaration(adapters.EXECUTION_READY, surface=["forward"])
    assert tuple(block)[:3] == adapters.EXECUTION_KEYS
    assert block["status"] == "ready"
    assert block["surface"] == ["forward"]
    assert block["reason"] is None


def test_not_ready_must_state_the_reason():
    with pytest.raises(ValueError):
        adapters.execution_declaration(adapters.EXECUTION_NOT_READY, surface=["forward"])
    block = adapters.execution_declaration(adapters.EXECUTION_NOT_READY, surface=["forward"],
                                           reason="只暴露参数面")
    assert block["status"] == "not_ready"
    assert block["reason"] == "只暴露参数面"


def test_unknown_status_word_is_rejected():
    with pytest.raises(ValueError):
        adapters.execution_declaration("maybe")


def test_loaded_adapters_read_out_the_same_execution_shape():
    for spec in ("blackbox:deterministic", "stateful:counter", "specimen:micro", "synth:dense"):
        loaded = adapters.load(spec, seed=3)
        block = loaded.manifest.get("execution")
        assert isinstance(block, dict), spec
        assert set(adapters.EXECUTION_KEYS) <= set(block), spec
        assert block["status"] in (adapters.EXECUTION_READY, adapters.EXECUTION_NOT_READY), spec
        assert isinstance(block["surface"], list), spec
        if block["status"] == adapters.EXECUTION_NOT_READY:
            assert block["reason"], spec


def test_every_registered_adapter_declares_the_execution_block():
    rows = data_tables.entries("adapter_detection", "adapters")
    assert rows
    folder = os.path.dirname(os.path.abspath(adapters.__file__))
    for row in rows:
        module = str(row["module"])
        with open(os.path.join(folder, module + ".py"), encoding="utf-8") as handle:
            source = handle.read()
        assert "execution_declaration(" in source, module
