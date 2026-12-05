#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_adapter_registry_states.py -- 适配器注册表的**三种判定状态**

背景（本次实测复现的缺陷）：`_ensure()` 对 gguf / hf_generic / synth /
ternary_gguf 四个可选适配器 `except ImportError: continue`。本机 torch 缺
`libgalaxyhip.so.5` 时，`synth:` / `gguf:` 等前缀整批从注册表消失，于是
`adapter_for("synth:dense")` 返回 `no_adapter`——**把环境故障伪装成"没人认领
这条 spec"**，正是 Atlas 禁止的静默降级形态。

这里钉住三态互不混淆：

  ``resolved``     有适配器认领且依赖可用；
  ``no_adapter``   **没有任何适配器声明**这种 spec；
  ``unavailable``  有适配器声明了它，但依赖导入失败（模块名 / 异常类型 / 原话都在）。

**不 import torch**：不可用状态通过注入 `registry._import_adapter_class`（可选适配器
唯一的导入接缝）制造，与真实故障走同一条路径；依赖好坏由本机环境决定的分支用
`pytest.skip` 显式说明，不假装通过。
"""
from __future__ import annotations

import pytest

from atlas_runtime import adapters
from atlas_runtime.adapters import registry
from atlas_runtime.adapters.base import ModelAdapter

#: 注入用的失败信息：照真实故障的样子写（本机 torch 缺 DTK 共享库）
BROKEN_DEP = "libgalaxyhip.so.5: cannot open shared object file: No such file or directory"


def _broken_import(module_name, class_name):
    """模拟「依赖损坏」：所有可选适配器一律导入失败（与真实 ImportError 同类）。"""
    raise ImportError(BROKEN_DEP)


class _InjectedSynthAdapter(ModelAdapter):
    """零依赖的 synth 替身：只用来验证认领关系，不装载任何东西。"""

    name = "synth"
    kinds = ("synth:",)
    summary = "注入的 synth 替身（零依赖，仅供注册表测试）"

    def load(self, spec, device="cpu", **kw):
        raise AssertionError("本测试只查认领关系，不装载模型")


def _import_with_injected_synth(module_name, class_name):
    """synth 模块"装好了"，其余可选适配器照旧导入失败。"""
    if module_name == "synth":
        return _InjectedSynthAdapter
    raise ImportError(BROKEN_DEP)


@pytest.fixture
def fresh_registry():
    """每次测试都从干净的注册表开始（结束后再 `_ensure()` 回真实环境）。"""
    registry.reset()
    try:
        yield registry
    finally:
        registry.reset()


# --------------------------------------------------------------------- resolved
def test_declared_spec_resolves_when_dependency_is_present():
    """依赖完好时 `synth:dense` 必须 resolved（跑 pytest 前先 source tools/env_dtk_libpath.sh）。

    依赖坏时它是 unavailable（见下面的注入测试）——**两种都不是 no_adapter**。
    """
    if any(record.module == "synth" for record in adapters.unavailable()):
        pytest.skip("本机 synth 适配器依赖导入失败（环境故障，不是注册表问题）：%s"
                    % next(r.error for r in adapters.unavailable() if r.module == "synth"))
    res = adapters.adapter_for("synth:dense")
    assert res.status == adapters.RESOLVED
    assert res.resolved is True
    assert res.adapter.name == "synth"
    assert (res.scheme, res.location) == ("synth:", "dense")
    assert res.require().adapter.name == "synth"
    assert res.unavailable is False


def test_injected_working_adapter_resolves_spec(fresh_registry, monkeypatch):
    """走同一条导入接缝注入一个可用适配器 ⇒ resolved，且认领条件来自它自己的声明。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _import_with_injected_synth)
    res = adapters.adapter_for("synth:dense")
    assert res.status == adapters.RESOLVED
    assert res.adapter.name == "synth"
    assert (res.scheme, res.location) == ("synth:", "dense")
    row = next(r for r in adapters.available() if r["name"] == "synth")
    assert row["status"] == "ready"
    assert row["extensions"]["adapter"]["kinds"] == ["synth:"]


# --------------------------------------------------------------------- no_adapter
def test_unknown_spec_is_no_adapter():
    """谁也不认识的 spec ⇒ no_adapter（结构化结果，不是异常）。"""
    res = adapters.adapter_for("nonsense:zzz")
    assert res.status == adapters.NO_ADAPTER
    assert res.unavailable is False
    assert res.adapter is None
    assert res.location == ""
    assert res.claims, "no_adapter 必须列出查过的适配器与认领条件"
    assert "nonsense:zzz" in res.reason
    with pytest.raises(adapters.NoAdapterClaims) as err:
        res.require()
    assert not isinstance(err.value, adapters.AdapterUnavailable), \
        "没人认领不得被报成环境故障"
    # W10：业务状态不再用 KeyError 表达（是 Atlas 自己的类型）。
    with pytest.raises(adapters.NoAdapterClaims):
        adapters.resolve("nonsense:zzz")


def test_no_adapter_reason_names_adapters_that_could_not_check_bare_artifacts(fresh_registry,
                                                                            monkeypatch):
    """裸位置判 no_adapter 时，必须说清哪些适配器因依赖坏了**没能查**裸工件。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    res = adapters.adapter_for("/tmp/definitely-not-a-model-artifact")
    assert res.status == adapters.NO_ADAPTER
    assert "gguf" in res.reason and "hf" in res.reason
    assert "没能查裸工件" in res.reason


# --------------------------------------------------------------------- unavailable
def test_declared_spec_is_never_reported_as_no_adapter():
    """**核心不变量**：适配器声明过的 spec，永远不许回来成 no_adapter。

    依赖好在 resolved、依赖坏在 unavailable；两种结局都不是"没人认领"。
    """
    for spec in ("synth:dense", "gguf:/tmp/model.gguf", "hfcfg:llama",
                 "bonsai2:2000", "hf:/tmp/model", "gguf:"):
        res = adapters.adapter_for(spec)
        assert res.status != adapters.NO_ADAPTER, "%s 被误报成 no_adapter：%s" % (spec, res.reason)
        assert res.status in (adapters.RESOLVED, adapters.UNAVAILABLE)


def test_dependency_import_failure_is_unavailable_not_no_adapter(fresh_registry, monkeypatch):
    """依赖导入失败 ⇒ unavailable，reason 带模块名、异常类型与原始信息。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    res = adapters.adapter_for("synth:dense")
    assert res.status == adapters.UNAVAILABLE
    assert res.unavailable is True
    assert res.resolved is False
    assert res.adapter is None, "没装上的适配器不能交给调用方去装载"
    # 位置按适配器**自己的声明**静态推导（synth: ⇒ dense），并照实标注未经确认
    assert (res.scheme, res.location) == ("synth:", "dense")
    blocked = res.unavailable_adapters
    assert [record["adapter"] for record in blocked] == ["synth"]
    assert blocked[0]["module"] == "synth"
    assert blocked[0]["class_name"] == "SynthAdapter"
    assert blocked[0]["error_type"] == "ImportError"
    assert "libgalaxyhip.so.5" in blocked[0]["error"]
    assert blocked[0]["kinds"] == ["synth:"]
    for text in (res.reason, blocked[0]["hint"]):
        assert "synth" in text
        assert "ImportError" in text
        assert "libgalaxyhip.so.5" in text
    assert "不是" in res.reason and "没有适配器认领" in res.reason  # 明说这不是没人认领


def test_unavailable_require_resolve_and_identity_fail_explicitly(fresh_registry, monkeypatch):
    """unavailable 在 require()/resolve()/model_identity() 上都显式失败，不静默换路。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    res = adapters.adapter_for("synth:dense")
    with pytest.raises(adapters.AdapterUnavailable) as err:
        res.require()
    assert isinstance(err.value, adapters.NoAdapterClaims), \
        "旧调用方的 except NoAdapterClaims 必须继续成立"
    assert err.value.resolution is res
    # W10：依赖坏了 ⇒ AdapterUnavailable（NoAdapterClaims 的子类），不是 KeyError。
    with pytest.raises(adapters.AdapterUnavailable):
        adapters.resolve("synth:dense")
    with pytest.raises(adapters.AdapterUnavailable):
        adapters.model_identity("synth:dense", strict=True)

    identity = adapters.model_identity("synth:dense")
    assert identity["status"] == adapters.UNAVAILABLE
    assert identity["unavailable_adapters"][0]["module"] == "synth"
    assert identity["missing"][0]["reason"].startswith("有适配器认领这条 spec")
    assert any("导入失败" in item["reason"] for item in identity["missing"])


def test_available_and_self_index_do_not_report_unavailable_as_ready(fresh_registry, monkeypatch):
    """available() 只列能用的；self_index() 全列，但不可用的一律 status=unavailable。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    ready = adapters.available()
    assert {row["name"] for row in ready} == {"blackbox", "stateful", "specimen"}
    assert all(row["status"] == "ready" for row in ready)
    assert all("unavailable" not in (row.get("extensions") or {}) for row in ready)

    index = adapters.self_index()
    by_name = {row["name"]: row for row in index}
    assert {"gguf", "hf", "synth", "bonsai2"} <= set(by_name), \
        "导入失败的适配器从自索引里消失了（静默降级）"
    for name in ("gguf", "hf", "synth", "bonsai2"):
        row = by_name[name]
        assert row["status"] == adapters.UNAVAILABLE
        assert row["status"] != "ready"
        blocked = row["extensions"]["unavailable"]
        assert blocked["module"] and blocked["error_type"] == "ImportError"
        assert "libgalaxyhip.so.5" in blocked["error"]
        assert blocked["kinds"], "不可用记录必须带它声明的认领条件（用户据此知道该装什么）"
        assert blocked["hint"]


def test_claim_table_exposes_blocked_claim_conditions(fresh_registry, monkeypatch):
    """_claim_table() 里看得到不可用适配器的认领条件（含 artifact_claim 等自报事实）。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    table = registry._claim_table()
    by_adapter = {row["adapter"]: row for row in table}
    assert by_adapter["synth"]["kinds"] == ["synth:"]
    assert by_adapter["synth"]["available"] is False
    assert by_adapter["synth"]["module"] == "synth"
    assert by_adapter["gguf"]["kinds"] == ["gguf:"]
    assert by_adapter["gguf"]["artifact_claim"] is True
    assert by_adapter["hf"]["kinds"] == ["hf:", "hfcfg:"]
    assert by_adapter["hf"]["artifact_claim"] is True
    assert by_adapter["bonsai2"]["kinds"] == ["bonsai2:"]
    assert by_adapter["bonsai2"]["has_incremental_checkpoint"] is True
    assert by_adapter["blackbox"]["available"] is True
    # 已注册与不可用的都在同一张表里，按适配器名排序（确定性输出）
    assert [row["adapter"] for row in table] == sorted(by_adapter)


def test_reset_retries_import_and_stays_unavailable_while_dependency_is_broken(fresh_registry,
                                                                             monkeypatch):
    """reset() 会重新尝试导入；依赖仍坏 ⇒ 还是 unavailable，不是缓存里的死记录。"""
    attempts = []

    def counting_import(module_name, class_name):
        attempts.append(module_name)
        raise ImportError(BROKEN_DEP)

    monkeypatch.setattr(registry, "_import_adapter_class", counting_import)
    assert adapters.adapter_for("synth:dense").status == adapters.UNAVAILABLE
    registry.reset()
    assert adapters.adapter_for("synth:dense").status == adapters.UNAVAILABLE
    assert attempts.count("synth") == 2, "reset() 之后必须重新尝试导入"


def test_unavailable_adapter_name_is_reported_by_get(fresh_registry, monkeypatch):
    """按名字取适配器时，导入失败的同名适配器要被指出来（不是"没有适配器"）。"""
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    # W10：按名字取不到适配器也是业务状态 ⇒ Atlas 自己的类型，不是 KeyError。
    with pytest.raises(adapters.UnknownAdapter) as err:
        adapters.get("synth")
    assert "synth" in str(err.value)
    assert "导入失败" in str(err.value)


def test_non_import_failure_is_not_recorded_as_unavailable(fresh_registry, monkeypatch):
    """构造适配器时炸出的**非 ImportError** 是我方 bug：照旧抛出，不记成"不可用"。"""
    def exploding(module_name, class_name):
        raise RuntimeError("boom: 适配器自身的问题，不是依赖损坏")

    monkeypatch.setattr(registry, "_import_adapter_class", exploding)
    with pytest.raises(RuntimeError):
        adapters.adapter_for("synth:dense")
    assert registry._UNAVAILABLE == {}, "RuntimeError 不许被伪装成环境故障"
    # 第二次访问必须照旧抛出：_ENSURED 只在全部跑完后置位，不留半成品注册表
    with pytest.raises(RuntimeError):
        adapters.adapter_for("blackbox:x")


def test_unreadable_declaration_is_reported_not_guessed(fresh_registry, monkeypatch):
    """连模块源码都读不到时：记录仍留着，但**不猜**它认领哪些 spec。"""
    monkeypatch.setattr(registry, "_declared_adapters",
                        lambda: [{"module": "ghost_adapter", "class": "GhostAdapter"}])
    monkeypatch.setattr(registry, "_import_adapter_class", _broken_import)
    records = {record.module: record for record in adapters.unavailable()}
    record = records["ghost_adapter"]
    assert record.adapter == "GhostAdapter"
    assert record.kinds == ()
    assert record.declaration_source == "unreadable"
    assert record.claims("ghost:x") is None, "读不到声明就不猜它认领什么"
    res = adapters.adapter_for("ghost:x")
    assert res.status == adapters.NO_ADAPTER
    assert "ghost_adapter" in res.reason and "GhostAdapter" in res.reason, \
        "查过它这件事必须留在 reason 里"
    row = next(r for r in adapters.self_index() if r["name"] == "GhostAdapter")
    assert row["status"] == adapters.UNAVAILABLE
    assert row["extensions"]["unavailable"]["declaration_source"] == "unreadable"
