"""可选的模型驻留预算与显式释放。"""
from __future__ import annotations

import argparse
import os
import sys
from types import SimpleNamespace
from unittest import mock

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
if os.path.join(ROOT, "python") not in sys.path:
    sys.path.insert(0, os.path.join(ROOT, "python"))

import atlas_worker as WORKER  # noqa: E402
from atlas_runtime import adapters as AD  # noqa: E402


class FakeLoaded:
    def __init__(self, n_params):
        self.manifest = {"n_params": n_params}
        self.dropped = False

    def detach(self):
        self.dropped = True

    def close(self):
        pass


def _worker():
    return WORKER.Worker(argparse.Namespace(device="cpu"))


def _load(monkeypatch, worker, spec, n_params):
    fake = FakeLoaded(n_params)
    monkeypatch.setattr(AD, "load", lambda *_a, **_k: fake)
    return worker.load(spec), fake


def test_model_over_one_billion_parameters_is_refused_and_released(monkeypatch):
    monkeypatch.setenv("ATLAS_MAX_MODEL_PARAMS", "1000000000")
    worker = _worker()
    # 只钉语义锚点（拒绝超上限模型），不钉整句措辞——报错文案改进不该碎测试。
    with pytest.raises(ValueError, match="单模型上限"):
        _load(monkeypatch, worker, "hf:too-big", 35_000_000_000)
    assert worker.resident() == []


def test_model_without_declared_parameter_count_is_refused(monkeypatch):
    monkeypatch.setenv("ATLAS_MAX_MODEL_PARAMS", "10")
    worker = _worker()
    with pytest.raises(ValueError, match="n_params"):
        _load(monkeypatch, worker, "hf:unknown", None)
    assert worker.resident() == []


def test_at_most_two_models_resident_and_least_recently_used_is_evicted(monkeypatch):
    monkeypatch.setenv("ATLAS_MAX_RESIDENT_MODELS", "2")
    worker = _worker()
    a, _ = _load(monkeypatch, worker, "hf:a", 100_000_000)
    b, _ = _load(monkeypatch, worker, "hf:b", 100_000_000)
    assert worker.resident() == ["hf:a", "hf:b"]
    worker.load("hf:a")                      # 命中 ⇒ A 变成最近使用
    c, _ = _load(monkeypatch, worker, "hf:c", 100_000_000)
    assert worker.resident() == ["hf:a", "hf:c"]   # B 被淘汰
    assert a.dropped is False
    assert worker.unload("hf:a") is True
    assert worker.resident() == ["hf:c"]
    assert worker.unload("hf:a") is False
    del b, c


def test_unrestricted_cache_accepts_large_and_unreported_models(monkeypatch):
    for name in ("ATLAS_MAX_MODEL_PARAMS", "ATLAS_MAX_RESIDENT_MODELS", "ATLAS_DEVICE_BUDGET_SHARE"):
        monkeypatch.delenv(name, raising=False)
    worker = _worker()
    for spec, count in (("x:a", None), ("y:b", 35_000_000_000), ("z:c", 2)):
        _load(monkeypatch, worker, spec, count)
    assert worker.resident() == ["x:a", "y:b", "z:c"]


def test_unload_reports_whether_the_model_was_resident(monkeypatch):
    worker = _worker()
    _load(monkeypatch, worker, "hf:a", 1_000_000_000)
    assert worker.unload("hf:a") is True
    assert worker.resident() == []
    assert worker.unload("hf:a") is False
