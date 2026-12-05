"""worker 请求里的 device 字段**不许被静默丢弃**：要么采用，要么点名拒绝。

会话设备（--device / ATLAS_DEVICE）只是默认；请求自己写了 device 就必须按它来，
并且收据里必须如实记下实际使用的设备。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _extra in (ROOT, ROOT / "python"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

import atlas_worker
from atlas_runtime import adapters as AD
from atlas_runtime.adapters.base import Loaded


@pytest.fixture()
def captured(monkeypatch):
    """把装载换成不碰任何设备的桩，只记录适配器被要求的设备。"""
    seen = {}

    def fake_load(spec, device="cpu", **kw):
        seen["device"] = device
        manifest = {"name": "stub", "n_params": 0, "n_modules": 0,
                    "weight_hash": "stub", "roles": {}, "capabilities": {}}
        return Loaded(model=None, manifest=manifest,
                      meta={"name": "stub", "spec": spec, "device": device})

    monkeypatch.setattr(AD, "load", fake_load)
    return seen


def _receipt_device(rows):
    done = [row for row in rows if "done" in row]
    return done[-1]["done"].get("device") if done else None


def test_request_device_is_adopted_instead_of_silently_dropped(captured):
    worker = atlas_worker.Worker(atlas_worker.parse_args(["--device", "cuda"]))
    rows = worker.handle({"op": "declare", "model": "stub:model", "device": "cpu"})
    assert captured["device"] == "cpu", "请求写了 cpu，适配器却被打听成别的设备"
    assert _receipt_device(rows) == "cpu", "收据必须如实记下实际使用的设备"


def test_session_device_is_kept_when_the_request_names_none(captured):
    worker = atlas_worker.Worker(atlas_worker.parse_args(["--device", "cuda"]))
    rows = worker.handle({"op": "declare", "model": "stub:model"})
    assert captured["device"] == "cuda", "请求没写 device 时必须沿用会话设备"
    assert _receipt_device(rows) == "cuda"
