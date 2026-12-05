"""worker 操作的声明式入参必须真的 fail-closed。

`operation_required` 在树里没有任何强制执行点（它只是声明），所以拒绝缺失入参的
义务落在每个操作自己身上。原先写死本机路径与设备的 bonsai 操作尤其不能再回落本机
布局：缺 states / chapters / modules / embedding_model / device / source_dir /
calibration_states / ATLAS_PYTHON 时必须点名报错，而不是悄悄用一台机器的默认值。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

#: 写死执行设备等于把收据写成谎言：收据必须报实际执行的设备。
DEVICE_DEFAULTS = (".to('cuda')", "device_map='cuda'", "'device':'cuda'")


def _module(op: str):
    from worker_protocol import load_op_module

    return load_op_module(op)


def test_bonsai_ops_do_not_hardcode_an_execution_device() -> None:
    for op in (
        "bonsai_adapter_capacity",
        "bonsai_chapter_group_signal",
        "bonsai_representation_fit",
        "bonsai_protocol_design",
    ):
        source = (ROOT / "python" / f"worker_op_{op}.py").read_text(encoding="utf-8")
        for needle in DEVICE_DEFAULTS:
            assert needle not in source, f"{op} 仍然写死了执行设备：{needle}"


def test_adapter_capacity_refuses_a_missing_states_directory(tmp_path) -> None:
    module = _module("bonsai_adapter_capacity")
    payload = {
        "output_path": str(tmp_path / "out.json"),
        "rank": 8,
        "lr": 1e-3,
    }
    with pytest.raises(ValueError) as excinfo:
        module.op_bonsai_adapter_capacity(None, {"request": payload})
    assert "states" in str(excinfo.value)


def test_chapter_group_signal_refuses_a_missing_embedding_model(tmp_path) -> None:
    module = _module("bonsai_chapter_group_signal")
    payload = {
        "manifest_path": str(tmp_path / "manifest.json"),
        "output_path": str(tmp_path / "signal.json"),
        "calibration_chapters": [9],
        "bootstrap_samples": 10,
    }
    with pytest.raises(ValueError) as excinfo:
        module.op_bonsai_chapter_group_signal(None, {"request": payload})
    assert "embedding_model" in str(excinfo.value)


def test_representation_fit_refuses_a_missing_embedding_model(tmp_path) -> None:
    module = _module("bonsai_representation_fit")
    payload = {
        "input_manifest": str(tmp_path / "manifest.json"),
        "output_path": str(tmp_path / "signal.json"),
        "train_chapters": [9],
        "heldout_chapters": [19],
        "ridge_alpha": 1000.0,
    }
    with pytest.raises(ValueError) as excinfo:
        module.op_bonsai_representation_fit(None, {"request": payload})
    assert "embedding_model" in str(excinfo.value)


def test_protocol_design_refuses_an_undeclared_atlas_python(monkeypatch) -> None:
    module = _module("bonsai_protocol_design")
    monkeypatch.delenv("ATLAS_PYTHON", raising=False)
    with pytest.raises(ValueError) as excinfo:
        module._invoke_component("train.chapter_effects", "application/json", {})
    assert "ATLAS_PYTHON" in str(excinfo.value)


def test_declared_input_validators_refuse_instead_of_defaulting() -> None:
    from worker_inputs import (
        required_device,
        required_int,
        required_list,
        required_number,
        required_text,
    )

    with pytest.raises(ValueError):
        required_text({}, "states", "状态目录")
    with pytest.raises(ValueError):
        required_text({"states": "   "}, "states", "状态目录")
    with pytest.raises(ValueError):
        required_list({}, "chapters", "章号")
    with pytest.raises(ValueError):
        required_list({"chapters": []}, "chapters", "章号")
    with pytest.raises(ValueError):
        required_int({"rank": True}, "rank", "秩")
    with pytest.raises(ValueError):
        required_number({"lr": float("nan")}, "lr", "学习率")
    with pytest.raises(ValueError):
        required_device({})
    with pytest.raises(ValueError):
        required_device({"device": "gpu"})

    assert required_text({"states": "  /data/states  "}, "states", "状态目录") == "/data/states"
    assert required_list({"chapters": [9, 19]}, "chapters", "章号") == [9, 19]
    assert required_int({"rank": 8}, "rank", "秩") == 8
    assert required_number({"lr": 1e-3}, "lr", "学习率") == 1e-3
    assert required_device({"device": "cpu"}) == "cpu"
