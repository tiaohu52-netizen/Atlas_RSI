"""设备协商与诚实状态。

**默认设备必须按适配器自己声明的设备能力选**：认领这条 spec 的适配器只支持 CPU 时，
默认设备不能是 CUDA —— 那会让装载直接被拒、一次前向都没有，而结果看上去像"成功"。

**零前向不许记成成功**：worker 的 done 行在没跑出读数时要带显式状态
（`undetermined` / `needs_backend`），与真实测量区分开。

（被测的新符号在各个测试**内部**导入：这样"符号还不存在"表现为一条条失败，
而不是整份文件收集不起来。）
"""
from pathlib import Path

import pytest
import torch

from atlas_runtime.adapters import registry
from atlas_runtime.adapters.base import Loaded, ModelAdapter

#: 仓库里的 GGUF 夹具（**只用仓库内相对位置**，不写本机绝对路径）。
FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "dense_llama.gguf"


class CpuOnlyAdapter(ModelAdapter):
    """只支持 CPU 的适配器：自己声明可行设备。"""

    name = "cpu-only-lab"
    kinds = ("cpu-only-lab:",)
    summary = "测试用：只支持 CPU 的适配器"
    supported_devices = ("cpu",)

    def load(self, spec, device="cpu", **kw):
        if str(device) != "cpu":
            raise ValueError("cpu-only-lab 只支持 CPU")
        return Loaded(torch.nn.Identity(), meta={"name": "cpu-only-lab"})


class SilentAdapter(ModelAdapter):
    """**不声明**设备能力的适配器：拒绝时自己给出可行集合。"""

    name = "silent-lab"
    kinds = ("silent-lab:",)
    summary = "测试用：未声明设备能力的适配器"

    def load(self, spec, device="cpu", **kw):
        if str(device) != "cpu":
            from atlas_runtime.adapters.base import DeviceUnsupported

            raise DeviceUnsupported("silent-lab 拒绝 %s" % device,
                                    supported_devices=("cpu",))
        return Loaded(torch.nn.Identity(), meta={"name": "silent-lab"})


@pytest.fixture
def lab_adapters():
    """登记测试用适配器；用完把注册表复位（不动真实适配器）。"""
    registry.reset()
    registry.register(CpuOnlyAdapter())
    registry.register(SilentAdapter())
    try:
        yield
    finally:
        registry.reset()


def test_the_device_capability_is_declared_by_the_adapter_not_inferred():
    """设备能力只能由适配器自己说；没声明就是"不知道"，不是"什么都能"。"""
    from atlas_runtime.device import declared_devices

    assert declared_devices(CpuOnlyAdapter()) == ("cpu",)
    assert declared_devices(SilentAdapter()) is None
    assert declared_devices(ModelAdapter()) is None


def test_the_default_device_follows_the_adapter_declaration(lab_adapters):
    """默认设备不许选一个适配器会拒绝的设备（请求 cuda ⇒ 适配器只支持 cpu ⇒ 走 cpu）。"""
    from python.atlas_worker import Worker, parse_args

    worker = Worker(parse_args(["--device", "cuda"]))
    assert worker.device == "cuda"                       # 请求的设备
    loaded = worker.load("cpu-only-lab:probe")
    assert worker.device == "cpu"                        # 实际用的设备
    record = worker.device_negotiations["cpu-only-lab:probe"]
    assert record["requested"] == "cuda"
    assert record["declared"] == ["cpu"]
    assert record["selected"] == "cpu"
    assert record["status"] == "declared"
    assert "cuda" in record["reason"]
    assert loaded.meta["name"] == "cpu-only-lab"


def test_an_undeclared_adapter_that_refuses_a_device_is_retried_and_both_attempts_show():
    """适配器未声明 ⇒ 先按请求试；被拒则**显式记录拒绝**并按它给的集合重试。"""
    from atlas_runtime.adapters.base import DeviceUnsupported
    from atlas_runtime.device import negotiate_device

    seen = []

    def attempt(device):
        seen.append(device)
        if device != "cpu":
            raise DeviceUnsupported("silent-lab 拒绝 %s" % device,
                                    supported_devices=("cpu",))
        return "loaded"

    result, record = negotiate_device(SilentAdapter(), "cuda", attempt=attempt)
    assert result == "loaded"
    assert seen == ["cuda", "cpu"]
    assert record["declared"] is None
    assert record["selected"] == "cpu"
    assert record["status"] == "retried"
    assert [row["outcome"] for row in record["attempts"]] == ["rejected", "used"]
    assert "cuda" in record["attempts"][0]["reason"]


def test_a_refusal_without_a_feasible_set_is_not_guessed_away():
    """适配器拒绝却不给可行集合 ⇒ 原样失败，不替它猜。"""
    from atlas_runtime.adapters.base import DeviceUnsupported
    from atlas_runtime.device import negotiate_device

    def attempt(device):
        raise DeviceUnsupported("拒绝但不给出可行设备集合")

    with pytest.raises(DeviceUnsupported) as info:
        negotiate_device(SilentAdapter(), "cuda", attempt=attempt)
    record = info.value.device_negotiation
    assert record["status"] == "rejected"
    assert record["attempts"][0]["outcome"] == "rejected"


def test_a_done_row_without_a_reading_carries_an_explicit_status():
    """没跑出读数的 done 行必须带状态；测到了的不硬塞词。"""
    from python.worker_receipts import with_done_status

    empty = {"done": {"n_forward": 0, "n_rows": 0, "n_errors": 0}}
    assert with_done_status(empty)["done"]["status"] == "undetermined"

    declared = {"done": {"n_forward": 0, "output": {"schema": "application/json",
                                                 "value": {"status": "needs_backend"}}}}
    assert with_done_status(declared)["done"]["status"] == "needs_backend"

    measured = {"done": {"n_forward": 3,
                         "output": {"schema": "application/json", "value": {}}}}
    assert "status" not in with_done_status(measured)["done"]


def test_the_explore_op_row_is_not_reported_as_a_measurement_when_nothing_ran(monkeypatch):
    """零前向的 explore 回执必须说清"没测出来"，不能与真实测量混淆。"""
    import atlas_runtime.model_exploration as exploration
    from python.worker_op_explore_model import op_explore_model
    from python.worker_receipts import with_done_status

    report = {"model_forward_calls": 0, "status": "needs_backend",
              "access": {"status": "resolved",
                         "observation_error": "needs_backend: no observation surface"}}
    monkeypatch.setattr(exploration, "explore", lambda *args: report)

    class Stub:
        device = "cpu"

    done = with_done_status(op_explore_model(Stub(), {})[0])["done"]
    assert done["n_forward"] == 0
    assert done["status"] == "needs_backend"


def test_the_exploration_receipt_names_the_negotiated_device_and_an_honest_status(tmp_path):
    """端到端：默认设备 ⇒ 适配器声明的设备；**读不出来的模型** ⇒ 状态不是成功。"""
    from atlas_runtime.model_exploration import explore
    from python.atlas_worker import Worker, parse_args

    worker = Worker(parse_args(["--device", "cuda"]))
    report = explore(worker, {"id": "negotiation", "model": str(FIXTURE), "trials": 4,
                              "memory": str(tmp_path / "research.sqlite3")})
    assert report["device"] == "cpu"
    assert report["device_negotiation"]["requested"] == "cuda"
    assert report["device_negotiation"]["declared"] == ["cpu"]
    assert report["device_negotiation"]["selected"] == "cpu"
    # 树内夹具是**合法 GGUF**（ggml 标准块布局）⇒ 装得上、真跑了前向，
    # 设备仍是适配器自己声明的 cpu。
    assert report["status"] == "ready"
    assert report["model_forward_calls"] > 0

    # **读不出来的模型** ⇒ 零前向 ⇒ 状态不许记成成功。
    missing = explore(worker, {"id": "negotiation", "model": str(tmp_path / "missing.gguf"),
                                "trials": 4, "memory": str(tmp_path / "research.sqlite3")})
    assert missing["status"] in ("needs_backend", "undetermined")
    assert missing["model_forward_calls"] == 0
