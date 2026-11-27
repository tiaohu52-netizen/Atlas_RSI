"""worker 的 ``op=capture``：抽头绑定必须是薄层，缺失与失败都要如实回传。

覆盖：
  C1 真前向的 observed 行 + done；``n_errors`` 只数非 observed 的 tap
  C2 取不到模块 ⇒ ``status=missing``（带原因），并且计入 ``done.n_errors``
  C3 声明不合约（没有 selectors）⇒ 一条 ValueError，不出空数组
  C4 ``primitives`` 非空 ⇒ 明确拒绝（capture 不执行原语）
  C5 声明走文件路径（load_declaration 的另一种形状）
  C6 钩子在 finally 移除
"""
from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "atlas_worker_capture_test", ROOT / "python" / "atlas_worker.py")
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)

VOCAB = 11
IDS = [3, 5, 2, 7, 1, 9, 4, 6]


class ToyCausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(2)])
        self.head = nn.Linear(8, VOCAB)

    def forward(self, input_ids=None, labels=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return types.SimpleNamespace(logits=self.head(x), labels=labels)


def tap(tap_id="l0", tensor="activation:layers.0", **overrides):
    item = {
        "id": tap_id,
        "tensor": tensor,
        "selectors": [{"axis": "dim", "index": {"range": {"start": 0, "end": 3}}}],
        "when": {"event": "forward", "phase": "after"},
        "payload": {"mode": "summary", "max_bytes": 0},
        "summary": ["mean", "norm", "numel"],
        "meta": {},
    }
    item.update(overrides)
    return item


def declaration(*taps):
    return {"schema": "atlas.capture.taps/1", "taps": list(taps) or [tap()]}


def make_runner(model):
    args = types.SimpleNamespace(device="cpu", snapshot_id="cap-snap", rowset="", cut=0,
                                 n=1, rows="", template="", tokenizer="", seg_names="",
                                 guard_pct=92.0)
    runner = worker.Worker(args)
    runner.load = lambda spec, adapter="": types.SimpleNamespace(
        model=model, manifest={"weight_hash": "toy-hash", "roles": {}})
    return runner


def request(decl, **extra):
    req = {"op": "capture", "model": "toy", "input_ids": list(IDS), "declaration": decl}
    req.update(extra)
    return req


@pytest.fixture()
def model():
    torch.manual_seed(20261030)
    net = ToyCausalLM().eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net


def hook_tables(model):
    return [(name, dict(mod._forward_hooks), dict(mod._forward_pre_hooks))
            for name, mod in model.named_modules()]


# ------------------------------------------------------------------------- C1 正常路径
def test_capture_returns_observe_rows_and_a_done_line(model):
    runner = make_runner(model)
    out = runner.handle(request(declaration(tap("l0", "activation:layers.0"),
                                             tap("l1", "activation:layers.1"))))
    observes = [row["observe"] for row in out if "observe" in row]
    assert [row["node"] for row in observes] == ["l0", "l1"]
    assert all(row["status"] == "observed" for row in observes), observes
    assert all("value" in row and "module_path" in row for row in observes)
    done = out[-1]["done"]
    assert done["n_rows"] == 2 and done["n_errors"] == 0 and done["n_skipped"] == 0


def test_capture_observe_value_is_the_selected_slice_mean(model):
    """observe 的 value 就是抽头切片均值（执行器自己算的，worker 不重算也不伪造）。

    ``selectors`` 的 ``range`` 是**闭区间**（``_select`` 取 ``end-start+1`` 个），
    所以 ``{start:0,end:3}`` 选中的是前 4 个通道 —— 这里按执行器自己的口径核对。
    """
    runner = make_runner(model)
    out = runner.handle(request(declaration(tap("l0", "activation:layers.0"))))
    row = [r for r in out if "observe" in r][0]["observe"]
    with torch.no_grad():
        captured = {}

        def hook(_m, _i, o):
            captured["v"] = o

        handle = model.layers[0].register_forward_hook(hook)
        try:
            model(input_ids=torch.tensor([IDS]))
        finally:
            handle.remove()
    expect = float(captured["v"][..., :4].float().mean())
    assert row["value"] == pytest.approx(expect, rel=1e-6)


# ------------------------------------------------------------------------- C2 缺失
def test_missing_module_is_reported_and_counted(model):
    runner = make_runner(model)
    out = runner.handle(request(declaration(
        tap("l0", "activation:layers.0"),
        tap("nope", "activation:layers.42"))))
    rows = {r["observe"]["node"]: r["observe"] for r in out if "observe" in r}
    assert rows["nope"]["status"] == "missing"
    assert "module not found" in rows["nope"]["reason"]
    assert "value" not in rows["nope"]
    assert out[-1]["done"]["n_errors"] == 1
    assert out[-1]["done"]["n_rows"] == 2


# ------------------------------------------------------------------------- C3 声明合约
def test_declaration_without_selectors_is_rejected(model):
    runner = make_runner(model)
    with pytest.raises(ValueError, match="selectors"):
        runner.handle(request(declaration(tap("l0", selectors=[]))))


def test_missing_declaration_is_rejected(model):
    runner = make_runner(model)
    with pytest.raises(ValueError):
        runner.handle({"op": "capture", "model": "toy", "input_ids": list(IDS)})


# ------------------------------------------------------------------------- C4 原语
def test_capture_does_not_execute_primitives(model):
    """capture 只读不干预：带非空 primitives 进来就是错（不能假装干预发生了）。"""
    runner = make_runner(model)
    with pytest.raises(NotImplementedError):
        runner.handle(request(declaration(), primitives=[
            {"module": "layers.0", "primitive": "ablate", "slice": {"dim": [0, 2]}}]))


# ------------------------------------------------------------------------- C5 文件声明
def test_declaration_can_be_a_json_path(model, tmp_path):
    path = Path(tmp_path) / "taps.json"
    path.write_text(json.dumps(declaration(tap("l0", "activation:layers.1"))), encoding="utf-8")
    runner = make_runner(model)
    out = runner.handle(request(str(path)))
    assert [r["observe"]["node"] for r in out if "observe" in r] == ["l0"]


def test_capture_can_write_tap_sidecars(model, tmp_path):
    out_dir = Path(tmp_path) / "taps"
    runner = make_runner(model)
    out = runner.handle(request(declaration(), out=str(out_dir)))
    assert out[-1]["done"]["n_errors"] == 0
    assert (out_dir / "tap_l0.json").exists()


# ------------------------------------------------------------------------- C6 钩子
def test_capture_removes_hooks_even_when_a_tap_fails(model):
    before = hook_tables(model)
    runner = make_runner(model)
    runner.handle(request(declaration(
        tap("l0", "activation:layers.0"),
        tap("nope", "activation:layers.42"),
        tap("bad", "activation:layers.1",
            selectors=[{"axis": "dim", "index": {"at": 999}}]))))
    assert hook_tables(model) == before
