"""worker 的 ``op=intervene`` 真前向回归 —— 干预必须真的改变读数，钩子必须摘干净。

为什么用真 torch + 真 readout 探针，而不是替身：
这条链路最容易出的错不是算错 NLL，而是**钩子根本没触发**（把未干预的读数
当作干预结果发出去）和**钩子没摘干净**（污染下一次前向）。这两件事只有
真前向能证伪，替身证不了。

**契约（设计 §3.2 PY-1 之后）**：worker 回的是每条臂**读到的 L1 张量**
``intervene.logits`` / ``intervene.target`` / ``intervene.eval_mask``
（臂是 ``arm`` 轴，多行请求每行一条 bundle，key 带 ``@r<i>``）。
原来这里的 ``intervene.nll`` / ``intervene.entropy`` / ``intervene.hit``
是 Python 算好的 L2 ⇒ 已退役；这三条量的定义与求值在 IR 文档上
（``ir/probe_readout_nll.json`` / ``ir/probe_readout_entropy.json`` /
``ir/probe_readout_top1_hit.json``，由 ``atlas compute run`` 求）。
本文件里出现的 NLL / 熵**只作为测试侧的 oracle**（设计 §3.3 把 ``tests/``
排除在源码闸之外）：它证明「改写真的改变了模型行为」这条义务没有因为
搬走算术而流失，也证明 IR 那条路算得对。

覆盖面：
  W1 请求形状校验（primitives / slice / where / scale / seed / 臂标签唯一 / module 存在）
  W2 臂轴与标签：基线在第一位，其余按请求顺序
  W3 干预真的改变了读数（ablate ⇒ 该臂 logits 与基线不同；ΔNLL 由 oracle 与 IR 双向对账）
  W4 钩子计数 > 0 才允许出数；命中 0 的改写 = 未执行（PY-9），摘掉该臂
  W5 钩子在 finally 里移除（前后向 hook 表为空）
  W6 口径与溯源来自探针自己（estimator / aggregation / scope / unit / script / model_hash）
  W7 需要标定的原语：多算一次标定前向，标定来源如实记进 meta / 收据（PY-9）
  W8 标定需求的单点来源：needs_calibration 与「direction=None 会报错」的原语集合一致
  W9 缺量与缺模块都是 error 行，并且计入 done.n_errors（FC0 §8-3 的那个 bug）
  W10 样本成员：每条臂的读数按**求值行号**记身份，失败的行不出现（PY-6 / PY-9）
"""
from __future__ import annotations

import base64
import hashlib
import json
import importlib.util
import os
import types
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "atlas_worker_intervene_test", ROOT / "python" / "atlas_worker.py")
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)

from atlas_runtime import intervention as IV              # noqa: E402
from atlas_runtime.worker_probe import BASELINE_ARM       # noqa: E402

VOCAB = 11
IDS = [3, 5, 2, 7, 1, 9, 4, 6]
#: ``op=intervene`` 交出的 **L1 读数**（worker 声明的清单在 worker_inputs 里）。
#: 老的 ``hit`` / ``nll`` / ``entropy`` 是 Python 算的 L2 ⇒ 已经不在这里（PY-1）。
L1_FIELDS = ("logits", "target", "eval_mask")
#: 这些名字是 L2 的量名：它们**只**能出现在 IR 文档里，不能出现在 worker 的 bundle key 上。
RETIRED_L2_KEYS = ("intervene.nll", "intervene.entropy", "intervene.hit")
#: L1 读数的单位契约（来自探针自己的声明，worker 只搬运）：``nll`` 要 index[pos]、
#: ``mask`` 要 flag[pos]，单位是可比性身份的一部分，不是描述文字。
L1_UNITS = {"logits": "scalar", "target": "index", "eval_mask": "flag"}
#: 逐位置（不含 arm 轴）的形状：位置 = len(IDS)，logits 另有 vocab 轴。
L1_POSITION_SHAPE = {"logits": (len(IDS), VOCAB), "target": (len(IDS),), "eval_mask": (len(IDS),)}
#: 命中次数为 0 的改写 ⇒ error 行的名字（原 ``InterventionNoop`` 纪律推广到全部改写，
#: 见 python/worker_receipts.py 的 ``not_executed_line``）。
NOT_EXECUTED = "RewriteNotExecuted"


class ToyCausalLM(nn.Module):
    """最小可跑的因果模型：``layers.<i>`` 在前向路径上，``unused`` 不在。"""

    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(VOCAB, 8)
        self.layers = nn.ModuleList([nn.Linear(8, 8) for _ in range(3)])
        self.head = nn.Linear(8, VOCAB)
        self.unused = nn.Linear(8, 8)

    def forward(self, input_ids=None, labels=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(x)
        return types.SimpleNamespace(logits=logits, labels=labels)


def make_runner(model: nn.Module) -> "worker.Worker":
    args = types.SimpleNamespace(device="cpu", snapshot_id="itv-snap", rowset="", cut=0,
                                 n=1, rows="", template="", tokenizer="", seg_names="",
                                 guard_pct=92.0)
    runner = worker.Worker(args)
    runner.load = lambda spec, adapter="": types.SimpleNamespace(
        model=model, manifest={"weight_hash": "toy-hash", "roles": {}})
    return runner


def request(primitives, **extra):
    req = {"op": "intervene", "model": "toy", "input_ids": list(IDS),
           "rowset": "request:input_ids", "primitives": primitives}
    req.update(extra)
    return req


def bundles_of(out):
    return {b["bundle"]["key"]: b["bundle"] for b in out if "bundle" in b}


def errors_of(out):
    return [e["error"] for e in out if "error" in e]


def decode(bundle):
    """按协议自己的小端编码解回数值（不依赖 worker 的内部捷径）。"""
    value = bundle["value"]
    dtype = {"f64": "<f8", "f32": "<f4", "i64": "<i8"}[value["dtype"]]
    return np.frombuffer(base64.b64decode(value["data_base64"]), dtype=dtype)


def matrix(bundle):
    """解回**带形状**的数组（臂轴在第 0 维）。"""
    value = bundle["value"]
    arr = decode(bundle)
    return arr.reshape(value["shape"]) if value["shape"] else arr


def requested_rows(bundles) -> int:
    """worker 自己声明的**请求行数**（``caliber.extra.n_rows_requested``）。

    key 的 ``@r<i>`` 后缀规则由它决定（python/worker_op_intervene.py:240：
    单行不带后缀、多行每行一条），所以测试按同一个声明寻址，而不是猜一个后缀。
    各 bundle 的声明必须一致 ⇒ 这里顺带钉住「一条读数里的行数不会各说一套」。
    """
    declared = {b["caliber"]["extra"]["n_rows_requested"] for b in bundles.values()}
    assert len(declared) <= 1, declared
    assert declared, "没有任何 bundle ⇒ 读不出来"
    return int(next(iter(declared)))


def key_of(reading: str, row: int, n_rows: int) -> str:
    """按 worker 的后缀规则拼 key（单行无后缀）。"""
    return "intervene.%s%s" % (reading, "" if n_rows == 1 else "@r%d" % row)


def arm_readings(out, reading, row=0):
    """``(臂标签 ⇒ 该臂这条读数的数组, bundle)``；臂轴不齐就直接失败。"""
    bundles = bundles_of(out)
    n_rows = requested_rows(bundles)
    bundle = bundles[key_of(reading, row, n_rows)]
    assert int(bundle["meta"]["row_index"]) == row, (bundle["key"], bundle["meta"]["row_index"])
    labels = bundle["axes"]["arm"]["labels"]
    values = matrix(bundle)
    assert values.shape[0] == len(labels), (labels, values.shape)
    return {label: values[i] for i, label in enumerate(labels)}, bundle


def assert_l1_contract(out, n_arms):
    """PY-1 的 L1 契约本身：三条读数齐、单位/层级/轴/形状对，且没有退役的 L2 key。"""
    bundles = bundles_of(out)
    n_rows = requested_rows(bundles)
    assert sorted(bundles) == sorted(key_of(f, row, n_rows)
                                    for f in L1_FIELDS for row in range(n_rows)), sorted(bundles)
    for retired in RETIRED_L2_KEYS:
        assert retired not in bundles, retired
    for reading in L1_FIELDS:
        for row in range(n_rows):
            bundle = bundles[key_of(reading, row, n_rows)]
            assert bundle["unit"] == L1_UNITS[reading], (reading, bundle["unit"])
            assert bundle["level"] == "l1" and bundle["meta"]["ir_level"] == "l1"
            assert bundle["axes"]["arm"]["labels"][0] == BASELINE_ARM
            assert bundle["value"]["shape"] == [n_arms, *L1_POSITION_SHAPE[reading]], \
                (reading, bundle["value"]["shape"])
            assert bundle["kind"] == "matrix"
            # arm 轴是**搬运**（stack）出来的，不是折叠：口径里必须写「没有聚合」
            assert bundle["caliber"]["aggregation"] == "none_per_arm_readings", reading
            assert bundle["meta"]["primary_axis"] == "arm"
    return bundles


def oracle_next_token_nll(logits, target):
    """next-token NLL 的**测试侧 oracle**：``logits[:, i]`` 预测 ``target[:, i+1]``。

    只在测试里算（设计 §3.3 把 ``tests/`` 排除在源码闸之外）；运行时里这条量归
    ``ir/probe_readout_nll.json``。log_softmax 用 log-sum-exp 写法，不留隐藏 epsilon。

    入参形状与 worker 的 bundle 一致：**带行轴**的 ``[rows, position, vocab]`` 与
    ``[rows, position]``（单行写 ``arr[None]``）。形状在这里就断言掉：位置轴与 vocab 轴
    搞混过一次（把 ``[:, :-1]`` 当位移位，实际砍的是 vocab），错的参照会同时放过两边。
    """
    logits = np.asarray(logits, dtype=np.float64)
    target = np.asarray(target, dtype=np.int64)
    assert logits.ndim == 3 and target.ndim == 2, (logits.shape, target.shape)
    assert logits.shape[0] == target.shape[0] and logits.shape[1] == target.shape[1], \
        (logits.shape, target.shape)
    body = logits[:, :-1, :]
    shifted = target[:, 1:]
    top = body.max(axis=-1, keepdims=True)
    log_sum = np.log(np.exp(body - top).sum(axis=-1, keepdims=True)) + top
    picked = np.take_along_axis(body - log_sum, shifted[:, :, None], axis=-1)[..., 0]
    return -picked


def oracle_next_token_entropy(logits):
    """逐位置 softmax 熵的测试侧 oracle（nat）；同样只在测试里算。入参带行轴。"""
    logits = np.asarray(logits, dtype=np.float64)
    assert logits.ndim == 3, logits.shape
    body = logits[:, :-1, :]
    top = body.max(axis=-1, keepdims=True)
    exps = np.exp(body - top)
    log_p = (body - top) - np.log(exps.sum(axis=-1, keepdims=True))
    return -(np.exp(log_p) * log_p).sum(axis=-1)


def next_token_slice(arm_logits, arm_target):
    """一条臂的 ``[position, vocab]`` / ``[position]`` ⇒ IR ``nll`` 的两个入参。

    对齐事实（``logits[i]`` 预测 ``target[i+1]``）由**调用方**做切片：探针不提前移位，
    移位之后的逐位置量是 L2 而不是读数（PY-1 / readout 探针 meta.alignment）。
    """
    return np.asarray(arm_logits, dtype=np.float64)[:-1, :], \
        [int(t) for t in np.asarray(arm_target, dtype=np.int64)[1:]]


def hook_tables(model):
    """模型里每个模块的 forward / pre-forward 钩子表（W5 用它证明摘干净了）。"""
    return [(name, dict(mod._forward_hooks), dict(mod._forward_pre_hooks))
            for name, mod in model.named_modules()]


@pytest.fixture()
def model():
    torch.manual_seed(20261029)
    net = ToyCausalLM().eval()
    for parameter in net.parameters():
        parameter.requires_grad_(False)
    return net


# --------------------------------------------------------------------------- W10 样本成员
def test_intervention_records_actual_sample_membership():
    """每条臂的读数按**求值行号**记身份：键 = 行号，值带 index / 两个 sha256（PY-9）。"""
    runner = make_runner(ToyCausalLM())
    rows = [IDS, list(reversed(IDS))]
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                  "slice": {"dim": [0, 2]}, "id": "ablate"}], input_ids=rows))
    arm_id = "ablate"
    expected_token = {i: hashlib.sha256(
        json.dumps(row, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    ).hexdigest() for i, row in enumerate(rows)}
    bundles = bundles_of(out)
    # 两行 × 三条 L1 读数；没有 L2 的 key（PY-1）
    assert sorted(bundles) == sorted("intervene.%s@r%d" % (f, i)
                                     for f in L1_FIELDS for i in range(len(rows)))
    for retired in RETIRED_L2_KEYS:
        assert retired not in bundles, retired
    for bundle in bundles.values():
        samples = bundle["caliber"]["extra"]["samples_per_arm"]
        assert sorted(samples) == sorted([BASELINE_ARM, arm_id])
        for arm, members in samples.items():
            assert sorted(int(key) for key in members) == list(range(len(rows)))
            for key, member in members.items():
                index = int(key)
                assert int(member["index"]) == index, (arm, key, member)
                assert member["token_sha256"] == expected_token[index], (arm, key)
                assert len(member["batch_sha256"]) == 64, (arm, key)
                assert all(c in "0123456789abcdef" for c in member["batch_sha256"])
            # 批次身份是**独立可算的**：面 = input_ids / target_ids / positions / seg_ids / seg_names
            # （``Worker.batch_for`` 写的就是这套：target 不移位、positions 全 True、无段轴）
            for index, member in members.items():
                facets = {"input_ids": rows[int(index)], "target_ids": rows[int(index)],
                          "positions": [True] * len(rows[int(index)]),
                          "seg_ids": None, "seg_names": []}
                digest = hashlib.sha256(json.dumps(
                    facets, sort_keys=True, separators=(",", ":"),
                    ensure_ascii=True).encode("ascii")).hexdigest()
                assert member["batch_sha256"] == digest, (arm, index)


def test_intervention_excludes_failed_rows_from_each_arm():
    """一行跑坏了 ⇒ 这条行**不在**任何臂的样本表里（不折叠成零、不占一个臂轴格子）。

    PY-6（缺失不折叠）+ PY-9（读数只来自真实执行）：``[3]`` 只有一个 token，
    next-token 读数造不出来 ⇒ 两条臂各出一次 RowError，该行没有任何 bundle。
    """
    runner = make_runner(ToyCausalLM())
    rows = [IDS, [3], list(reversed(IDS))]
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                  "slice": {"dim": [0, 2]}, "id": "ablate"}],
                                input_ids=rows))
    errs = errors_of(out)
    assert len(errs) == 2, errs
    assert all(e["type"] == "RowError" for e in errs), errs
    bundles = bundles_of(out)
    keys = sorted(bundles)
    assert keys == sorted("intervene.%s@r%d" % (f, i) for f in L1_FIELDS for i in (0, 2)), keys
    assert not any(key.endswith("@r1") for key in keys), keys
    for bundle in bundles.values():
        extra = bundle["caliber"]["extra"]
        assert extra["rows_evaluated"] == [0, 2]
        for arm, members in extra["samples_per_arm"].items():
            assert sorted(int(key) for key in members) == [0, 2], arm
            assert all(int(m["index"]) in (0, 2) for m in members.values()), arm
    done = out[-1]["done"]
    assert done["n_errors"] == len(errs), (done["n_errors"], errs)
    # 每条臂自己数自己跑了几个求值行：失败的行没被算进去，也没有被补零顶上
    assert done["rows_per_arm"] == {BASELINE_ARM: 2, "ablate": 2}, done["rows_per_arm"]
    assert done["n_rows"] == 2


def test_worker_intervene_emits_only_l1_keys(model):
    """PY-1 的回归锁：worker 的干预读数里不许出现 Python 算好的 L2 量名。

    这条现在钉的是**正向契约**（三条 L1 读数各自带单位 / 层级 / 轴 / 形状）
    **加上**反向契约（``intervene.nll`` / ``.entropy`` / ``.hit`` 不许回来）——
    少任一边，迁移都可能悄悄退回去。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                  "slice": {"dim": [0, 2]}}]))
    assert out[-1]["done"]["n_errors"] == 0, errors_of(out)
    bundles = assert_l1_contract(out, n_arms=2)
    assert out[-1]["done"]["readings_emitted"] == sorted(L1_FIELDS)
    for bundle in bundles.values():
        assert bundle["level"] == "l1"
        assert bundle["caliber"]["extra"]["level"] == "l1"
        assert bundle["meta"]["ir_level"] == "l1"
        assert bundle["meta"]["source"] == "readout.%s" % bundle["key"].split(".")[-1]
        # 这条读数的 L2 推导在哪几份 IR 文档上：随读数一起出门（不是事后补的）
        assert bundle["caliber"]["extra"]["ir_docs"], bundle["key"]
        assert bundle["caliber"]["extra"]["ir_docs_missing"] == []
        # meta 点名「谁来算这条量」：退役的三个 L2 名字只能出现在 IR 引用里
        assert set(bundle["meta"]["l2_by_ir"]) >= {"probe_readout_nll",
                                                  "probe_readout_entropy",
                                                  "probe_readout_top1_hit"}


# --------------------------------------------------------------------------- W1 校验
def test_empty_primitives_is_not_an_intervention(model):
    runner = make_runner(model)
    with pytest.raises(ValueError, match="不能为空"):
        runner.handle(request([]))


def test_primitives_must_be_an_array(model):
    runner = make_runner(model)
    with pytest.raises(ValueError, match="primitives 数组"):
        runner.handle(request({"module": "layers.1"}))


def test_missing_primitives_key_is_rejected(model):
    runner = make_runner(model)
    with pytest.raises(ValueError, match="primitives 数组"):
        runner.handle({"op": "intervene", "model": "toy", "input_ids": list(IDS)})


@pytest.mark.parametrize("bad", [
    {"primitive": "ablate", "slice": {"dim": [0, 2]}},                    # 缺 module
    {"module": "layers.1", "slice": {"dim": [0, 2]}},                      # 缺 primitive
    {"module": "layers.1", "primitive": "nope", "slice": {"dim": [0, 2]}},  # 原语不在表里
    {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [2, 2]}},   # lo == hi
    {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]},
     "where": "middle"},                                                       # where 非法
    {"module": "layers.1", "primitive": "scale", "slice": {"dim": [0, 2]},
     "scale": "2"},                                                            # scale 非数值
    {"module": "layers.1", "primitive": "shuffle", "slice": {"dim": [0, 2]},
     "seed": True},                                                            # seed 是 bool
    {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]},
     "layer": 1},                                                              # 未知键
])
def test_arm_shape_is_rejected_with_a_reason(model, bad):
    runner = make_runner(model)
    with pytest.raises(ValueError):
        runner.handle(request([bad]))

def test_out_of_range_slice_is_reported_not_silently_clipped(model):
    """切片越界必须是 error 行（有原因），不能裁到边界内假装干预成功。"""
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                  "slice": {"dim": [0, 99]}}]))
    errs = errors_of(out)
    assert errs, out
    assert any("越界" in str(e["message"]) for e in errs), errs
    assert out[-1]["done"]["n_errors"] >= 1


def test_duplicate_arm_labels_are_rejected(model):
    runner = make_runner(model)
    arm = {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]}}
    with pytest.raises(ValueError, match="重复"):
        runner.handle(request([arm, dict(arm)]))


# --------------------------------------------------------------------------- W2 臂轴
def test_baseline_is_first_arm_and_request_order_is_kept(model):
    runner = make_runner(model)
    out = runner.handle(request([
        {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]}},
        {"module": "layers.0", "primitive": "scale", "slice": {"dim": [3, 5]}, "scale": 0.0},
    ]))
    for field in L1_FIELDS:
        bundle = bundles_of(out)["intervene.%s" % field]
        labels = bundle["axes"]["arm"]["labels"]
        assert labels[0] == BASELINE_ARM == "baseline"
        assert labels[1] == "layers.1:ablate[0:2]"
        assert labels[2].startswith("layers.0:scale[3:5]")
        # 臂轴标签数 == 值在第 0 维上的长度（轴与形状不许各说一套）
        assert len(labels) == matrix(bundle).shape[0], (field, labels, bundle["value"]["shape"])


# --------------------------------------------------------------------------- W3 真改变
def test_ablate_actually_changes_the_readout(model):
    """ablate 之后**模型读数**必须变；这条量原来钉的是 Python 算的 nll/hit/entropy。

    PY-1 之后 worker 只回 logits/target/eval_mask ⇒ 这条义务改在 L1 上证伪：
      * ``logits`` 是模型读数 ⇒ 基线与臂必须不同；
      * ``target`` / ``eval_mask`` 来自请求、不经过被改写的模块 ⇒ 各臂必须相同
        （臂轴对齐的证据：改动只可能来自改写本身）；
      * 「行为变了」这件事仍用 NLL / 熵说清楚 ⇒ 由测试侧 oracle 算（§3.3），
        并由 ``ir/probe_readout_nll.json`` 那条 IR 路线独立算一遍（见下一条用例）。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                 "slice": {"dim": [0, 8]}}]))
    assert out[-1]["done"]["n_errors"] == 0
    assert_l1_contract(out, n_arms=2)
    logits, logits_bundle = arm_readings(out, "logits")
    assert logits[BASELINE_ARM].shape == (len(IDS), VOCAB)
    assert len(logits) == 2, list(logits)
    arm_label = "layers.1:ablate[0:8]"
    assert not np.allclose(logits[BASELINE_ARM], logits[arm_label]), arm_label
    assert logits_bundle["unit"] == "scalar"
    targets, _ = arm_readings(out, "target")
    for field in ("target", "eval_mask"):
        per_arm, bundle = arm_readings(out, field)
        assert np.array_equal(per_arm[BASELINE_ARM], per_arm[arm_label]), (field, per_arm)
        assert bundle["unit"] == L1_UNITS[field], bundle["unit"]
    nll = {arm: oracle_next_token_nll(values[None], targets[arm][None]).mean()
           for arm, values in logits.items()}
    assert not np.isclose(nll[BASELINE_ARM], nll[arm_label]), nll
    entropy = {arm: oracle_next_token_entropy(values[None]).mean()
               for arm, values in logits.items()}
    assert not np.isclose(entropy[BASELINE_ARM], entropy[arm_label]), entropy


def test_arm_nll_and_entropy_come_from_ir_not_python(model):
    """``intervene.nll`` / ``intervene.entropy`` 退役后，值由 **Rust 按 IR 公式**求。

    这条用例就是「调用方（IR 生产者）拿 L1 读数 + IR 文档 ⇒ 得到 L2」的形态：
    worker 不算，Python 侧只写文档并调唯一的 ``atlas``；结果必须与测试侧 oracle 一致。
    双向对账 ⇒ 这条测试同时证明 **L1 契约**（读数是原始 logits/target）与
    **IR 通路**（Rust 算出的逐位置 NLL / 熵与独立参照逐位一致）。
    """
    atlas_bin = os.environ.get("ATLAS_BIN") or str(ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))
    if not os.path.exists(atlas_bin):
        pytest.skip("没有 atlas 单一入口二进制（%s）⇒ IR 求值这条路没法验" % atlas_bin)
    from atlas_runtime import ir_eval

    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                 "slice": {"dim": [0, 8]}}]))
    logits, logits_bundle = arm_readings(out, "logits")
    targets, target_bundle = arm_readings(out, "target")
    arm_label = "layers.1:ablate[0:8]"
    n_positions = len(IDS) - 1        # logits[i] 预测 target[i+1] ⇒ 最后一位没有目标
    # 送进 IR 的必须是 L1 读数本体：单位按探针声明（scalar / index），worker 没换过
    assert logits_bundle["unit"] == "scalar" and target_bundle["unit"] == "index"

    def ir_nll(arm):
        rows, picked = next_token_slice(logits[arm], targets[arm])
        # 单位取自公式声明：`nll -> nll[pos]`（无量纲体打具名标签），不是猜 scalar。
        return np.asarray(ir_eval.evaluate(
            "nll", [("logits", rows.tolist(), "scalar"),
                    ("target", picked, "index")], out_unit="nll"), dtype=np.float64)

    for label in (BASELINE_ARM, arm_label):
        rows, picked = next_token_slice(logits[label], targets[label])
        want = oracle_next_token_nll(logits[label][None], targets[label][None])[0]
        got = ir_nll(label)
        assert len(picked) == got.shape[0] == want.shape[0] == n_positions, \
            (label, got.shape, want.shape)
        assert np.allclose(got, want, rtol=0, atol=1e-5), (label, got[:3], want[:3])
        ent = np.asarray([ir_eval.evaluate(
            "softmax_entropy", [("logits", row.tolist(), "scalar")],
            out_unit="nat")
            for row in rows], dtype=np.float64)
        assert np.allclose(ent, oracle_next_token_entropy(logits[label][None])[0],
                           rtol=0, atol=1e-5), label
        # 熵也必须有限（FC0 §8-1 的 log(log p) bug 就长这样）
        assert np.all(np.isfinite(ent)), (label, ent)
    # NLL 的全体均值读数同样由 Rust 求（perplexity 的基元），并与逐位读数自洽
    rows, picked = next_token_slice(logits[BASELINE_ARM], targets[BASELINE_ARM])
    mean_from_ir = float(ir_eval.evaluate(
        "nll_mean", [("logits", rows.tolist(), "scalar"), ("target", picked, "index")],
        out_unit="nll"))
    assert np.isclose(mean_from_ir, float(ir_nll(BASELINE_ARM).mean()), rtol=0, atol=1e-9)
    # 基线与臂的 IR 读数不同 ⇒ 「改写改变了行为」这条结论现在有 Rust 侧的数
    base, arm = ir_nll(BASELINE_ARM), ir_nll(arm_label)
    assert not np.allclose(base, arm), (base[:3], arm[:3])


def test_zero_scale_reproduces_the_ablate_arm(model):
    """``scale=0`` 与 ``ablate`` 在同一切片上必须给出同一个**读数**（口径自洽检查）。"""
    runner = make_runner(model)
    scaled_out = runner.handle(request([{"module": "layers.1", "primitive": "scale",
                                        "slice": {"dim": [1, 4]}, "scale": 0.0}]))
    ablated_out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                         "slice": {"dim": [1, 4]}}]))
    scaled, _ = arm_readings(scaled_out, "logits")
    ablated, _ = arm_readings(ablated_out, "logits")
    key = "layers.1:scale[1:4]:s=0.0"
    assert key in scaled, list(scaled)
    assert np.allclose(scaled[key], ablated["layers.1:ablate[1:4]"], rtol=0, atol=1e-12)


def test_where_input_arm_is_ablated_through_a_pre_hook(model):
    """``where="input"`` 必须走 pre-hook（改输入），而不是偷偷改输出。

    这条是回归锁：曾经把干预钩子一律挂成 post-hook，于是 ``where="input"``
    的臂读数与基线相同却报告 ``hook_hits>0``——只有真前向能证伪。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                 "slice": {"dim": [0, 8]}, "where": "input"}]))
    errs = errors_of(out)
    assert not errs, errs
    per_arm, bundle = arm_readings(out, "logits")
    arms = bundle["meta"]["arms"]
    assert arms[1]["hook_hits"] > 0, arms
    assert not np.allclose(per_arm[BASELINE_ARM], per_arm["layers.1:ablate[0:8]"]), per_arm


# --------------------------------------------------------------------------- W4 空转臂
def test_arm_whose_module_is_absent_becomes_missing_not_a_baseline_copy(model):
    """模块不在模型里 ⇒ 该臂是 Missing（有原因），并且**不**占臂轴一个格子。

    PY-1 之后每条 L1 读数都要齐臂轴：缺的臂不冒充基线值 ⇒ 三条读数的臂轴都只剩基线。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.7", "primitive": "ablate",
                                 "slice": {"dim": [0, 2]}}]))
    bundles = assert_l1_contract(out, n_arms=1)
    for bundle in bundles.values():
        assert bundle["axes"]["arm"]["labels"] == [BASELINE_ARM], bundle["key"]
        assert bundle["caliber"]["extra"]["n_arms_emitted"] == 1
        assert bundle["caliber"]["extra"]["n_arms"] == 2
    errs = errors_of(out)
    assert any(e["type"] == "Missing" and "layers.7" in e["message"] for e in errs), errs
    assert out[-1]["done"]["n_errors"] == 1


def test_arm_on_a_module_outside_the_forward_path_is_noop(model):
    """``unused`` 存在但不在这次前向路径上 ⇒ 钩子没触发 ⇒ 该臂被摘掉。

    错误行的名字现在叫 ``RewriteNotExecuted``：原来只管 InterventionNoop 的
    「命中 0 = 未执行」纪律推广到了**所有**改写（python/worker_receipts.py:
    ``not_executed_line``），所以这条用例的检查从「类型名」升级为
    「类型名 + 收据里的执行状态 + 臂轴里不许有它」。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "unused", "primitive": "ablate",
                                 "slice": {"dim": [0, 2]}}]))
    errs = errors_of(out)
    assert any(e["type"] == NOT_EXECUTED for e in errs), errs
    bundles = assert_l1_contract(out, n_arms=1)
    for bundle in bundles.values():
        assert bundle["axes"]["arm"]["labels"] == [BASELINE_ARM], bundle["key"]
        arms = {a["id"]: a for a in bundle["meta"]["arms"]}
        assert arms["unused:ablate[0:2]"]["hook_hits"] == 0
        assert arms["unused:ablate[0:2]"]["execution"] == "not_executed", arms
        assert bundle["caliber"]["extra"]["n_arms_not_executed"] == 1
    assert out[-1]["done"]["n_errors"] == 1
    assert out[-1]["done"]["n_rows"] == 1


# --------------------------------------------------------------------------- W5 摘钩子
def test_hooks_are_removed_after_success(model):
    before = hook_tables(model)
    runner = make_runner(model)
    runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                           "slice": {"dim": [0, 2]}},
                           {"module": "layers.0", "primitive": "shuffle",
                            "slice": {"dim": [0, 2]}, "seed": 7}]))
    assert hook_tables(model) == before


def test_hooks_are_removed_after_failure(model):
    """失败路径（切片越界）也必须摘干净钩子——否则污染同一进程的下一次前向。"""
    before = hook_tables(model)
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                 "slice": {"dim": [0, 99]}}]))
    assert errors_of(out)
    assert hook_tables(model) == before


# --------------------------------------------------------------------------- W6 口径
def test_caliber_and_provenance_come_from_the_probe(model):
    """口径与溯源由**探针自己**给；worker 只做搬运，所以聚合必须是「没有聚合」。

    以前这条钉的是 ``intervene.nll`` 的 ``mean_over_rows(mean_over_positions...)``——
    那个折叠正是 Python 侧的 L2（PY-1）。现在 L1 读数的口径义务换成：**不许折叠**
    （``none_per_arm_readings``）、``caliber.n`` 说的是臂轴上的搬运份数、
    探针自己的地址与 dtype 原样带出，其余字段（estimator / rowset / scope /
    provenance）仍旧来自探针而不是 worker 现编。
    """
    runner = make_runner(model)
    bundles = assert_l1_contract(runner.handle(request([
        {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]}}])), n_arms=2)
    for key, bundle in bundles.items():
        reading = key.split(".")[-1]
        cal = bundle["caliber"]
        assert cal["estimator"] == "atlas_runtime.probes.readout", reading
        # PY-1：worker 不做任何折叠 ⇒ 口径里必须写「没有聚合」，
        # 出现 mean_* 就是把 L2 搬回 Python。
        assert cal["aggregation"] == "none_per_arm_readings", (reading, cal["aggregation"])
        assert not cal["aggregation"].startswith("mean_over_rows"), reading
        # caliber.n 说的是臂轴上的搬运份数（每条臂一份读数），不是被折叠掉的行数
        assert cal["n"] == len(bundle["axes"]["arm"]["labels"]), (reading, cal["n"])
        assert cal["scope"] == "n/a", reading
        assert cal["rowset"] == "request:input_ids", reading
        # 探针自己的地址表与 dtype 记录不许在搬运时丢掉（PY-9 的可比性身份）
        assert cal["extra"]["read_addresses"] == ["lm_head.logits", "request.target_ids",
                                                 "request.positions", "request.seg_ids"], reading
        assert cal["extra"]["source_dtype"] == cal["extra"]["execution_receipt"]["dtype"]
        assert bundle["provenance"]["model_hash"] == "toy-hash", reading
        assert "--request" in bundle["provenance"]["script"], reading
        assert bundle["meta"]["source"] == "readout.%s" % reading, reading
        assert bundle["meta"]["primary_axis"] == "arm", reading


def test_intervene_only_reads_the_readout_probe(model):
    """明确拒绝并给原因，不是悄悄用 readout 代替。"""
    runner = make_runner(model)
    with pytest.raises(ValueError, match="readout"):
        runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                               "slice": {"dim": [0, 2]}}], probe="inner"))


# --------------------------------------------------------------------------- W7 标定
def test_calibrated_primitive_pays_one_extra_forward(model):
    """需要标定的原语多算一次前向 ⇒ 成本进**执行收据**，标定来源如实记下。

    ``caliber.extra.forward_cost`` 是旧 worker 的字段；PY-9 之后成本账在
    ``caliber.extra.execution_receipt.n_forward``（唯一来源 = ExecutionCost 收据），
    标定来源在 ``caliber.extra.rewrites`` / ``meta.arms`` 里按臂记。
    """
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "project_out",
                                 "slice": {"dim": [0, 4]}}]))
    bundles = assert_l1_contract(out, n_arms=2)
    for bundle in bundles.values():
        arms = bundle["meta"]["arms"]
        assert arms[0]["calibrated"] is False and arms[0]["spec"] is None
        assert arms[1]["calibrated"] is True
        assert arms[1]["calibration_source"] == "first_eval_row", arms
        receipt = bundle["caliber"]["extra"]["execution_receipt"]
        # 1 行 × 2 臂 = 2 次求值前向，再 +1 次标定前向
        assert receipt["n_forward"] == 3, receipt
        assert receipt["ir_digest"], receipt
        assert bundle["caliber"]["extra"]["rewrites"][0]["calibrated"] is True
        assert bundle["caliber"]["extra"]["rewrites"][0]["calibration_source"] \
            == "first_eval_row"
    assert out[-1]["done"]["n_errors"] == 0
    assert out[-1]["done"]["n_forward"] == 3, out[-1]["done"]


def test_uncalibrated_primitive_pays_no_calibration_forward(model):
    runner = make_runner(model)
    bundles = assert_l1_contract(runner.handle(request([
        {"module": "layers.1", "primitive": "ablate", "slice": {"dim": [0, 2]}}])), n_arms=2)
    for bundle in bundles.values():
        assert bundle["caliber"]["extra"]["execution_receipt"]["n_forward"] == 2
        assert all(arm["calibrated"] is False for arm in bundle["meta"]["arms"])
        assert all(a["calibration_source"] is None
                   for a in bundle["caliber"]["extra"]["rewrites"])


# --------------------------------------------------------------------------- W8 单点来源
def test_needs_calibration_matches_the_direction_none_contract():
    """``needs_calibration`` 必须与「direction=None 时求值会报错」的原语集合一致。

    权威只有 ``intervention`` 一处；worker 抄一份就会漂移。
    """
    needs = {p for p in IV.PRIMITIVES if IV.needs_calibration({"primitive": p})}
    raised = set()
    base = {"module": "layers.1", "slice": {"dim": [0, 2]}}
    for prim in IV.PRIMITIVES:
        spec = dict(base, primitive=prim)
        tensor = torch.zeros(1, 3, 8)
        try:
            IV._apply_tensor(tensor, spec, None)
        except Exception as exc:
            # ``MetricError`` 原来在 ``atlas_runtime.selfdirect``（那门 Python 表达式语言
            # 已按 PY-4 删除）；现在它是 tensor_capture 的张量契约错误 —— 同一个类，
            # 只是搬了家。求值器仍只有 intervention 一处。
            from atlas_runtime.tensor_capture import MetricError
            if isinstance(exc, MetricError):
                raised.add(prim)
            else:
                raise
    assert needs == raised == set(IV.CALIBRATED_PRIMITIVES)


# --------------------------------------------------------------------------- W9 错误计数
def test_missing_l1_reading_is_counted_in_done_n_errors(model, monkeypatch):
    """FC0 §8-3 的那个 bug：缺量出了 error 行，``done.n_errors`` 却是 0。

    原来这条用例把探针改成「不产出熵」。**熵已经不是探针的产出**（PY-1 之后它是
    ``ir/probe_readout_entropy.json`` 上的 L2 计算），所以缺量义务改钉在**声明的 L1
    读数**上：这里把探针改成不产出 ``logits``，要求 —— error 行在（点名 logits）、
    缺的那条读数整体不产出（不补空 bundle）、别的读数照出、``done.n_errors`` 数得到。
    """
    import atlas_runtime.probes.readout as readout_mod

    class NoLogits(readout_mod.ReadoutProbe):
        def collect(self, ctx):
            return [b for b in super().collect(ctx) if not str(b.key).endswith(".logits")]

    monkeypatch.setattr(readout_mod, "ReadoutProbe", NoLogits)
    runner = make_runner(model)
    out = runner.handle(request([{"module": "layers.1", "primitive": "ablate",
                                 "slice": {"dim": [0, 2]}}]))
    errs = errors_of(out)
    assert any("logits" in str(e["message"]) for e in errs), errs
    assert all(e["type"] == "Missing" for e in errs), errs
    assert out[-1]["done"]["n_errors"] == len(errs) >= 1
    # 两条臂（基线 + 改写臂）各缺一次 ⇒ 两条 Missing 行，都被数到
    assert len(errs) == 2, errs
    keys = sorted(bundles_of(out))
    assert "intervene.logits" not in keys, keys          # 缺的量不产出空 bundle
    assert sorted("intervene.%s" % f for f in ("target", "eval_mask")) == keys, keys
    # 别的量照出，且仍然是 L1 契约（缺一个量不会把整条链降级）
    for bundle in bundles_of(out).values():
        assert bundle["level"] == "l1"
    for retired in RETIRED_L2_KEYS:
        assert retired not in keys, keys


def test_error_rows_and_n_errors_never_disagree(model):
    """error 行是数据：每一行都必须被 done.n_errors 数到（不截断、不吞）。"""
    runner = make_runner(model)
    out = runner.handle(request([
        {"module": "layers.9", "primitive": "ablate", "slice": {"dim": [0, 2]}},
        {"module": "unused", "primitive": "ablate", "slice": {"dim": [0, 2]}},
    ]))
    assert len(errors_of(out)) == 2
    assert out[-1]["done"]["n_errors"] == 2
