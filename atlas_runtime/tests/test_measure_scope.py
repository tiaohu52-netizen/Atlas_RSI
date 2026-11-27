"""Independent checks for observation positions and invalid observations —— **L1 读数口径**。

设计 §3.2 PY-1 之后，执行器（`atlas_runtime.measure`）不再算任何派生量：
它交回**张量读数** + 「这条量由哪条 IR 公式产出」的说明。
所以这些测试钉的是：位置怎么选、取不到怎么报、dtype 与样本身份怎么记 ——
不再钉「Python 算出来的那个标量」。
"""
import os

import pytest
import torch
import torch.nn.functional as F

from atlas_runtime import ir_eval
from atlas_runtime.measure import REGISTRY, run_plan


class FixedOutputs(torch.nn.Module):
    def __init__(self, values):
        super().__init__()
        self.values = torch.tensor(values, dtype=torch.float32)
        self.tap = torch.nn.Identity()

    def forward(self, input_ids):
        return self.tap(self.values)


def measure(model, ids, quantity, positions=None, computes=None):
    plan = [{"pathway_id": "tap", "quantity": quantity, "computes": computes or quantity}]
    return run_plan(model, torch.tensor(ids), plan, eval_pos=positions)


def reading(values, quantity, pathway="tap", name="activations"):
    return values[quantity][pathway]["readings"][name]


def test_reads_the_named_positions_without_aggregating():
    """位置选择仍在求值之前，但**不做均值**：逐位置张量原样出去（PY-1）。"""
    model = FixedOutputs([[[1.0], [10.0], [100.0]]])
    for pos, expected in [([0], [[1.0]]), ([2], [[100.0]]), ([0, 2], [[1.0], [100.0]])]:
        values, missing = measure(model, [[0, 1, 2]], "mean_abs", pos)
        assert missing == []
        assert reading(values, "mean_abs").tolist() == expected


def test_next_token_readings_keep_logits_and_targets_aligned():
    """nll / top1_hit 交回 logits + target 两个读数；对齐（i 对 i+1）留给 IR。"""
    logits = [[[4, 1, 0], [0, 1, 4], [1, 4, 0]]]
    model = FixedOutputs(logits)
    ids = [[0, 1, 2]]
    for pos in ([0], [1], [0, 1]):
        values, missing = measure(model, ids, "nll", pos)
        assert not missing
        got = values["nll"]["tap"]["readings"]
        assert torch.allclose(torch.tensor(got["logits"], dtype=torch.float32),
                              torch.tensor(logits[0], dtype=torch.float32)[pos],
                              rtol=0, atol=1e-6)
        assert torch.equal(torch.as_tensor(got["target"], dtype=torch.long),
                           torch.tensor(ids[0])[torch.tensor(pos) + 1])
        assert values["nll"]["tap"]["ir_formula"], "读数必须写明这条量由哪条 IR 公式产出"
    values, missing = measure(model, ids, "nll", [2])
    assert not values and "outside" in missing[0]["reason"]


@pytest.mark.parametrize("positions", [[], [-1], [3], [0.5], [True]])
def test_invalid_positions_are_missing(positions):
    values, missing = measure(FixedOutputs([[[1], [2], [3]]]), [[0, 1, 2]], "mean_abs", positions)
    assert not values and "eval_pos" in missing[0]["reason"]


@pytest.mark.parametrize("quantity,formula,defined_row_value",
                         [("effective_rank", "coordinate_energy_effective_count", 1.0),
                          ("output_entropy", "output_entropy", 0.0)])
def test_zero_vector_is_reported_as_a_reading_not_a_folded_number(quantity, formula,
                                                                  defined_row_value):
    """零向量这一格：执行器照交 L1 读数，**不可定义性由 Rust 在折叠时判定**。

    以前这条量写着 `needs_formula`（Python 不折、Rust 也还没有公式），所以只能报缺；
    现在公式分发了（`model_math.atlas`），核对的是「折叠遇到 0 分母时不给数」：
    归一化 `x/sum(x)` 在整零行上是 `0/0`，Rust 直接判「分母为 0；比值没有定义」，
    不产出 NaN、不补 0，也不把这一行悄悄算成熵 0。
    """
    if not os.path.exists(ir_eval.ATLAS_BIN):
        pytest.skip("需要 atlas 二进制；先 cargo build --bin atlas")
    values, missing = measure(FixedOutputs([[[0, 0], [1, 0]]]), [[0, 1]], quantity)
    assert values[quantity]["tap"]["readings"]["activations"].tolist() == [[0.0, 0.0], [1.0, 0.0]]
    assert missing == [], "量已闭合：读数照交，不再报 needs_formula"
    assert values[quantity]["tap"]["ir_formula"] == formula
    returns = REGISTRY.describe(quantity)["returns"]   # 产出单位只有一个来源：契约表
    with pytest.raises(ir_eval.IrEvalError) as caught:
        ir_eval.evaluate(formula, [("x", [[0.0, 0.0], [1.0, 0.0]], "scalar"),
                                   ("floor", 1e-12, "scalar")], out_unit=returns)
    assert "分母为 0" in str(caught.value)
    # 只取非零那一行时折叠成立，且与定义一致：[1,0] ⇒ p=(1,0)，熵 H=0，exp(H)=1。
    # 两条量各钉自己那一侧的值（一个是 H，一个是 exp(H)），不共用一个「大概对」的数。
    values, missing = measure(FixedOutputs([[[0, 0], [1, 0]]]), [[0, 1]], quantity, [1])
    assert values[quantity]["tap"]["readings"]["activations"].tolist() == [[1.0, 0.0]]
    assert missing == []
    assert float(ir_eval.evaluate(formula, [("x", [[1.0, 0.0]], "scalar"),
                                   ("floor", 1e-12, "scalar")],
                                   out_unit=returns)) == defined_row_value


def test_nll_and_top1_have_an_ir_formula_and_no_python_value():
    """契约表：`formula` 必须是 `atlas formula list` 里真实存在的名字；没闭合的写清缺什么。

    散文描述（「atlas.nll / atlas.nll_mean」这种写法）不算引用 —— 名字对不对没人能查，
    IR 引用就成了装饰。逐条核对与独立参照见
    `atlas_runtime/tests/test_measure_formula_oracle.py`。
    """
    if not os.path.exists(ir_eval.ATLAS_BIN):
        pytest.skip("需要 atlas 二进制；先 cargo build --bin atlas")
    library = set(ir_eval.formula_names())
    assert REGISTRY.describe("nll")["formula"] == "nll_mean"
    assert REGISTRY.describe("logit_entropy")["formula"] == "softmax_entropy_mean"
    # top1_hit 以前是唯一「缺语言规则」的一条：现在 count_true 内核补上了，它也闭合了。
    assert REGISTRY.describe("top1_hit")["formula"] == "top1_hit"
    assert REGISTRY.describe("top1_hit")["needs_formula"] == ""
    for name in REGISTRY.names():
        cited = REGISTRY.describe(name)["formula"]
        assert cited == "" or cited in library, "%s 指向了不存在的公式 %r" % (name, cited)


def test_no_silent_batch_truncation_or_nonfinite_value():
    values, missing = measure(FixedOutputs([[[1]], [[2]]]), [[0], [1]], "mean_abs")
    assert not values and "batch size 1" in missing[0]["reason"]
    values, missing = measure(FixedOutputs([[[float('inf')]]]), [[0]], "mean_abs")
    assert not values and "non-finite" in missing[0]["reason"]


def _worker(path):
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    spec = importlib.util.spec_from_file_location("scope_worker", Path(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_runner(module, model):
    from types import SimpleNamespace

    args = SimpleNamespace(device="cpu", snapshot_id="test", rowset="", cut=0, n=2,
                           rows="", template="", tokenizer="", seg_names="")
    runner = module.Worker(args)
    runner.load = lambda *a, **kw: SimpleNamespace(model=model, manifest={})
    runner.script_line = lambda req: "test"
    return runner


def test_worker_returns_readings_with_ir_reference_and_receipt():
    import base64
    import numpy as np
    from pathlib import Path

    module = _worker(str(Path(__file__).resolve().parents[2] / "python" / "atlas_worker.py"))
    model = FixedOutputs([[[4, 1, 0], [0, 1, 4], [1, 4, 0]]])
    runner = _make_runner(module, model)
    request = {"op": "measure", "model": "test", "rowset": "test",
               "input_ids": [[0, 1, 2], [0, 1]],
               "eval_pos": [1], "seed": 7,
               "plan": {"items": [{"pathway_id": "tap", "quantity": "nll", "computes": "nll",
                                   "unit": "nll"}]}}
    out = runner.handle(request)
    bundles = [x["bundle"] for x in out if "bundle" in x]
    assert bundles, "读数 bundle 必须在场"
    logits = next(b for b in bundles if b["key"].endswith(".logits"))
    dtype = logits["value"]["dtype"]
    arr = np.frombuffer(base64.b64decode(logits["value"]["data_base64"]),
                        dtype="<f4" if dtype == "f32" else "<f8")
    assert arr.tolist() == [0.0, 1.0, 4.0]           # 位置 1 的 logits，原样读出
    assert logits["level"] == "l1"
    extra = logits["caliber"]["extra"]
    assert extra["level"] == "l1" and extra["ir_formula"] == "nll_mean"
    assert extra["source_dtype"] == "float32" and extra["device"] == "cpu"
    assert extra["eval_pos"] == [1]
    # PY-9 收据：每条读数都带 IR 摘要 / 模型摘要 / 设备 / dtype / 种子 / 命中 / 成本
    receipt = extra["execution_receipt"]
    for field in ("ir_digest", "model_digest", "device", "dtype", "seed", "hits",
                  "elapsed_sec", "n_forward", "peak_alloc_gib"):
        assert field in receipt, field
    assert receipt["n_forward"] >= 1 and receipt["seed"] == 7
    done = next(x["done"] for x in out if "done" in x)
    assert done["n_rows"] == 2 and done["level"] == "l1"
    assert done["ir_digest"], "done 行必须带 IR 文档摘要"
    assert any("outside" in x["error"]["message"] for x in out if "error" in x)


def test_worker_does_not_average_rows_into_one_number():
    """多行请求 ⇒ 每行一条读数（跨行均值是 L2，归 IR）。"""
    import base64
    import numpy as np
    from pathlib import Path

    module = _worker(str(Path(__file__).resolve().parents[2] / "python" / "atlas_worker.py"))
    model = FixedOutputs([[[1.0, 2.0]]])
    runner = _make_runner(module, model)
    out = runner.handle({"op": "measure", "model": "test", "rowset": "test",
                         "input_ids": [[0, 1], [2, 3]],
                         "plan": {"items": [{"pathway_id": "tap", "quantity": "q",
                                             "computes": "mean_abs"}]}})
    keys = sorted(x["bundle"]["key"] for x in out if "bundle" in x)
    assert keys == ["measure.q.activations@r0", "measure.q.activations@r1"], keys
    first = next(x["bundle"] for x in out if x["bundle"]["key"].endswith("@r0"))
    arr = np.frombuffer(base64.b64decode(first["value"]["data_base64"]), dtype="<f4")
    assert arr.tolist() == [1.0, 2.0]


def test_worker_refuses_same_quantity_with_different_algorithms():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "python" / "atlas_worker.py"
    module = _worker(str(path))
    with pytest.raises(ValueError, match="多个口径"):
        module.measure_qty_meta([{"quantity": "q", "computes": "nll"},
                                 {"quantity": "q", "computes": "mean_abs"}])


def test_reused_module_requires_explicit_invocation_selection():
    class Reused(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tap = torch.nn.Identity()

        def forward(self, input_ids):
            x = input_ids.float().unsqueeze(-1)
            self.tap(x)
            return self.tap(x + 5)

    values, missing = measure(Reused(), [[1, 2]], "mean_abs")
    assert not values and "multiple times" in missing[0]["reason"]
    for index, expected in [(0, [[1.0], [2.0]]), (1, [[6.0], [7.0]])]:
        plan = [{"pathway_id": "tap", "quantity": "q", "computes": "mean_abs", "invocation": index}]
        values, missing = run_plan(Reused(), torch.tensor([[1, 2]]), plan)
        assert not missing
        assert values["q"]["tap"]["readings"]["activations"].tolist() == expected


def test_duplicate_output_identity_is_rejected():
    item = {"pathway_id": "tap", "quantity": "q", "computes": "mean_abs"}
    with pytest.raises(ValueError, match="duplicate quantity/pathway"):
        run_plan(FixedOutputs([[[1], [2]]]), torch.tensor([[1, 2]]), [item, item])


def test_worker_records_actual_row_membership_not_only_counts():
    import hashlib
    import json
    from pathlib import Path
    from unittest.mock import patch

    module = _worker(str(Path(__file__).resolve().parents[2] / "python" / "atlas_worker.py"))
    runner = _make_runner(module, object())

    def fake_run_plan(model, ids, plan, eval_pos=None):
        # 两条通路各自读到一份张量，但来自**不同的输入行**。
        path = "left" if int(ids[0, 0]) == 1 else "right"
        arr = ids.detach().cpu().numpy().astype("float32")
        return ({path: {"q": {"readings": {"activations": arr}, "level": "l1",
                             "ir_formula": "", "needs_formula": "", "read": "activations"}}}, [])

    request = {"op": "measure", "model": "test", "rowset": "test",
               "input_ids": [[1, 2], [3, 4]],
               "plan": {"items": [{"pathway_id": p, "quantity": "q", "computes": "mean_abs"}
                                  for p in ("left", "right")]}}
    with patch("atlas_runtime.measure.run_plan", fake_run_plan):
        out = runner.handle(request)
    bundles = [x["bundle"] for x in out if "bundle" in x]
    assert bundles
    extras = [b["caliber"]["extra"] for b in bundles]
    digests = {e["token_sha256"] for e in extras}
    assert len(digests) == 2, "不同输入行的读数必须能分得开"
    expected = hashlib.sha256(json.dumps([1, 2], separators=(",", ":")).encode()).hexdigest()
    assert expected in digests


def test_executor_value_dtype_is_recorded_and_drives_the_reading():
    """数值 dtype 是可比性身份：口径记录的 dtype 必须就是执行器真用的那个。"""
    import numpy as np
    from pathlib import Path

    from atlas_runtime import measure

    class Float64Outputs(torch.nn.Module):
        def __init__(self, row):
            super().__init__()
            self.values = torch.tensor([row], dtype=torch.float64)
            self.tap = torch.nn.Identity()

        def forward(self, input_ids):
            return self.tap(self.values)

    # 1e-9 在 float32 里会丢掉：读数落在 1.0，证明张量真被铸成 float32 才交出。
    model = Float64Outputs([[1.0, 1e-9]])
    values, missing = measure.run_plan(model, torch.tensor([[0, 1]]),
                                       [{"pathway_id": "tap", "quantity": "q",
                                         "computes": "mean_abs"}])
    assert not missing
    got = values["q"]["tap"]["readings"]["activations"]
    assert np.asarray(got).flatten().tolist() == pytest.approx([1.0, 0.0], abs=1e-6)
    assert measure.EXECUTOR_VALUE_DTYPE == "float32"

    module = _worker(str(Path(__file__).resolve().parents[2] / "python" / "atlas_worker.py"))
    runner = _make_runner(module, FixedOutputs([[[1.0, 3.0]]]))
    out = runner.handle({"op": "measure", "model": "test", "rowset": "test",
                         "input_ids": [[0, 1]],
                         "plan": {"items": [{"pathway_id": "tap", "quantity": "q",
                                             "computes": "mean_abs"}]}})
    extra = next(x["bundle"] for x in out if "bundle" in x)["caliber"]["extra"]
    assert extra["source_dtype"] == measure.EXECUTOR_VALUE_DTYPE
    assert extra["device"] == "cpu"
