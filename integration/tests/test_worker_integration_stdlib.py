"""Regression tests for worker wiring without a model, GPU, or third-party packages.

The real worker and condition probe are exercised; only their expensive model,
tensor, and batching boundaries are replaced with small in-memory fakes.
"""
from __future__ import annotations

import array
import base64
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[2]
WORKER_PATH = ROOT / "python" / "atlas_worker.py"
READOUT_PATH = ROOT / "atlas_runtime" / "probes" / "readout.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_worker():
    spec = importlib.util.spec_from_file_location("atlas_worker_integration_test", WORKER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class keep_loaded_modules:
    """``patch.dict(sys.modules, ...)`` 退出时会把**上下文期间新装载**的模块一并清掉。

    numpy 的 C 扩展每进程只许初始化一次：被清掉后下一次 ``import numpy`` 直接
    ``ImportError: cannot load module more than once per process``，并污染之后所有
    真正走到 ``encode_value`` 的用例。真实 worker 进程里模块装载一次就常驻；
    这里让上下文期间真正装进来的模块在退出后留在 ``sys.modules``（补丁里的替身
    模块除外——那些本来就该退场）。
    """

    def __init__(self, patched):
        self.patched = set(patched)
        self.inner = patch.dict(sys.modules, patched)

    def __enter__(self):
        self.before = set(sys.modules)
        return self.inner.__enter__()

    def __exit__(self, *exc):
        loaded = {name: sys.modules[name]
                  for name in set(sys.modules) - self.before
                  if name not in self.patched}
        outcome = self.inner.__exit__(*exc)
        for name, module in loaded.items():
            sys.modules.setdefault(name, module)
        return outcome


def contract_types():
    """真实的契约类型（Bundle / Axis / Caliber / Provenance）。

    聚合器对逐样本记录走 ``dataclasses.replace``，所以 caliber 必须是真 dataclass；
    这里不造假张量，只装运行时的数据单元。
    """
    from atlas_runtime.contract import Axis, Bundle, Caliber, Provenance
    return Axis, Bundle, Caliber, Provenance


def wire_values(bundle):
    """按协议的小端编码解回**带形状**的数值（不依赖 worker 的内部捷径）。"""
    ref = bundle["value"]
    raw = base64.b64decode(ref["data_base64"])
    code = {"i64": "q", "f64": "d", "f32": "f"}[ref["dtype"]]
    flat = list(array.array(code, raw))
    shape = list(ref["shape"])
    if len(shape) == 1:
        return flat
    if len(shape) == 2:
        d0, d1 = shape
        return [[flat[i * d1 + j] for j in range(d1)] for i in range(d0)]
    if len(shape) == 3:
        d0, d1, d2 = shape
        return [[[flat[(i * d1 + j) * d2 + k] for k in range(d2)]
                 for j in range(d1)] for i in range(d0)]
    return flat


class Tensor:
    def __init__(self, values, dtype):
        self.values = list(values)
        self.dtype = dtype
        self.shape = (1, len(self.values))

    def view(self, rows, columns):
        if rows != 1 or columns != -1:
            raise ValueError("fake only supports a single row")
        return self

    def clone(self):
        return Tensor(self.values, self.dtype)

    def tolist(self):
        return [self.values]

    def detach(self): return self
    def cpu(self): return self
    def reshape(self, _shape): return InputTensor(self.values)


class InputTensor:
    def __init__(self, values):
        self.values = values

    def detach(self): return self
    def cpu(self): return self
    def reshape(self, _shape): return self
    def tolist(self): return self.values


def fake_batch(ids, **kwargs):
    return types.SimpleNamespace(input_ids=InputTensor(ids), target_ids=InputTensor(ids),
                                 positions=InputTensor([True] * len(ids)), seg_ids=None,
                                 seg_names=[], **kwargs)


def fake_torch():
    """worker 用到的 torch 面：dtypes / tensor / zeros / ones / **CUDA 计数器探测**。

    ``worker_receipts.ExecutionCost.peak_memory_bytes`` 会问 ``torch.cuda.is_available()``
    （真 torch 在 CPU 机器上返回 False ⇒ ``peak_alloc_gib`` 是 None，不补 0）。
    替身必须照同一个面给，否则「成本收据」这一段在测试里根本走不到。
    """
    torch = types.ModuleType("torch")
    torch.long, torch.bool = "long", "bool"
    torch.tensor = lambda values, dtype, device: Tensor(values, dtype)
    torch.zeros = lambda rows, columns, dtype, device: Tensor([0] * columns, dtype)
    torch.ones = lambda rows, columns, dtype, device: Tensor([True] * columns, dtype)
    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    cuda.max_memory_allocated = lambda: 0
    torch.cuda = cuda
    return torch


class FakeRegistry:
    def __init__(self):
        self.probes = {}

    def register(self, probe):
        self.probes[probe.key] = probe


def l1_reading_bundle(probe_key: str):
    """探针替身交出**一条真的 L1 读数**（atlas_runtime 的 Bundle，不是假张量）。

    为什么必须交东西：``op=probe`` 现在的契约是「一行没有任何读数 ⇒ 整条 op 失败」
    （python/worker_op_probe.py:165 ``探针 %s 在 %d 行上没有产出任何读数``）。
    以前这条用例用异常当信道把 context 送出来，异常现在会被 op 收成 RowError，
    于是「读数有没有产出」这条真义务会把「参数有没有送到」这条被测义务挡掉。
    改法：**在测试的替身里补上 op 需要的 L1**，而不是让探针编造数据。
    """
    Axis, Bundle, Caliber, Provenance = contract_types()
    return Bundle(
        key="%s.logits" % probe_key, value=[0.5, 0.25], kind="vector", unit="scalar",
        axes={"position": Axis("position", [0, 1])},
        caliber=Caliber(estimator="atlas_runtime.probes.%s" % probe_key, rowset="sample",
                        n=2, aggregation="none", scope="n/a"),
        provenance=Provenance(script="test-worker", snapshot_id="s1"),
        meta={"ir_level": "l1"})


class CapturingRegistry(FakeRegistry):
    """记下每一行真正送进探针的 context，并交回一条 L1 读数让 op 走下去。"""

    def __init__(self, name):
        super().__init__()
        self.probes[name] = types.SimpleNamespace(available=lambda manifest: True)
        self.name = name
        self.contexts = []

    def run(self, context, only):
        self.contexts.append(context)
        return [l1_reading_bundle(self.name)]


class WorkerWiringTests(unittest.TestCase):
    def test_stdlib_ping_and_inventory_and_real_dependency_errors_share_one_worker(self):
        program = """
import importlib.abc, json, runpy, sys
class BlockNumericPackages(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname in ("numpy", "torch"):
            print("backend import " + fullname, file=sys.stderr)
            raise ModuleNotFoundError("no installed backend: " + fullname, name=fullname)
sys.meta_path.insert(0, BlockNumericPackages())
worker = runpy.run_path(sys.argv[1], run_name="isolated_atlas_worker")
raise SystemExit(worker["main"](["--device", "auto"]))
"""
        def issue(requests):
            result = subprocess.run(
                [sys.executable, "-B", "-I", "-S", "-X", "utf8", "-c", program, str(WORKER_PATH)],
                input="".join(json.dumps(row) + "\n" for row in requests),
                text=True, encoding="utf-8", errors="replace", capture_output=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return [json.loads(row) for row in result.stdout.splitlines()], result.stderr

        pings, stderr = issue([{"op": "ping"}, {"op": "unload", "model": "unused"}])
        self.assertTrue(all("done" in row for row in pings), pings)
        self.assertNotIn("backend import", stderr)
        self.assertIsNone(pings[0]["done"]["device"])
        rows, stderr = issue([{"op": "command", "list": True},
                              {"op": "param_edit", "model": "needs-torch"},
                              {"op": "ping"}])
        self.assertEqual([line for line in stderr.splitlines() if line.startswith("backend import ")],
                         ["backend import torch"])
        self.assertEqual(rows[0]["done"]["command"], "list")
        self.assertGreater(rows[0]["done"]["n_rows"], 0)
        self.assertEqual(rows[1]["error"]["type"], "MissingDependency")
        self.assertIn("torch", rows[1]["error"]["message"])
        self.assertIn("done", rows[2])
        # This adapter itself uses the stdlib. Encoding its first numeric bundle actually uses NumPy.
        rows, _ = issue([{"op": "declare", "model": "blackbox:deterministic"}])
        self.assertEqual(rows[0]["error"]["type"], "MissingDependency")
        self.assertIn("numpy", rows[0]["error"]["message"])

    def run_worker_stream(self, request):
        with tempfile.TemporaryDirectory() as workdir:
            # Ping and rejection do not use numpy; the stub exercises the real NDJSON process.
            (Path(workdir) / "numpy.py").write_text("", encoding="utf-8")
            env = os.environ.copy()
            env["PYTHONPATH"] = workdir
            env.pop("ATLAS_RUNTIME_ROOT", None)
            return subprocess.run(
                [sys.executable, "-B", str(WORKER_PATH), "--device", "cpu"],
                cwd=workdir, env=env, input=json.dumps(request) + "\n",
                text=True, capture_output=True, check=False,
            )

    def test_worker_stream_ping_returns_a_done_event(self):
        result = self.run_worker_stream({"op": "ping"})
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["done"]["n_errors"], 0)

    def test_worker_stream_reports_unimplemented_interventions(self):
        result = self.run_worker_stream({
            "op": "probe", "model": "synthetic", "probe": "readout",
            "primitives": [{"primitive": "ablate", "target": "layer.0"}],
        })
        self.assertEqual(result.returncode, 0, result.stderr)
        events = [json.loads(line) for line in result.stdout.splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["error"]["type"], "NotImplementedError")
        self.assertNotIn("done", events[0])

    def test_probe_helper_rejects_fractional_topk(self):
        from atlas_runtime.worker_probe import probe_extra
        with self.assertRaises(ValueError):
            probe_extra({"attnflow_topk": 1.5})

    def test_condition_helper_rejects_non_boolean_and_nested_arrays(self):
        from atlas_runtime.worker_probe import condition_cache
        invalid = (
            {"input_ids": [1, 2], "positions": [0, 1]},
            {"input_ids": [[1, 2]]},
        )
        with patch.dict(sys.modules, {"torch": fake_torch()}):
            for condition in invalid:
                with self.subTest(condition=condition), self.assertRaises(ValueError):
                    condition_cache({"conditions": {"C": condition}}, "cpu")

    def test_worker_rejects_interventions_it_cannot_execute(self):
        request = {"op": "probe", "model": "synthetic", "probe": "readout",
                   "primitives": [{"primitive": "ablate", "target": "layer.0"}]}
        with self.assertRaisesRegex(NotImplementedError, "primitives"):
            self.run_until_probe(request)

    def test_services_reject_interventions_even_without_dispatch(self):
        """每个 op 的**前门**都拒绝 primitives，不只是 handle() 那一层。

        ``runner.op_probe / op_declare / op_observe`` 这些方法在 worker 拆分后不存在了
        （PY-10：一个 op 一个模块，``atlas_worker.py`` 只做分派）⇒ 现在从唯一入口
        ``handle`` 进去，用「行集与装载都被设成一碰就失败」保住原来的那条义务：
        拒绝必须发生在任何模型/行访问**之前**。
        """
        worker = load_worker()
        runner = worker.Worker(types.SimpleNamespace(device="cpu", rowset="sample", cut=4))
        runner.row_source = lambda *_: self.fail("row or model access must not start")
        runner.load = lambda *_args, **_kwargs: self.fail("model access must not start")
        for op in ("probe", "declare", "observe"):
            request = {"op": op, "model": "synthetic", "probe": "readout",
                       "primitives": [{"primitive": "ablate"}]}
            with self.subTest(op=op), self.assertRaisesRegex(NotImplementedError, "primitives"):
                runner.handle(request)

    def test_declaration_does_not_invent_missing_role_parameter_counts(self):
        """角色齐了才出 ``declare.role_params``；缺一个就整条不出（不补 0，PY-6）。

        worker 拆分后 declare 走 ``worker_op_declare.op_declare``，产物是**线格式**
        bundle（值在 base64 里），所以这里按协议解回数值再看有没有出现这条量。
        """
        worker = load_worker()
        runner = worker.Worker(types.SimpleNamespace(device="cpu", snapshot_id="s1"))
        manifest = {"roles": {"attention": ["a"], "mlp": ["b"]},
                    "role_params": {"attention": 7}}
        runner.load = lambda spec, adapter="": types.SimpleNamespace(manifest=manifest)
        runner.script_line = lambda req: "test-worker"

        def declared(request):
            events = runner.handle(dict(request, op="declare"))
            return {e["bundle"]["key"]: e["bundle"] for e in events if "bundle" in e}

        by_key = declared({"model": "synthetic"})
        self.assertNotIn("declare.role_params", sorted(by_key), sorted(by_key))
        # 角色数还是出了（它是数得出来的事实），缺的那一项没有冒充
        self.assertEqual(by_key["declare.role_count"]["value"]["shape"], [2], by_key)

        manifest["role_params"]["mlp"] = 0
        by_key = declared({"model": "synthetic"})
        bundle = by_key["declare.role_params"]
        self.assertEqual(wire_values(bundle), [7.0, 0.0], bundle)
        self.assertEqual(bundle["axes"]["role"]["labels"], ["attention", "mlp"], bundle)
        self.assertEqual(bundle["unit"], "count", bundle)
        self.assertEqual(bundle["level"], "l1", bundle)

    def test_worker_finds_runtime_when_invoked_from_another_directory(self):
        program = (
            "import importlib.util, runpy, sys; "
            "runpy.run_path(sys.argv[1], run_name='worker_import_test'); "
            "spec = importlib.util.find_spec('atlas_runtime'); "
            "print(spec.origin if spec is not None else 'MISSING')"
        )
        env = os.environ.copy()
        env.pop("ATLAS_RUNTIME_ROOT", None)
        env.pop("PYTHONPATH", None)
        with tempfile.TemporaryDirectory() as workdir:
            result = subprocess.run(
                [sys.executable, "-B", "-I", "-c", program, str(WORKER_PATH)],
                cwd=workdir, env=env, text=True, capture_output=True, check=False,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(Path(result.stdout.strip()), ROOT / "atlas_runtime" / "__init__.py")

    def test_worker_keeps_explicit_runtime_root_override(self):
        program = (
            "import importlib.util, runpy, sys; "
            "runpy.run_path(sys.argv[1], run_name='worker_import_test'); "
            "spec = importlib.util.find_spec('atlas_runtime'); "
            "print(spec.origin if spec is not None else 'MISSING')"
        )
        with tempfile.TemporaryDirectory() as workdir:
            runtime = Path(workdir) / "override" / "atlas_runtime"
            runtime.mkdir(parents=True)
            (runtime / "__init__.py").write_text("", encoding="utf-8")
            (runtime / "worker_probe.py").write_text(
                "def probe_extra(req): return {}\n"
                "def condition_cache(req, device): return {}\n",
                encoding="utf-8",
            )
            # worker 的模块级导入面：atlas_worker.py 顶层就 ``from atlas_runtime.device
            # import resolve_device``。替身 runtime 必须带同名模块；resolve_device 在
            # 这条用例里不会被调用，缺它则在导入面缺模块时 fail-closed。
            (runtime / "device.py").write_text(
                "def resolve_device(name=None):\n"
                "    raise NotImplementedError('stub runtime: device resolution is not under test')\n",
                encoding="utf-8",
            )
            env = os.environ.copy()
            env.pop("PYTHONPATH", None)
            env["ATLAS_RUNTIME_ROOT"] = str(runtime.parent)
            result = subprocess.run(
                [sys.executable, "-B", "-I", "-c", program, str(WORKER_PATH)],
                cwd=workdir, env=env, text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(Path(result.stdout.strip()), runtime / "__init__.py")

    def test_attnflow_and_condition_are_registered_with_their_probes(self):
        worker = load_worker()
        base = types.ModuleType("atlas_runtime.probes.base")
        base.ProbeRegistry = FakeRegistry
        flow = types.ModuleType("atlas_runtime.probes.attn_flow")
        flow.AttnFlowProbe = type("AttnFlowProbe", (), {"key": "attnflow"})
        readout = types.ModuleType("atlas_runtime.probes.readout")
        readout.ConditionReadoutProbe = type("ConditionReadoutProbe", (), {"key": "abl"})
        modules = {
            "atlas_runtime.probes": types.ModuleType("atlas_runtime.probes"),
            "atlas_runtime.probes.base": base,
            "atlas_runtime.probes.attn_flow": flow,
            "atlas_runtime.probes.readout": readout,
        }
        # 探针类由「模块里的类自己声明 key」发现（PY-5）：这里直接替身发现结果，
        # 验证的是 build_registry 按数据登记表（worker_probe_groups.json）装配探针族。
        declared = {"attnflow": flow.AttnFlowProbe, "abl": readout.ConditionReadoutProbe}
        with patch.dict(sys.modules, modules), \
                patch.object(worker, "discovered_probe_classes", return_value=declared):
            self.assertIn("attnflow", worker.PROBE_NAMES)
            self.assertIn("condition", worker.PROBE_NAMES)
            self.assertIsInstance(worker.build_registry("attnflow").probes["attnflow"], flow.AttnFlowProbe)
            self.assertIsInstance(worker.build_registry("condition").probes["abl"], readout.ConditionReadoutProbe)

    def run_until_probe(self, request, rows=None):
        """跑一条 ``op=probe`` 请求 ⇒ ``(事件行, 装读数的替身注册表)``。

        注册表同时是**观察点**（每行送进来的 ProbeContext）和**供给点**
        （交回 L1 读数，否则 op 会在「这行没有读数」上直接失败）。
        """
        worker = load_worker()
        args = types.SimpleNamespace(device="cpu", rowset="sample", cut=4,
                                     snapshot_id="s1", guard_pct=90)
        runner = worker.Worker(args)
        runner.load = lambda spec, adapter: types.SimpleNamespace(model=object(), manifest={})
        runner.row_source = lambda rowset: types.SimpleNamespace(rows_path="test-rows")
        runner.select_rows = lambda source, wanted: rows if rows is not None else [{"id": "row-1"}]
        runner.load_tokenizer = lambda source: None
        runner.load_template = lambda source: ""
        runner.seg_names = lambda row: []
        runner.script_line = lambda req: "test-worker"
        seen = {}

        def make_registry(probe):
            reg = CapturingRegistry(probe)
            seen["registry"] = reg
            return reg

        worker.build_registry = make_registry

        batching = types.ModuleType("atlas_runtime.batching")

        class FakeBatchBuilder:
            def __init__(self, *args, **kwargs):
                self.seg_names = []

            def build(self, row, cut=0, extra=None):
                # batch.sample_id 是 op=probe 记读数身份用的（每条 bundle 都带），
                # 替身必须给：不给就是替身缺面，不是 worker 的 bug。
                return fake_batch([1, 2], sample_id=str(row.get("id") or "row-1"),
                                  extra=dict(extra or {}))

        batching.BatchBuilder = FakeBatchBuilder
        base = types.ModuleType("atlas_runtime.probes.base")

        class FakeContext:
            def __init__(self, model, manifest, batch, **kwargs):
                self.batch, self.cache = batch, {}

        base.ProbeContext = FakeContext
        base.with_value_dtype = lambda caliber, value: caliber
        jobs = types.ModuleType("atlas_runtime.jobs")
        jobs.Aggregator = type("Aggregator", (), {})

        def run_rows(rows, run_one, **kwargs):
            # 旧形态里 op=probe 经 jobs.run_rows + Aggregator 驱动每一行并跨行求均值。
            # PY-1 之后 Aggregator 的 mean_over_rows 被移除（那是 Python 侧的 L2），
            # op 自己逐行跑 ⇒ 这里不再放「没跑到行就报错」的哨兵，改由用例对着
            # registry.contexts 的数量断言「每一行都被驱动过」。
            for row in rows:
                run_one(row)

        jobs.run_rows = run_rows
        modules = {
            "atlas_runtime.batching": batching,
            "atlas_runtime.jobs": jobs,
            "atlas_runtime.probes": types.ModuleType("atlas_runtime.probes"),
            "atlas_runtime.probes.base": base,
            "torch": fake_torch(),
        }
        with keep_loaded_modules(modules):
            events = runner.handle(request)
        return events, seen.get("registry")

    def test_attention_options_reach_the_probe_batch(self):
        request = {"op": "probe", "model": "synthetic", "probe": "attnflow",
                   "attn_frame": "all", "attnflow_topk": 4}
        events, registry = self.run_until_probe(request)
        self.assertEqual(len(registry.contexts), 1, events)      # 这一行确实被驱动过
        context = registry.contexts[0]
        self.assertEqual(context.batch.extra.get("attn_frame"), "all")
        self.assertEqual(context.batch.extra.get("attnflow_topk"), 4)
        # 读数出了门（不是替身自己 return 就算）：bundle 行 + done 行
        keys = [e["bundle"]["key"] for e in events if "bundle" in e]
        self.assertEqual(keys, ["attnflow.logits"], events)
        self.assertEqual(events[-1]["done"]["n_rows"], 1, events[-1])
        self.assertEqual(events[-1]["done"]["n_errors"], 0, events[-1])

    def test_invalid_attention_options_are_rejected(self):
        for invalid in ({"attn_frame": "body"}, {"attnflow_topk": 0}, {"attnflow_topk": True}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.run_until_probe({"op": "probe", "model": "synthetic",
                                      "probe": "attnflow", **invalid})

    def test_conditions_reach_the_condition_probe(self):
        request = {"op": "probe", "model": "synthetic", "probe": "condition",
                   "conditions": {"C_empty": {"input_ids": [1, 2], "positions": [False, True]}}}
        events, registry = self.run_until_probe(request)
        self.assertEqual(len(registry.contexts), 1, events)
        condition = registry.contexts[0].cache["conditions"]["C_empty"]
        self.assertEqual(condition["input_ids"].tolist(), [[1, 2]])
        self.assertEqual(condition["target_ids"].tolist(), [[1, 2]])
        self.assertEqual(condition["seg_ids"].tolist(), [[0, 0]])
        self.assertEqual(condition["positions"].tolist(), [[False, True]])
        # 条件探针的读数同样按 L1 出门，且收据里带上**每个条件**的样本身份
        bundle = next(e["bundle"] for e in events if "bundle" in e)
        by_condition = bundle["caliber"]["extra"]["execution_receipt"]["samples_by_condition"]
        self.assertEqual(sorted(by_condition), ["C_empty"], by_condition)

    def test_condition_request_rejects_multiple_rows(self):
        request = {"op": "probe", "model": "synthetic", "probe": "condition",
                   "conditions": {"C": {"input_ids": [1, 2]}}}
        with self.assertRaises(ValueError):
            self.run_until_probe(request, rows=[{"id": "one"}, {"id": "two"}])

    def test_missing_and_misaligned_conditions_are_rejected(self):
        for conditions in ({}, {"C": {"input_ids": []}},
                           {"C": {"input_ids": [1], "target_ids": [1, 2]}}):
            with self.subTest(conditions=conditions), self.assertRaises(ValueError):
                self.run_until_probe({"op": "probe", "model": "synthetic",
                                      "probe": "condition", "conditions": conditions})


class AttnFlowRecordWiringTests(unittest.TestCase):
    """合批两条输入后，worker 出的边记录仍带原始整数 key 编号。

    回归外部审查实测缺陷：两条输入经通用聚合器后，key 位置编号被求均值
    （第 0 层 query 2 报出 1.5）。修法（第一版）：边记录按样本逐份留存
    （``@<sample_id>``）、口径写 per_sample、离散身份不进任何平均路径。
    修法（PY-1 之后，当前形态）：**所有**读数都逐行出门（``@r<行号>``，
    python/worker_op_probe.py:113），行内不再有任何 Python 折叠 ⇒ 连连续量的
    跨行均值也消失了（那是 L2，归 IR）。样本身份在 ``meta.sample_id`` /
    ``caliber.extra.token_sha256`` 上，按身份而不是按后缀名字取行。
    """

    # 两行的 key 位置刻意不同：若被平均就会出现 2.5 这种非整数编号
    KEYS = {"row-a": [[[0, 1], [2, 3]]], "row-b": [[[4, 5], [6, 7]]]}

    def make_registry(self):
        Axis, Bundle, Caliber, Provenance = contract_types()
        keys = self.KEYS

        class RecordingRegistry(FakeRegistry):
            def run(self, context, only):
                sample_id = context.batch.sample_id
                meta = {"aggregation_scope": "per_sample", "sample_id": sample_id,
                        "field_class": "discrete_identity"}
                axes = {"layer": Axis("layer", ["L0"]),
                        "query": Axis("query", ["r0:p0", "r0:p1"]),
                        "k": Axis("k", ["rank_0", "rank_1"])}
                caliber = lambda aggregation: Caliber(  # noqa: E731 - 测试替身，短元组即可
                    estimator="atlas_runtime.probes.attn_flow", rowset="sample", n=2,
                    aggregation=aggregation, scope="n/a")
                return [
                    Bundle(key="attnflow.edge_keys", value=keys[sample_id], kind="matrix",
                           unit="count", axes=axes,
                           caliber=caliber("per_sample(top2_keys_per_query)"),
                           provenance=Provenance(script="test-worker", snapshot_id="s1"),
                           meta=dict(meta)),
                    Bundle(key="attnflow.edge_weights", value=[[[0.5, 0.25], [0.5, float("nan")]]],
                           kind="matrix", unit="share",
                           axes={name: ax for name, ax in axes.items() if name != "key"},
                           caliber=caliber("per_sample(top2_keys_per_query)"),
                           provenance=Provenance(script="test-worker", snapshot_id="s1"),
                           meta=dict(meta, field_class="continuous(edge_weight)")),
                    Bundle(key="attnflow.entropy_layer",
                           value=[1.0 if sample_id == "row-a" else 2.0],
                           kind="vector", unit="nat",
                           axes={"layer": Axis("layer", ["L0"])},
                           caliber=caliber("mean_over_evaluated_positions"),
                           provenance=Provenance(script="test-worker", snapshot_id="s1"),
                           meta={}),
                ]

        return RecordingRegistry()

    def run_two_rows(self):
        worker = load_worker()
        args = types.SimpleNamespace(device="cpu", rowset="sample", cut=4,
                                     snapshot_id="s1", guard_pct=90)
        runner = worker.Worker(args)
        runner.load = lambda spec, adapter: types.SimpleNamespace(model=object(), manifest={})
        runner.row_source = lambda rowset: types.SimpleNamespace(rows_path="test-rows")
        runner.select_rows = lambda source, wanted: [{"id": "row-a"}, {"id": "row-b"}]
        runner.load_tokenizer = lambda source: None
        runner.load_template = lambda source: ""
        runner.seg_names = lambda row: []
        runner.script_line = lambda req: "test-worker"
        worker.build_registry = lambda probe: self.make_registry()

        batching = types.ModuleType("atlas_runtime.batching")

        class FakeBatchBuilder:
            def __init__(self, *args, **kwargs):
                self.seg_names = []

            def build(self, row, cut=0, extra=None):
                ids = [1, 2] if row["id"] == "row-a" else [2, 3]
                return fake_batch(ids, sample_id=row["id"], extra=dict(extra or {}))

        batching.BatchBuilder = FakeBatchBuilder
        base = types.ModuleType("atlas_runtime.probes.base")

        class FakeContext:
            def __init__(self, model, manifest, batch, **kwargs):
                self.batch, self.cache = batch, {}

        base.ProbeContext = FakeContext
        modules = {
            "atlas_runtime.batching": batching,
            "atlas_runtime.probes": types.ModuleType("atlas_runtime.probes"),
            "atlas_runtime.probes.base": base,
            "torch": fake_torch(),
        }
        with keep_loaded_modules(modules):
            return [event for event in runner.handle(
                {"op": "probe", "model": "synthetic", "probe": "attnflow"})]

    @staticmethod
    def wire_values(bundle):
        return wire_values(bundle)

    ROWS = (("row-a", 0), ("row-b", 1))

    def per_row_bundles(self, events, reading):
        """``sample_id ⇒ 该读数那一行的 bundle``；行的归属以 worker 记的为准。

        worker 的后缀是 ``@r<行号>``（python/worker_op_probe.py:113），
        样本身份在 ``meta.sample_id`` / ``caliber.extra.token_sha256`` 上，
        所以这里按**身份**取行，不把行号硬编码成样本名。
        """
        out = {}
        for event in events:
            bundle = event.get("bundle")
            if not isinstance(bundle, dict) or "key" not in bundle:
                continue                  # done / error 行不是读数
            if not bundle["key"].startswith("%s@" % reading):
                continue
            out[bundle["meta"]["sample_id"]] = bundle
        return out

    def test_batched_records_keep_original_integer_key_positions(self):
        events = self.run_two_rows()
        bundles = {event["bundle"]["key"]: event["bundle"] for event in events
                   if "bundle" in event}
        self.assertIn("attnflow.edge_keys@r0", bundles)
        self.assertIn("attnflow.edge_keys@r1", bundles)
        per_row = self.per_row_bundles(events, "attnflow.edge_keys")
        self.assertEqual(sorted(per_row), ["row-a", "row-b"], sorted(per_row))
        for sample_id in ("row-a", "row-b"):
            bundle = per_row[sample_id]
            self.assertEqual(bundle["value"]["dtype"], "i64")
            # 逐位等于该行自己的 key 位置（没有被另一行平均掉）
            self.assertEqual(self.wire_values(bundle), self.KEYS[sample_id])
            nested = self.wire_values(bundle)
            flat = [value for layer in nested for row in layer for value in row]
            self.assertTrue(all(float(value).is_integer() for value in flat), flat)
            caliber = bundle["caliber"]
            self.assertTrue(caliber["aggregation"].startswith("per_sample"), caliber)
            # 「几条份」现在由 done.n_rows 记（worker 不再跨行折叠 ⇒ 没有 n_samples 可填）
            self.assertEqual(events[-1]["done"]["n_rows"], 2, events[-1]["done"])
            self.assertEqual(bundle["meta"]["sample_id"], sample_id)
            self.assertEqual(bundle["meta"]["aggregation_scope"], "per_sample")
            self.assertEqual(caliber["extra"]["batch_identity"],
                             "sha256:atlas-probe-batch-json-v1")
            # 每行带自己的样本身份（token / batch 两条 sha256），不是合批后的某一份
            sample = caliber["extra"]["execution_receipt"]["sample"]
            self.assertEqual(sample["token_sha256"], caliber["extra"]["token_sha256"])
            self.assertEqual(len(sample["batch_sha256"]), 64)
            self.assertEqual(int(sample["index"]), int(bundle["key"].rsplit("@r", 1)[1]))
        # 两行的 batch 身份必须不同（合批不许把两份输入写成一个身份）
        digests = {b["caliber"]["extra"]["execution_receipt"]["sample"]["batch_sha256"]
                   for b in per_row.values()}
        self.assertEqual(len(digests), 2, digests)

    def test_unobserved_rank_weight_is_not_averaged_into_zero(self):
        events = self.run_two_rows()
        per_row = self.per_row_bundles(events, "attnflow.edge_weights")
        weights = self.wire_values(per_row["row-a"])
        # 未观测名次是 NaN（不是 0.0）：两行合批不会把它平均成别的数
        self.assertTrue(math.isnan(weights[0][1][1]), weights)
        self.assertEqual(weights[0][0], [0.5, 0.25], weights)

    def test_plain_quantities_stay_separate_per_row(self):
        """连续量也**不再跨行求均值**：PY-1 之后每行一条读数，折叠归 IR。

        这条用例原来钉的是 ``jobs.Aggregator`` 的 ``mean_over_rows(...)``：两行熵
        （1.0 / 2.0）被 Python 合成一条 ``[1.5]``，样本成员记在 ``samples_per_cell``。
        那个跨行均值正是设计 §3.2 PY-1 要移走的那一类量（「不访问模型、仅由已有值
        算出」），所以 worker_op_probe.py:4-6 明确把它删了。
        这里改成钉**新的成文行为**，并把原来那条缺陷（把两行混成一个数）反向钉死：
          * 每一行各出一条读数，值就是它自己的原值（1.0 / 2.0），**没有 1.5**；
          * 没有后缀的合并键不许出现；
          * 口径保持探针自己写的 ``mean_over_evaluated_positions``（行内），
            不再被 worker 包一层 ``mean_over_rows(...)``；
          * 每行带自己的样本身份（token_sha256 按行的 token 可独立复算）。
        """
        events = self.run_two_rows()
        bundles = {event["bundle"]["key"]: event["bundle"] for event in events
                   if "bundle" in event}
        self.assertNotIn("attnflow.entropy_layer", bundles, sorted(bundles))
        self.assertEqual(sorted(k for k in bundles if k.startswith("attnflow.entropy_layer")),
                         ["attnflow.entropy_layer@r0", "attnflow.entropy_layer@r1"],
                         sorted(bundles))
        per_row = self.per_row_bundles(events, "attnflow.entropy_layer")
        self.assertEqual(self.wire_values(per_row["row-a"]), [1.0], per_row["row-a"])
        self.assertEqual(self.wire_values(per_row["row-b"]), [2.0], per_row["row-b"])
        for bundle in per_row.values():
            self.assertEqual(bundle["caliber"]["aggregation"], "mean_over_evaluated_positions",
                             bundle["key"])
            self.assertNotIn("mean_over_rows", json.dumps(bundle["caliber"]), bundle["key"])
            self.assertNotIn("samples_per_cell", bundle["caliber"]["extra"], bundle["key"])
            self.assertEqual(bundle["caliber"]["n"], 2, bundle["key"])   # 行内 2 个位置
        # 样本身份可独立复算：token 序列的 json 摘要
        expected = {sample: hashlib.sha256(ids.encode("ascii")).hexdigest()
                    for sample, ids in (("row-a", "[1,2]"), ("row-b", "[2,3]"))}
        self.assertEqual({s: per_row[s]["caliber"]["extra"]["token_sha256"] for s in expected},
                         expected, per_row)
        self.assertEqual(events[-1]["done"]["n_rows"], 2, events[-1]["done"])


class ConditionRestorationTests(unittest.TestCase):
    def load_real_probe(self):
        base = types.ModuleType("atlas_runtime.probes.base")
        base.Probe = type("Probe", (), {})
        base.ProbeContext = type("ProbeContext", (), {})
        # readout.py 现在按**每条读数**记 source_dtype（PY-9：dtype 是可比性身份的一部分），
        # 所以它从 base 里 import 这个工具；替身要给同名函数，否则探针模块根本装不起来。
        # 本用例把 ReadoutProbe.collect 换掉了，这个函数不会被真调用。
        base.with_value_dtype = lambda caliber, value: caliber
        contract = types.ModuleType("atlas_runtime.contract")
        contract.Axis = contract.Caliber = contract.Provenance = object
        modules = {
            "numpy": types.ModuleType("numpy"),
            "torch": fake_torch(),
            "atlas_runtime.probes": types.ModuleType("atlas_runtime.probes"),
            "atlas_runtime.probes.base": base,
            "atlas_runtime.contract": contract,
        }
        with patch.dict(sys.modules, modules):
            spec = importlib.util.spec_from_file_location("atlas_runtime.probes.readout", READOUT_PATH)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
        return module

    def make_context(self):
        original = {name: object() for name in ("input_ids", "target_ids", "seg_ids", "positions")}
        batch = types.SimpleNamespace(**original)
        first = {name: object() for name in original}
        second = {name: object() for name in ("input_ids", "target_ids")}
        return types.SimpleNamespace(batch=batch, cache={"conditions": {"first": first, "second": second}}), original, first, second

    def test_success_restores_batch_and_does_not_leak_between_conditions(self):
        module = self.load_real_probe()
        context, original, first, second = self.make_context()
        seen = []

        def observe(_self, ctx):
            seen.append({name: getattr(ctx.batch, name) for name in original})
            return []

        with patch.object(module.ReadoutProbe, "collect", observe):
            module.ConditionReadoutProbe().collect(context)
        self.assertEqual(seen[0], first)
        self.assertEqual(seen[1], {**original, **second})
        for name, value in original.items():
            self.assertIs(getattr(context.batch, name), value, name)

    def test_exception_restores_batch(self):
        module = self.load_real_probe()
        context, original, _, _ = self.make_context()
        with patch.object(module.ReadoutProbe, "collect", side_effect=RuntimeError("model failed")):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                module.ConditionReadoutProbe().collect(context)
        for name, value in original.items():
            self.assertIs(getattr(context.batch, name), value, name)


if __name__ == "__main__":
    unittest.main()
