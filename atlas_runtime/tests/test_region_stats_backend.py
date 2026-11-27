"""RegionUnit 后端算子族（norm/mean/dot/cos/proj_norm）——经**唯一** Python 进程入口跑。

PY-8 之后 `python/backends/region_stats_backend.py` 不是进程入口：
它只是 worker 按声明的能力找到的处理函数。所以这里的调用形态与
``atlas backend run`` 一致：把一条 ``atlas.backend_request/1`` 交给
``python/atlas_worker.py`` 的 stdin，读回一条 ``atlas.backend_result/1``。

统计量不在 Python 里算（PY-1）：这些用例同时是 **Rust 公式求值 vs numpy 参考值**
的对账 —— 期望值用 numpy 独立算一遍，两边必须一致。
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file

ROOT = Path(__file__).resolve().parents[2]
WORKER = ROOT / "python" / "atlas_worker.py"

#: 每条算子的读数单位 = 它点名的公式声明的返回单位（不是这里选的）。
OPERATION_UNITS = {"norm": "scalar", "mean": "scalar", "dot": "scalar",
                   "cos": "cosine", "proj_norm": "scalar"}


def run_backend(request):
    proc = subprocess.run(
        [sys.executable, str(WORKER)],
        input=json.dumps(request),
        text=True,
        capture_output=True,
        check=True,
        env={**os.environ, "ATLAS_BACKEND_ID": "region-stats"},
    )
    return json.loads(proc.stdout)


def request(model_uri, operation):
    params = {
        "region_unit": {"schema": "atlas.region_unit/1", "id": "a",
                        "module": "a", "dim": [1, 4], "meta": {}},
        "operation": operation,
    }
    if operation in ("dot", "cos", "proj_norm"):
        params["other_region_unit"] = {
            "schema": "atlas.region_unit/1", "id": "b",
            "module": "b", "dim": [1, 4], "meta": {},
        }
    return {
        "schema": "atlas.backend_request/1",
        "backend": "region-stats",
        "quantity": "tensor.region_stats",
        "pathway": "safetensors",
        "model": {"id": "toy", "uri": model_uri, "format": "safetensors"},
        "unit": OPERATION_UNITS.get(operation, "scalar"),
        "params": params,
    }


def _toy(tmp_path):
    a = np.arange(24, dtype="float32").reshape(4, 6)
    # safetensors 只序列化连续内存；反向视图必须先物化，否则存进去的是原 stride 的字节。
    b = np.ascontiguousarray(np.arange(24, dtype="float32").reshape(4, 6)[:, ::-1])
    path = tmp_path / "tensors.safetensors"
    save_file({"a": a, "b": b}, str(path))
    return path, a[:, 1:4].astype(np.float64).reshape(-1), b[:, 1:4].astype(np.float64).reshape(-1)


def test_region_operator_family_matches_numpy(tmp_path):
    """每条算子的 Rust 公式求值与 numpy 独立参考值一致（对账，不是自证）。"""
    path, av, bv = _toy(tmp_path)
    expected = {
        "norm": float(np.linalg.norm(av)),
        "mean": float(np.mean(av)),
        "dot": float(np.sum(av * bv)),
        "cos": float(np.dot(av, bv) / (np.linalg.norm(av) * np.linalg.norm(bv))),
        "proj_norm": float(np.linalg.norm(av - (np.sum(av * bv) / np.sum(bv * bv)) * bv)),
    }
    for operation, want in expected.items():
        got = run_backend(request(str(path), operation))
        assert got["status"] == "ok", got
        assert got["unit"] == OPERATION_UNITS[operation]
        assert got["value"] == pytest.approx(want, rel=1e-12, abs=1e-12), operation
        # 读数说的是它用哪条公式算的，不是「Python 算好了」
        assert got["meta"]["level"] == "l2_from_rust_formulas"
        assert got["meta"]["computation"]


def test_region_operations_require_a_second_region(tmp_path):
    path, _av, _bv = _toy(tmp_path)
    req = request(str(path), "dot")
    del req["params"]["other_region_unit"]
    result = run_backend(req)
    assert result["status"] == "error"
    assert "other_region_unit" in result["reason"]


def test_unknown_region_operation_is_needs_backend(tmp_path):
    """没实现的操作不是「算成 0」：说清楚本后端实现了哪几条。"""
    path, _av, _bv = _toy(tmp_path)
    req = request(str(path), "norm")
    req["params"]["operation"] = "rms_of_nothing"
    result = run_backend(req)
    assert result["status"] == "needs_backend"
    assert "norm" in result["reason"]


def test_unit_mismatch_is_refused_not_converted(tmp_path):
    """请求要 scalar 而公式给 cosine ⇒ 如实报错；单位是可比性身份，不静默改写。"""
    path, _av, _bv = _toy(tmp_path)
    req = request(str(path), "cos")
    req["unit"] = "scalar"
    result = run_backend(req)
    assert result["status"] == "error"
    assert "单位" in result["reason"]
