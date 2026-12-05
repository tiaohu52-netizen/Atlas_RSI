"""Model-declared GGUF parameter/vector example.

The test uses the two local GGUFs. Tensor names, roles and shapes come from the
GGUF index; no layer number or tensor path is written here. Clover's supported
quantization is measured, Bonsai's custom PTQ1_0 stays ``needs_backend``, and a
cross-frame cosine is rejected instead of silently compared.
"""
from __future__ import annotations
import os

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from atlas_runtime import paths
from atlas_runtime.gguf_units import (
    declaration,
    first_2d_tensor,
    parameter_norm_request,
    parameter_units,
    tensor_shapes,
    vector_cos_request,
)

ROOT = Path(__file__).resolve().parents[2]
BIN = ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")


def _local_gguf(pattern: str) -> Path:
    """在 ``paths.models_dir()``（``ATLAS_MODELS_DIR`` 可覆盖）下按文件名找 GGUF。

    解析不到就 SkipTest——不写死任何账户路径，也不下载任何东西。
    """
    try:
        root = paths.models_dir()
    except paths.MissingArtifact as exc:
        raise unittest.SkipTest("没有可用的权重根：%s" % exc)
    hits = sorted(root.rglob(pattern))
    if not hits:
        raise unittest.SkipTest("权重根 %s 下没有 %s（可用 ATLAS_MODELS_DIR 指定）"
                                % (root, pattern))
    return hits[0]


def _bonsai_gguf() -> Path:
    """PTQ1_0 底座：``paths.gguf_path()`` 是它的规范解析器。"""
    try:
        return paths.gguf_path()
    except paths.MissingArtifact as exc:
        raise unittest.SkipTest(str(exc))


def run_backend(request: dict, *, expect_error: bool = False) -> dict:
    directory = Path(tempfile.mkdtemp(prefix="atlas-gguf-param-"))
    request_path = directory / "request.json"
    result_path = directory / "result.json"
    request_path.write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
    run = subprocess.run(
        [
            str(BIN),
            "backend",
            "run",
            "--dir",
            str(ROOT / "backends"),
            "--request",
            str(request_path),
            "--backend",
            "gguf-parameter",
            "--out",
            str(result_path),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if not expect_error:
        assert run.returncode == 0, f"{run.stderr}\n{run.stdout}"
    assert result_path.exists(), f"missing backend result: {run.stderr}"
    result = json.loads(result_path.read_text(encoding="utf-8"))
    checked = subprocess.run(
        [str(BIN), "check", str(result_path), "--json"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    assert checked.returncode == 0 and json.loads(checked.stdout)["ok"], checked.stdout
    return result


class GgufParameterEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clover = _local_gguf("Clover*.gguf")
        cls.bonsai = _bonsai_gguf()
        if not BIN.exists():
            raise unittest.SkipTest("build target/debug/atlas first")

    def test_declaration_is_model_derived_and_measurement_is_honest(self):
        clover = declaration(str(self.clover))
        bonsai = declaration(str(self.bonsai))
        self.assertEqual(clover["n_layers"], 40)
        self.assertEqual(clover["class"], "weights:clover_moe")
        self.assertEqual(bonsai["n_layers"], 64)
        self.assertEqual(bonsai["class"], "weights:qwen35")

        clover_unit = parameter_units(str(self.clover), ["layer0.norm-like"])[0]
        bonsai_unit = parameter_units(str(self.bonsai), ["layer0.norm-like"])[0]
        self.assertIn("blk.0.attn_norm.weight", clover_unit["region"])
        self.assertIn("blk.0.attn_norm.weight", bonsai_unit["region"])

        clover_norm = run_backend(parameter_norm_request(str(self.clover), clover_unit))
        self.assertEqual(clover_norm["status"], "ok")
        self.assertGreater(clover_norm["value"], 0.0)
        self.assertEqual(
            clover_norm["meta"]["declared_tensors"][0]["name"],
            "blk.0.attn_norm.weight",
        )

        # Bonsai's norm tensors are F32; the old GGUFReader failed on an
        # unrelated PTQ1_0 tensor before reading them. Our own reader measures
        # the declared F32 norm tensors.
        bonsai_norm = run_backend(parameter_norm_request(str(self.bonsai), bonsai_unit))
        self.assertEqual(bonsai_norm["status"], "ok", bonsai_norm)
        self.assertGreater(bonsai_norm["value"], 0.0)

        bonsai_mlp = parameter_units(str(self.bonsai), ["layer0.mlp-like"])[0]
        bonsai_tensor = first_2d_tensor(str(self.bonsai), bonsai_mlp["region"])
        self.assertIsNotNone(bonsai_tensor)
        unsupported = run_backend(
            vector_cos_request(
                str(self.bonsai), bonsai_mlp, tensor=bonsai_tensor, rows=[0, 1]
            ),
            expect_error=True,
        )
        self.assertEqual(unsupported["status"], "error")
        self.assertIn("unsupported_quant_type=143", unsupported.get("reason", ""))

    def test_vector_cos_and_cross_frame_rejection(self):
        unit = parameter_units(str(self.clover), ["layer0.mlp-like"])[0]
        tensor = first_2d_tensor(str(self.clover), unit["region"])
        self.assertIsNotNone(tensor)
        request = vector_cos_request(str(self.clover), unit, tensor=tensor, rows=[0, 1])
        result = run_backend(request)
        self.assertEqual(result["status"], "ok")
        self.assertGreaterEqual(result["value"], -1.0)
        self.assertLessEqual(result["value"], 1.0)
        self.assertIn(tensor, result["meta"]["frame"])

        shapes = tensor_shapes(str(self.clover))
        other = next(
            (
                name
                for name in unit["region"]
                if name != tensor and len(shapes.get(name, [])) == 2
            ),
            None,
        )
        self.assertIsNotNone(other)
        mismatch = run_backend(
            vector_cos_request(
                str(self.clover),
                unit,
                tensor=tensor,
                rows=[0, 1],
                other_tensor=other,
                other_rows=[0, 1],
            ),
            expect_error=True,
        )
        self.assertEqual(mismatch["status"], "error")
        self.assertIn("frame mismatch", mismatch.get("reason", ""))
