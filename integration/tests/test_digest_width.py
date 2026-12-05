"""摘要宽度合同：承担身份、相等性与载荷寻址的摘要保持全长。

每条断言对着一个具体生产者：`ir_guard.digest` 的文档对账、多 subject 的 product
前缀、快照内容摘要、估计器定义摘要的接受侧、批次文件摘要、梯度载荷文件名。
另有一组静态门扫两个写法：带 `sha256:` 前缀后按字符切片、剥前缀后再截短——两者
都会让有效身份宽度小于宣称宽度。
"""
from __future__ import annotations

import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "python")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

PREFIXED_64 = re.compile(r"^sha256:[0-9a-f]{64}$")
BARE_64 = re.compile(r"^[0-9a-f]{64}$")

#: 本轮补丁覆盖的 Python 生产者：其中任何一处再出现定长切片即视为回归。
PRODUCERS = (
    "atlas_runtime/ir_guard.py",
    "atlas_runtime/goal_schedule.py",
    "atlas_runtime/batching.py",
    "atlas_runtime/contract/core.py",
    "python/worker_op_gradient.py",
)
PREFIX_THEN_SLICE = re.compile(r'"sha256:"\s*\+\s*.*\[:\s*[0-9]+\s*\]')
STRIP_THEN_SLICE = re.compile(r'split\(":", 1\)\[-1\]\[:\s*[0-9]+\s*\]')
FIXED_SIXTEEN = re.compile(r"hexdigest\(\)\[:16\]")


class IrGuardDigestWidthTest(unittest.TestCase):
    def test_digest_is_full_width(self) -> None:
        from atlas_runtime import ir_guard as guard
        value = guard.digest({"x": [1.0]})
        self.assertRegex(value, PREFIXED_64)
        self.assertEqual(len(value), len("sha256:") + 64)

    def test_document_meta_digests_are_full_width(self) -> None:
        from atlas_runtime import ir_guard as guard
        doc = guard.build({"x": [1.0, 2.0]}, ["mean"])
        for field_name in ("input_digest", "formula_signatures_digest"):
            with self.subTest(field=field_name):
                value = doc["meta"][field_name]
                self.assertRegex(value, PREFIXED_64)
                self.assertEqual(len(value), len("sha256:") + 64)


class SubjectProductKeyTest(unittest.TestCase):
    def test_multi_subject_product_prefix_is_full_width(self) -> None:
        from atlas_runtime.goal_schedule import _subject_key
        key = _subject_key("subject:a")
        self.assertRegex(key, BARE_64)
        self.assertNotEqual(key, _subject_key("subject:b"))


class ContractDigestWidthTest(unittest.TestCase):
    def test_snapshot_content_hash_is_full_width(self) -> None:
        from atlas_runtime.contract.core import _sha
        self.assertRegex(_sha([("k", (2,), 1.0)]), BARE_64)

    def test_estimator_digest_accepts_only_full_width_sha256(self) -> None:
        from atlas_runtime.contract.core import Caliber
        target = Caliber(estimator="e", rowset="r", n=1, aggregation="a", scope="n/a")
        rejected = ("sha256:" + "0" * 16, "sha256:deadbeef", "sha256:" + "0" * 63,
                    "sha256:" + "A" * 64)
        for value in rejected:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    target.with_estimator_digest(value)
        full = "sha256:" + "a" * 64
        self.assertEqual(target.with_estimator_digest(full).extra["estimator_digest"], full)


class BatchingFileHashTest(unittest.TestCase):
    def test_file_hash_is_full_width(self) -> None:
        from atlas_runtime import batching
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "payload.bin"
            path.write_bytes(b"atlas digest width")
            value = batching.file_hash(str(path))
        self.assertRegex(value, BARE_64)


class GradientPayloadNamingTest(unittest.TestCase):
    def test_payload_name_is_the_full_digest_body(self) -> None:
        import worker_op_gradient as gradient
        with tempfile.TemporaryDirectory() as root:
            evidence = Path(root) / "evidence.ndjson"
            with evidence.open("w", encoding="utf-8") as handle:
                row = gradient._write_vector_payload(
                    handle, "m", "row0.mb0", [1.0, 2.0], "float32", evidence)
            payload = Path(row["payload_path"])
            self.assertRegex(row["digest"], PREFIXED_64)
            self.assertEqual(payload.name, row["digest"].split(":", 1)[-1] + ".grad.bin")
            body = row["digest"].split(":", 1)[-1]
            self.assertEqual(len(body), 64)
            self.assertTrue(payload.is_file())


class SourceTruncationGateTest(unittest.TestCase):
    def _lines(self, relative: str) -> list:
        text = (ROOT / relative).read_text(encoding="utf-8")
        return [(number, line) for number, line in enumerate(text.splitlines(), 1)]

    def test_no_prefixed_digest_is_character_sliced(self) -> None:
        offenders = []
        for relative in PRODUCERS:
            offenders.extend("%s:%d: %s" % (relative, number, line.strip())
                             for number, line in self._lines(relative)
                             if PREFIX_THEN_SLICE.search(line))
        self.assertEqual(offenders, [])

    def test_no_digest_body_is_truncated_into_a_file_name(self) -> None:
        offenders = []
        for relative in PRODUCERS:
            offenders.extend("%s:%d: %s" % (relative, number, line.strip())
                             for number, line in self._lines(relative)
                             if STRIP_THEN_SLICE.search(line))
        self.assertEqual(offenders, [])

    def test_no_fixed_sixteen_hex_slice_remains(self) -> None:
        offenders = []
        for relative in PRODUCERS:
            offenders.extend("%s:%d: %s" % (relative, number, line.strip())
                             for number, line in self._lines(relative)
                             if FIXED_SIXTEEN.search(line))
        self.assertEqual(offenders, [])

    def test_contrast_report_id_strips_the_prefix_instead_of_slicing(self) -> None:
        text = (ROOT / "crates/atlas-space/src/response/contrast.rs").read_text(encoding="utf-8")
        self.assertNotIn("recipe_digest[..16", text)
        self.assertIn('trim_start_matches("sha256:")', text)

    def test_definition_digest_parser_requires_the_algorithm_width(self) -> None:
        text = (ROOT / "crates/atlas-core/src/definition.rs").read_text(encoding="utf-8")
        self.assertIn("hex.len() == width", text)
        self.assertNotIn("trimmed.starts_with(**prefix))", text)


if __name__ == "__main__":
    unittest.main()
