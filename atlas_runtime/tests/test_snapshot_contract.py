"""快照产物契约：Python 写入器 ↔ atlas-store v2 ↔ 产出闸（W11）。

背景：Python 的 `Snapshot.save()` 以前写的是「盖着 `atlas.snapshot/2` 的名、
却是 v1 的形状」（`bundles` 是键数组、sidecar 不带 `value`），于是

  * 产出闸（`api.check`）判它不合格；
  * Rust 侧读不到量（`atlas report` 静默报「没有量可报」并退出 0）。

这里钉住收口后的行为：**写入器、闸门、Rust 读路径用同一份契约**
（PROTOCOL §2 的内容寻址库布局）：

  * 清单 `bundles` 是 `{key: digest}`；digest 指到内容寻址的 sidecar；
  * sidecar 按**它自己声明的 kind** 过 schema（用 `kind_of_schema` 反查，不写死 kind）；
  * 值与 sidecar 分开存（sidecar 只带 `value.digest`）；
  * 缺 blob 必须报**具名缺失边**（`missing edge: ... reaches ...`），不许补 0；
  * 往返逐位精确；
  * 旧格式（v1 键数组）必须点名，不许判过、不许当「没有量」。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from atlas_runtime import api                                              # noqa: E402
from atlas_runtime.contract import Bundle, Caliber, Provenance, Snapshot   # noqa: E402
from atlas_runtime.schema import kind_of_schema, validate as schema_validate  # noqa: E402

CAL = dict(estimator="w11.test", rowset="rows_4", n=4,
           aggregation="mean_over_rows", scope="n/a")
DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")


def _bundle(key, value, kind="scalar"):
    return Bundle(key=key, value=value, kind=kind,
                  caliber=Caliber(**CAL),
                  provenance=Provenance(script="w11.test", model_hash="sha256:deadbeef"))


def _blob_path(root, digest):
    return os.path.join(root, "objects", str(digest)[:2], str(digest))


def _manifests(root):
    """清单的候选路径：库布局（snapshots/<id>/manifest.json）与根上的兼容别名。"""
    out = []
    snaps = os.path.join(root, "snapshots")
    if os.path.isdir(snaps):
        for name in sorted(os.listdir(snaps)):
            path = os.path.join(snaps, name, "manifest.json")
            if os.path.exists(path):
                out.append(path)
    alias = os.path.join(root, "manifest.json")
    if os.path.exists(alias):
        out.append(alias)
    return out


class SnapshotContractTest(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="w11-snapshot-")
        self.addCleanup(shutil.rmtree, self.root, True)

    # ---- helpers ----
    def _write(self, bundles, snapshot_id="snap"):
        snap = Snapshot(self.root, snapshot_id=snapshot_id, model={"name": "demo"})
        for b in bundles:
            snap.put(b)
        snap.save()
        return snap

    def _manifest(self):
        paths = _manifests(self.root)
        self.assertTrue(paths, "快照目录里没有清单")
        with open(paths[0], encoding="utf-8") as handle:
            return json.load(handle)

    def _blob(self, digest):
        path = _blob_path(self.root, digest)
        self.assertTrue(os.path.exists(path), "blob %s 不在库里" % digest)
        with open(path, "rb") as handle:
            return handle.read()

    def _sidecar(self, digest):
        return json.loads(self._blob(digest).decode("utf-8"))

    # ---- 1. 产出闸 ----
    def test_saved_snapshot_passes_the_gate(self):
        """标量 / 向量 / 矩阵各一条：写出来的目录必须过产出闸。"""
        cases = (("scalar", np.float64(0.25)),
                 ("vector", np.arange(6, dtype=np.float64)),
                 ("matrix", np.arange(12, dtype=np.float64).reshape(3, 4)))
        for kind, value in cases:
            with self.subTest(kind=kind):
                shutil.rmtree(self.root, ignore_errors=True)
                os.makedirs(self.root, exist_ok=True)
                self._write([_bundle("readout.hit", value, kind)])
                self.assertEqual(api.check(self.root), [])

    # ---- 2. 清单形状 ----
    def test_manifest_bundles_are_digests_that_resolve_to_sidecars(self):
        self._write([_bundle("readout.hit", np.float64(0.25))])
        man = self._manifest()
        self.assertEqual(man["schema"], "atlas.snapshot/2")
        bundles = man["bundles"]
        self.assertIsInstance(bundles, dict, "清单的 bundles 必须是 {key: digest} 映射")
        self.assertEqual(sorted(bundles), ["readout.hit"])
        digest = bundles["readout.hit"]
        self.assertRegex(digest, DIGEST_RE)
        sidecar = self._sidecar(digest)
        self.assertEqual(sidecar["key"], "readout.hit")

    # ---- 3. sidecar 按自己声明的 kind 过闸 ----
    def test_sidecar_validates_under_its_own_declared_kind(self):
        self._write([_bundle("readout.hit", np.float64(0.25))])
        man = self._manifest()
        sidecar = self._sidecar(man["bundles"]["readout.hit"])
        kind = kind_of_schema(str(sidecar.get("schema") or ""))
        self.assertIsNotNone(kind,
                             "sidecar 的 schema id %r 没在 Rust 注册表里 ⇒ 它没有契约"
                             % sidecar.get("schema"))
        self.assertEqual(schema_validate(kind, sidecar), [])
        # 值与 sidecar 分开存：sidecar 只带摘要，不带字节
        self.assertIn("digest", sidecar["value"])
        self.assertNotIn("data_base64", sidecar["value"])
        self.assertTrue(os.path.exists(_blob_path(self.root, sidecar["value"]["digest"])))

    # ---- 4. 写入器自查与闸门同一个契约 ----
    def test_writer_self_check_uses_the_same_contract_as_the_gate(self):
        doc = _bundle("readout.hit", np.float64(0.25)).to_dict()
        kind = kind_of_schema(str(doc.get("schema") or ""))
        self.assertIsNotNone(kind)
        self.assertEqual(schema_validate(kind, doc), [])

    # ---- 5. 往返逐位精确 ----
    def test_roundtrip_is_bit_exact(self):
        value = np.array([[1.5, -2.25], [3.125, 4.0]], dtype=np.float64)
        self._write([_bundle("readout.matrix", value, "matrix")])
        back = Snapshot.load(self.root)
        got = np.asarray(back.get("readout.matrix").value)
        self.assertTrue(np.array_equal(got, value))
        self.assertEqual(got.dtype, value.dtype)
        self.assertEqual(got.shape, value.shape)

    def test_roundtrip_keeps_integer_and_bool_values_exact(self):
        self._write([_bundle("readout.count", np.arange(4, dtype=np.int64), "vector"),
                     _bundle("readout.flag", np.bool_(True), "scalar")])
        back = Snapshot.load(self.root)
        self.assertTrue(np.array_equal(np.asarray(back.get("readout.count").value),
                                       np.arange(4, dtype=np.int64)))
        self.assertEqual(np.asarray(back.get("readout.flag").value).dtype, np.dtype(bool))
        self.assertTrue(bool(np.asarray(back.get("readout.flag").value)))

    # ---- 6. 缺失必须点名 ----
    def test_missing_value_blob_is_a_named_missing_edge(self):
        self._write([_bundle("readout.hit", np.float64(0.25))])
        man = self._manifest()
        sidecar = self._sidecar(man["bundles"]["readout.hit"])
        os.remove(_blob_path(self.root, sidecar["value"]["digest"]))
        errs = api.check(self.root)
        self.assertTrue(any("missing edge" in e for e in errs), errs)
        self.assertTrue(any("readout.hit" in e for e in errs), errs)
        with self.assertRaises(Exception) as caught:
            Snapshot.load(self.root)
        self.assertIn("missing edge", str(caught.exception))
        self.assertIn("readout.hit", str(caught.exception))

    def test_missing_sidecar_blob_is_a_named_missing_edge(self):
        self._write([_bundle("readout.hit", np.float64(0.25))])
        man = self._manifest()
        os.remove(_blob_path(self.root, man["bundles"]["readout.hit"]))
        errs = api.check(self.root)
        self.assertTrue(any("missing edge" in e for e in errs), errs)
        self.assertTrue(any("readout.hit" in e for e in errs), errs)

    def test_tampered_digest_is_named(self):
        self._write([_bundle("readout.hit", np.float64(0.25))])
        paths = _manifests(self.root)
        with open(paths[0], encoding="utf-8") as handle:
            man = json.load(handle)
        man["bundles"]["readout.hit"] = "0" * 64
        with open(paths[0], "w", encoding="utf-8") as handle:
            json.dump(man, handle)
        errs = api.check(self.root)
        self.assertTrue(any("missing edge" in e for e in errs), errs)
        self.assertTrue(any("readout.hit" in e for e in errs), errs)

    # ---- 7. 旧格式必须点名 ----
    def test_legacy_snapshot_is_named_not_silently_accepted(self):
        os.makedirs(os.path.join(self.root, "bundles"), exist_ok=True)
        with open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8") as handle:
            json.dump({"schema": "atlas.snapshot/2", "snapshot_id": "old",
                       "created": "2020-01-01T00:00:00+0000", "model": {},
                       "n_bundles": 1, "bundles": ["readout.hit"]}, handle)
        errs = api.check(self.root)
        self.assertTrue(errs, "旧格式快照必须被点名，不能判过")
        self.assertTrue(any("readout.hit" in e for e in errs), errs)
        with self.assertRaises(Exception) as caught:
            Snapshot.load(self.root)
        self.assertIn("readout.hit", str(caught.exception))

    # ---- 8. 生产写入路径不许把量全丢掉 ----
    def test_production_writer_keeps_its_bundles(self):
        from atlas_runtime.jobs import write_snapshot
        info = write_snapshot(self.root, [_bundle("readout.hit", np.float64(0.25))],
                              snapshot_id="snap", model={"name": "demo"},
                              enforce_schema=True)
        self.assertEqual(info["rejected"], [])
        self.assertEqual(info["n_bundles"], 1)
        self.assertEqual(api.check(self.root), [])


if __name__ == "__main__":
    unittest.main()
