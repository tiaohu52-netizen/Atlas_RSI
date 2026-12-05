"""schemas/ 目录必须与契约注册表对齐：不允许出现注册表里没有的 kind 快照。

判据逐条从注册表推导（不抄名单）：

1. schemas/ 里每个 atlas.<X>.schema.json 都必须能对上注册表里的契约 id：
   要么 X 是注册表的一个 kind（生成器产出的那种），要么 atlas.<X>/<N> 是注册表
   登记过的版本化契约 id（legacy artifact id，例如那份手写计划契约）。
   两样都不是就是孤儿快照（生成器不再产出、注册表也没有）⇒ 必须红。
2. 手写契约（带 $id 的那种）必须对应注册表里 state=legacy 的版本化 id，
   且文件里写死的契约 id 必须等于注册表登记的那一份（版本号不许在文件里漂）。
   生成器产出的契约没有 $id：版本由注册表决定。
"""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
RUNTIME = HERE.parent
ROOT = RUNTIME.parent
for _p in (str(RUNTIME), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.contract.generated import (  # noqa: E402
    ARTIFACT_IDS,
    ARTIFACT_ID_STATES,
    SCHEMA_IDS,
)

SCHEMA_DIR = ROOT / "schemas"
SUFFIX = ".schema.json"


def schema_files():
    return sorted(path for path in SCHEMA_DIR.glob("*" + SUFFIX))


def stem_of(path: Path) -> str:
    return path.name[len("atlas."):-len(SUFFIX)]


def declared_id(document):
    properties = document.get("properties") or {}
    field = properties.get("schema")
    if not isinstance(field, dict):
        return None
    return field.get("const")


class SchemaDirectoryRegistryCoverageTest(unittest.TestCase):
    def test_every_schema_file_maps_to_a_registered_contract_id(self) -> None:
        registered_ids = set(ARTIFACT_IDS.values())
        orphans = []
        for path in schema_files():
            stem = stem_of(path)
            if stem in SCHEMA_IDS:
                continue
            if any(value.startswith("atlas.%s/" % stem) for value in registered_ids):
                continue
            orphans.append(path.name)
        self.assertEqual(
            orphans, [],
            "schemas/ 里有注册表里没有的 kind 快照（生成器不再产出 ⇒ 孤儿快照必须删）：%s"
            % orphans)

    def test_handwritten_contract_is_a_registered_legacy_id(self) -> None:
        legacy_names = {name for (name, _version), state in ARTIFACT_ID_STATES.items()
                        if state == "legacy"}
        handwritten = []
        for path in schema_files():
            document = json.loads(path.read_text(encoding="utf-8"))
            if "$id" not in document:
                continue
            handwritten.append(path.name)
            self.assertIn(
                stem_of(path), legacy_names,
                "手写契约 %s 没有对应注册表里 state=legacy 的版本化 id（手写不等于豁免）"
                % path.name)
        self.assertTrue(handwritten, "没有任何手写契约 ⇒ 这条判据空转")

    def test_handwritten_contract_id_matches_the_registry(self) -> None:
        for path in schema_files():
            document = json.loads(path.read_text(encoding="utf-8"))
            declared = declared_id(document)
            if declared is None:
                continue
            stem = stem_of(path)
            registered = {value for value in ARTIFACT_IDS.values()
                          if value.startswith("atlas.%s/" % stem)}
            self.assertIn(
                declared, registered,
                "%s 里写死的契约 id %r 与注册表登记的不一致" % (path.name, declared))


if __name__ == "__main__":
    unittest.main()
