"""W12：虚构模型（标本）侧六份产物的契约闸。

为什么要有这个文件：`integration/tests/test_contract_generated.py` 守住的是
「Python 不自造契约 id」与「生成表不漂」。它**不**回答另一个问题——
Rust 侧登记的 schema 与 Python 实际产出的产物是不是同一个形状。

这个文件就是后半个问题的闸：现场跑一遍生产端，拿到真实产物，用生成出来的
JSON Schema 校验它。三条都必须成立：

1. 六个 kind 已在注册表里，id 与生产端写进产物的 `schema` 字段一致；
2. 生成的 schema 是闭合的（`additionalProperties: false`）——比真实产物更松的
   契约不许存在；
3. 真实产物**通过**这个 schema——比真实产物更紧的契约（会误拒合法产物）同样
   不许存在。

生产端与契约端各自独立生成，谁也不许为对方放宽：这份测试就是那个「谁也不许
放宽」的机器执行者。
"""
from __future__ import annotations

import json
import os
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCHEMA_DIR = os.path.join(ROOT, "schemas")

#: 六个 kind 与它们必须携带的契约 id。
#:
#: 这里写的是**期望值**：Rust 改了 id 或版本号时它变红，这正是人想知道的，
#: 不是第二份契约来源（真正的来源是 `atlas schema --list` 的输出）。
KINDS = {
    "fictional_model_registry": "atlas.fictional_model_registry/1",
    "fictional_model_registry_check": "atlas.fictional_model_registry_check/1",
    "fictional_model_catalogue": "atlas.fictional_model_catalogue/1",
    "fictional_model_calibration_standard": "atlas.fictional_model_calibration_standard/1",
    "fictional_model_gate": "atlas.fictional_model_gate/1",
    "instrument_certificate": "atlas.instrument_certificate/1",
}


def _artifacts():
    """现场跑一遍生产端，拿到六份真实产物。"""
    from atlas_runtime.specimens import instrument_check, registry
    return {
        "fictional_model_registry": registry.as_payload(),
        "fictional_model_registry_check": registry.self_check(),
        "fictional_model_catalogue": registry.describe(),
        "fictional_model_calibration_standard": instrument_check.build_standard(),
        "fictional_model_gate": instrument_check.run_gate(),
        "instrument_certificate": instrument_check.certificate(),
    }


def _schema(kind):
    path = os.path.join(SCHEMA_DIR, "atlas.%s.schema.json" % kind)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


class SpecimenArtifactContractTest(unittest.TestCase):
    def test_the_six_kinds_are_registered_with_the_expected_ids(self):
        from atlas_runtime.contract.generated import SCHEMA_IDS
        for kind, schema_id in KINDS.items():
            self.assertIn(
                kind, SCHEMA_IDS,
                "kind %r 没进 Rust 注册表（Python 侧查 schema_id 会 KeyError）" % kind,
            )
            self.assertEqual(
                SCHEMA_IDS[kind], schema_id,
                "kind %r 的契约 id 变了：期望 %r，实际 %r" % (kind, schema_id, SCHEMA_IDS[kind]),
            )

    def test_every_kind_has_a_closed_generated_schema(self):
        for kind in KINDS:
            path = os.path.join(SCHEMA_DIR, "atlas.%s.schema.json" % kind)
            self.assertTrue(os.path.exists(path), "缺少生成的契约 %s" % path)
            doc = _schema(kind)
            self.assertNotIn("$id", doc, "%s 读到的仍像手写副本" % kind)
            self.assertIs(
                doc.get("additionalProperties"), False,
                "%s 的 schema 允许任意附加属性：比真实产物更松" % kind,
            )
            self.assertTrue(doc.get("required"), "%s 的 schema 没有必填字段" % kind)

    def test_the_real_artifacts_pass_their_own_schema(self):
        try:
            from jsonschema import Draft202012Validator
        except Exception:  # pragma: no cover - 环境缺依赖时降级
            self.skipTest("没有 jsonschema；装不上就没有字段级校验")
        artifacts = _artifacts()
        for kind, schema_id in KINDS.items():
            artifact = artifacts[kind]
            self.assertEqual(
                artifact.get("schema"), schema_id,
                "%s 产物里的 schema 字段与注册表不一致" % kind,
            )
            errors = sorted(
                Draft202012Validator(_schema(kind)).iter_errors(artifact),
                key=lambda error: [str(part) for part in error.path],
            )
            self.assertEqual(
                [error.message for error in errors], [],
                "%s 的真实产物通不过自己登记的 schema（契约比产物更紧）" % kind,
            )


if __name__ == "__main__":
    unittest.main()
