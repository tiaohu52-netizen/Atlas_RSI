"""组件协议：Python 的形状必须过 Rust 自己的契约闸。

为什么这条测试值得存在：`atlas_runtime/channels/protocol.py` 长期是**第二份协议定义**
（自造 `atlas.capability/1` / `atlas.evidence/1` / `atlas.error_status/1`，字段名
`status` / `errors` / `value_schema` 在 Rust 类型里根本不存在）。kind id 取自生成表，
所以 PY-7 的扫描看不出问题；但拿 Rust 的 `atlas check --kind component_envelope`
去验 Python 造的信封，会报缺 `message` / `version` / `authority` / `producer` / `value`。
这里把「形状一致」变成可执行断言，双向钉：

* 现在的形状 ⇒ `atlas check` 必须通过；
* 旧的并行词汇（`status` / `errors` / `value_schema` / 自造 id）⇒ `atlas check` 必须拒绝。

没有二进制时只跑纯 Python 的那几条（与 `test_contract_generated.py` 同一套跳过约定）。
"""
import ast
import json
import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from atlas_runtime.channels.protocol import (
    CAPABILITY_CLAIM_KIND, COMPONENT_ERROR_KIND, CapabilityClaim, ChannelMessage,
    ComponentEnvelope, ComponentError, EvidenceReceipt, Port, TypedValue, ValueEnvelope,
    dumps, loads, validate,
)
from atlas_runtime.contract.generated import SCHEMA_IDS
from atlas_runtime.schema import ROOT_SCHEMA_IDS, load_root_schema, validate_root

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")))
FIXTURE = Path(__file__).parents[1] / "fixtures" / "component_protocol.json"

#: ready 那一条的值：所有字段都来自 Rust 声明。
RESULT_VALUE = ValueEnvelope("ready", TypedValue(SCHEMA_IDS["backend_result"],
                                                {"quantity": "model.perplexity",
                                                 "value": 4.5, "unit": "ratio"}))


def _envelope() -> ComponentEnvelope:
    return ComponentEnvelope(
        "worker", "1",
        ChannelMessage("adapter.worker", "m-ready-1", "probe", outputs={"result": RESULT_VALUE}),
        capabilities=[CapabilityClaim("cap-probe", "worker", "measured on this request only",
                                      operation="probe",
                                      inputs=[Port("ids", SCHEMA_IDS["value_envelope"],
                                                   "token ids to score")],
                                      output=Port("result", SCHEMA_IDS["backend_result"],
                                                  "scored readout"),
                                      evidence=["ev-run-1"])],
        evidence=[EvidenceReceipt("ev-run-1", "worker", RESULT_VALUE)])


@unittest.skipIf(not BIN.is_file(), "需要 target/debug/atlas（`cargo build --bin atlas`）")
class RustContractGateTest(unittest.TestCase):
    """Python 造的协议产物由 Rust 的闸门判定，不由 Python 自己宣布合规。"""

    def check(self, kind: str, doc: dict) -> dict:
        path = Path(tempfile.mkdtemp(prefix="atlas-protocol-")) / "artifact.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        proc = subprocess.run([str(BIN), "check", str(path), "--kind", kind, "--json"],
                              text=True, capture_output=True, timeout=60)
        return json.loads(proc.stdout)

    def test_current_shapes_pass_the_rust_gate(self):
        for kind, doc in (("channel_message", _envelope().message.to_dict()),
                          ("component_envelope", _envelope().to_dict()),
                          ("value_envelope", RESULT_VALUE.to_dict()),
                          ("evidence_receipt", EvidenceReceipt("ev-2", "worker",
                                                               RESULT_VALUE).to_dict())):
            with self.subTest(kind=kind):
                report = self.check(kind, doc)
                self.assertTrue(report["ok"], json.dumps(report["checks"], ensure_ascii=False))

    def test_the_parallel_vocabulary_is_rejected(self):
        """旧的那套字段名不是「另一种合法写法」，而是不符合契约的第二份定义。"""
        legacy = {"schema": SCHEMA_IDS["component_envelope"], "component": "worker",
                  "operation": "measure", "status": "needs_backend",
                  "errors": [{"schema": "atlas.error_status/1", "code": "missing",
                              "message": "backend result unavailable"}],
                  "capabilities": [{"schema": "atlas.capability/1", "operation": "measure",
                                    "supported": False}],
                  "output": {"schema": SCHEMA_IDS["value_envelope"],
                             "value_schema": SCHEMA_IDS["backend_result"], "status": "missing"}}
        report = self.check("component_envelope", legacy)
        self.assertFalse(report["ok"], "并行词汇不该过闸：" + json.dumps(report["checks"]))
        entry = [c for c in report["checks"] if not c["ok"]][0]
        self.assertTrue(any("message" in str(item) for item in entry["details"]),
                        "至少要指出缺 Rust 必填的 message：%s" % entry["details"])

    def test_an_inline_record_missing_its_authority_is_rejected(self):
        doc = _envelope().to_dict()
        # 手写而不是用 dataclass：`authority` 是 Rust 必填项，构造器就会拦住空串，
        # 这里要验的是「产物里少了它，闸门拒」。
        doc["capabilities"] = [{"id": "cap-x", "component": "worker", "operation": "probe"}]
        report = self.check("component_envelope", doc)
        self.assertFalse(report["ok"], json.dumps(report["checks"]))
        violations = validate_root(CAPABILITY_CLAIM_KIND, doc["capabilities"][0])
        self.assertTrue(violations, "缺 authority 的内联记录必须报违规")
        self.assertTrue(any("authority" in item for item in violations), violations)

    def test_the_cli_and_the_snapshot_agree_about_the_same_two_inline_kinds(self):
        """`capability_claim` / `component_error` 在注册表里，但**不带** schema 字段。"""
        for kind, doc in ((CAPABILITY_CLAIM_KIND, _envelope().capabilities[0].to_dict()),
                          (COMPONENT_ERROR_KIND, ComponentError("missing", "unavailable", True,
                                                                "measure.x", {"attempt": 1}).to_dict())):
            with self.subTest(kind=kind):
                self.assertNotIn("schema", doc)
                self.assertEqual(validate_root(kind, doc), [],
                                 "%s 应当通过 Rust 的契约快照" % kind)


class ComponentProtocolTest(unittest.TestCase):
    def test_root_protocol_schema_snapshots_are_present_and_validate(self):
        for kind, title in (("channel_message", "ChannelMessage"),
                            ("component_envelope", "ComponentEnvelope")):
            self.assertEqual(load_root_schema(kind)["title"], title)
        self.assertEqual(validate_root("channel_message", {
            "schema": ROOT_SCHEMA_IDS["channel_message"], "channel": "x",
            "id": "m1", "operation": "op"}), [])

    def test_fixture_round_trips_and_validates(self):
        doc = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(doc["schema"], "atlas.component_protocol_fixture/1")
        for raw in doc["messages"]:
            message = ChannelMessage.from_dict(raw)
            self.assertEqual(json.loads(dumps(message)), raw)
            self.assertEqual(validate(raw), [])
        for raw in doc["envelopes"]:
            envelope = ComponentEnvelope.from_dict(raw)
            self.assertEqual(json.loads(dumps(envelope)), raw)
            self.assertEqual(validate(raw), [])

    def test_envelope_evidence_and_capability_are_preserved_and_deterministic(self):
        envelope = _envelope()
        again = loads(dumps(envelope), ComponentEnvelope)
        self.assertEqual(again, envelope)
        self.assertEqual(dumps(envelope), dumps(again), "同一份内容必须逐字节稳定")
        self.assertEqual([claim.id for claim in again.capabilities], ["cap-probe"])
        self.assertEqual([item.id for item in again.evidence], ["ev-run-1"])

    def test_availability_states_are_the_rust_four_and_absence_is_not_null(self):
        for state in ("ready", "missing", "undetermined", "error"):
            with self.subTest(state=state):
                env = ValueEnvelope(state, None, reason="run the backend") \
                    if state != "ready" else ValueEnvelope(state, RESULT_VALUE.value)
                self.assertEqual(env.validate(), [])
                ChannelMessage("c", "m", "op", inputs={"x": env})
        self.assertTrue(ValueEnvelope("missing", RESULT_VALUE.value).validate())
        self.assertTrue(ValueEnvelope("ready").validate())
        self.assertTrue(ValueEnvelope("needs_backend").validate())
        with self.assertRaises(ValueError):
            ValueEnvelope.from_dict({"schema": SCHEMA_IDS["value_envelope"],
                                     "state": "missing",
                                     "value": {"schema": "x", "value": None}})

    def test_validation_rejects_missing_required_fields(self):
        self.assertTrue(validate({"schema": ROOT_SCHEMA_IDS["component_envelope"],
                                  "component": "worker", "version": "1"}))
        self.assertTrue(validate({"schema": "atlas.unknown/1"}))
        self.assertEqual(validate(["not", "an", "object"]), ["value_not_object"])
        with self.assertRaises(ValueError):
            ComponentEnvelope.from_dict({"schema": SCHEMA_IDS["component_envelope"],
                                         "component": "worker", "version": "1"})
        with self.assertRaises(ValueError):
            ComponentError.from_dict({"code": "missing", "message": "no retryable flag"})

    def test_the_protocol_module_invents_no_schema_ids(self):
        """PY-7 的形状侧：模块里每个 `SCHEMA_*` 都必须等于生成表里的某个 id。"""
        import atlas_runtime.channels.protocol as protocol

        generated = set(SCHEMA_IDS.values()) | set(ROOT_SCHEMA_IDS.values())
        names = [name for name in dir(protocol)
                 if name.startswith("SCHEMA_") and isinstance(getattr(protocol, name), str)]
        self.assertTrue(names)
        for name in names:
            value = getattr(protocol, name)
            self.assertIn(value, generated,
                          "%s = %r 不来自生成表：Python 又自定了一个契约 id" % (name, value))
        # 字符串**常量**里不许出现不在生成表里的 `atlas.<kind>/<version>`（散文提历史可以，
        # 写进代码就是第二个来源）—— 与 PY-7 的棘轮闸同一判据，落在协议模块自己身上。
        tree = ast.parse(Path(protocol.__file__).read_text(encoding="utf-8"))
        literals = [node.value for node in ast.walk(tree)
                    if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        stray = [text for text in literals
                 if re.fullmatch(r"atlas\.[a-z_]+/\d+", text) and text not in generated]
        self.assertEqual(stray, [], "协议模块里有自造 id：%s" % stray)


if __name__ == "__main__":
    unittest.main()
