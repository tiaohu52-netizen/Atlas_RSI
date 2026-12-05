"""W17：web 组件五份契约的闸。

为什么要有这个文件：`integration/tests/test_contract_generated.py` 守住的是
「Python 不自造契约 id」与「生成表不漂」。它**不**回答另一个问题——
Rust 侧登记的 schema 与组件实际处理的产物是不是同一个形状。

这个文件就是后半个问题的闸：现场跑一遍 web 组件，拿到真实产物，
用生成出来的 JSON Schema 校验它。三条都必须成立：

1. 五个 kind 已在注册表里，id 与生产端写进产物的 `schema` 字段一致；
2. 生成的 schema 是闭合的（`additionalProperties: false`）——比真实产物更松的
   契约不许存在；
3. 真实产物**通过**这个 schema——比真实产物更紧的契约（会误拒合法产物）同样
   不许存在。

真实产物从哪来：`atlas component invoke`（不新增入口，PY-8）。

* 面板声明与两份校验报告是组件**自己产出**的：直接取操作输出。
* 缺口行与面板快照是宿主**提交给**组件的载荷（宿主那一侧的行由
  `crates/atlas-cli/src/agent/view/gaps.rs` 产出）：先让组件自己的校验器
  判定它们合法（ok=true、无违例），再要求它们通过自己登记的 schema。

生产端与契约端各自独立生成，谁也不许为对方放宽：这份测试就是那个「谁也不许
放宽」的机器执行者。
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.request

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCHEMA_DIR = os.path.join(ROOT, "schemas")
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(
    ROOT, "target", "debug", "atlas.exe" if os.name == "nt" else "atlas")

#: 五个 kind 与它们必须携带的契约 id。
#:
#: 这里写的是**期望值**：Rust 改了 id 或版本号时它变红，这正是人想知道的，
#: 不是第二份契约来源（真正的来源是 `atlas schema --list` 的输出）。
KINDS = {
    "web_panels": "atlas.web_panels/1",
    "web_gap": "atlas.web_gap/1",
    "web_gap_report": "atlas.web_gap_report/1",
    "web_snapshot": "atlas.web_snapshot/1",
    "web_snapshot_report": "atlas.web_snapshot_report/1",
}

#: 宿主提交的一行缺口（与宿主那一侧的 Gap 行同形：键恒在，没有值就是 null）。
GAP_ROW = {
    "schema": "atlas.web_gap/1",
    "source": "step",
    "subject": "任务 demo / 步骤 s1",
    "status": "needs_backend",
    "reason": "这一步需要的后端没有注册",
    "next_edge": "注册后端后重新执行这一步",
    "route": None,
    "evidence_ref": None,
}

#: 宿主提交的一份面板快照（缺失的字段写 missing 与原因，不写 0）。
SNAPSHOT = {
    "panel": "tasks",
    "fields": [
        {
            "name": "mean_nll",
            "value": None,
            "level": "L1",
            "reason": "来源没有给这个读数",
            "missing": True,
        }
    ],
    "n_forward": 0,
    "readings": [],
    "narration": {"verified": False, "evidence_digest": None},
}


def _invoke(operation, inputs):
    """现场跑一次 `atlas component invoke`，取回操作结果。"""
    request = {
        "operation": operation,
        "inputs": {
            name: {"kind": "inline", "value": {"schema": schema, "value": body}}
            for name, (schema, body) in inputs.items()
        },
    }
    with tempfile.TemporaryDirectory() as tmp:
        request_path = os.path.join(tmp, "request.json")
        output_path = os.path.join(tmp, "result.json")
        with open(request_path, "w", encoding="utf-8") as handle:
            json.dump(request, handle, ensure_ascii=False)
        proc = subprocess.run(
            [ATLAS_BIN, "component", "invoke", request_path, "--out", output_path],
            cwd=ROOT, capture_output=True, text=True,
        )
        if not os.path.exists(output_path):
            raise AssertionError(
                "组件没有产出结果（exit %d）：%s %s"
                % (proc.returncode, proc.stdout, proc.stderr)
            )
        with open(output_path, encoding="utf-8") as handle:
            return json.load(handle)


def _payload(result, operation):
    """操作结果里的载荷；组件没有 ready 就是失败，失败必须具名。"""
    if result.get("status") != "ready":
        raise AssertionError(
            "%s 没有 ready：%s" % (operation, json.dumps(result.get("issues"), ensure_ascii=False))
        )
    return (result.get("output") or {}).get("value")


def _artifacts():
    """现场跑一遍 web 组件，拿到五份真实产物。"""
    panels = _payload(_invoke("web.panels", {}), "web.panels")
    gap_report = _payload(
        _invoke("web.validate_gaps", {"gaps": (KINDS["web_gap"], [GAP_ROW])}),
        "web.validate_gaps",
    )
    snapshot_report = _payload(
        _invoke("web.validate_snapshot", {"snapshot": (KINDS["web_snapshot"], SNAPSHOT)}),
        "web.validate_snapshot",
    )
    return {
        "web_panels": panels,
        "web_gap": GAP_ROW,
        "web_gap_report": gap_report,
        "web_snapshot": SNAPSHOT,
        "web_snapshot_report": snapshot_report,
    }


def _schema(kind):
    path = os.path.join(SCHEMA_DIR, "atlas.%s.schema.json" % kind)
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _host_served_documents():
    """宿主**实际送出**的两份文档（真实 HTTP 路径，不是组件的原始输出）。

    起一个真的宿主进程（atlas agent host），按它打印的本机地址取回
    /api/panels 与 /api/assets。W17 的闸只验了组件自己的输出；宿主送出的
    那份才是产物——宿主曾往契约标识的对象里塞自己的 assets 键，于是送出的
    文档比 atlas.web_panels/1 多一个键（契约闭合，不许）。
    """
    with tempfile.TemporaryDirectory() as tmp:
        proc = subprocess.Popen(
            [ATLAS_BIN, "agent", "host", "--port", "0", "--root", tmp],
            cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        try:
            url = _host_url(proc)
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            documents = {}
            for route in ("/api/panels", "/api/assets"):
                with opener.open(url + route, timeout=30) as response:
                    documents[route] = json.loads(response.read().decode("utf-8"))
            return documents
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()


def _host_url(proc, timeout=60):
    """宿主启动后打印自己的本机地址；读不到就是启动失败（带 stderr 原话）。"""
    lines = []
    inbox = queue.Queue()

    def reader():
        for line in proc.stdout:
            inbox.put(line.strip())
        inbox.put(None)

    threading.Thread(target=reader, daemon=True).start()
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            line = inbox.get(timeout=1.0)
        except queue.Empty:
            if proc.poll() is not None:
                break
            continue
        if line is None:
            break
        if line.startswith("http://"):
            return line
        lines.append(line)
    stderr = proc.stderr.read() if proc.poll() is not None else ""
    raise AssertionError(
        "宿主没有打印本机地址（启动失败？）：%s %s" % ("\n".join(lines), stderr)
    )


class WebArtifactContractTest(unittest.TestCase):
    def setUp(self):
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("需要 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)

    def test_the_five_kinds_are_registered_with_the_expected_ids(self):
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

    def test_the_component_accepts_the_hosts_gap_row_and_snapshot(self):
        """宿主提交的两份载荷必须被组件自己的校验器判为合法。"""
        report = _payload(
            _invoke("web.validate_gaps", {"gaps": (KINDS["web_gap"], [GAP_ROW])}),
            "web.validate_gaps",
        )
        self.assertTrue(report.get("ok"), "合法的缺口行被判成有违例：%s" % report.get("violations"))
        self.assertEqual(report.get("violations"), [])
        report = _payload(
            _invoke("web.validate_snapshot", {"snapshot": (KINDS["web_snapshot"], SNAPSHOT)}),
            "web.validate_snapshot",
        )
        self.assertTrue(report.get("ok"), "合法的快照被判成有违例：%s" % report.get("violations"))
        self.assertEqual(report.get("violations"), [])

    def test_the_real_artifacts_pass_their_own_schema(self):
        try:
            from jsonschema import Draft202012Validator
        except Exception:  # pragma: no cover - 环境缺依赖时降级
            self.skipTest("没有 jsonschema；装不上就没有字段级校验")
        artifacts = _artifacts()
        for kind, schema_id in KINDS.items():
            artifact = artifacts[kind]
            declared = artifact.get("schema")
            if declared is not None:
                self.assertEqual(
                    declared, schema_id,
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

    def test_the_host_served_panels_document_passes_its_own_schema(self):
        """宿主**送出**的 panels 文档必须通过它自己登记的 schema。

        组件的原始输出通过 schema，不等于宿主送出的那份通过：宿主曾把资产清单
        塞进契约标识的对象，送出的文档因此比 atlas.web_panels/1 多一个键。资产
        清单是宿主自己的东西——它放在契约对象**旁边**（/api/assets），不许进去。
        """
        try:
            from jsonschema import Draft202012Validator
        except Exception:  # pragma: no cover - 环境缺依赖时降级
            self.skipTest("没有 jsonschema；装不上就没有字段级校验")
        documents = _host_served_documents()
        served = documents["/api/panels"]
        self.assertEqual(
            sorted(served), ["panels", "schema"],
            "宿主送出的 panels 文档带了契约以外的键：%s" % sorted(served),
        )
        self.assertEqual(served.get("schema"), KINDS["web_panels"])
        errors = sorted(
            Draft202012Validator(_schema("web_panels")).iter_errors(served),
            key=lambda error: [str(part) for part in error.path],
        )
        self.assertEqual(
            [error.message for error in errors], [],
            "宿主送出的 panels 文档通不过自己登记的 schema：%s" % served,
        )
        manifest = documents["/api/assets"]
        self.assertTrue(manifest, "资产清单必须还在：它放在契约对象旁边，不在里面")
        names = [entry.get("name") for entry in manifest]
        self.assertIn("app.js", names)


if __name__ == "__main__":
    unittest.main()
