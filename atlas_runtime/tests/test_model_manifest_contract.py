"""模型清单的契约：校验必须**真的发生**，不能按 legacy 空转。

这条链以前是断的：清单（`roles` / `n_params` / `structure`）挂着
`atlas.declaration/1` 或 `atlas.declaration/2`，而 `atlas check` 对 legacy id 明说
「没有 Rust 类型契约，未做字段级校验」；Python 侧 `check_declaration()` 又写死
按 `"declaration"` 校验 —— 那个类型除 `schema` 外全是缺省字段，怎么填都过。
两边各让一步的结果是：清单里角色少配一对、参数量写错，都不会红。

现在清单有自己的 kind（`atlas.model_manifest/1`，由 `atlas-core::ModelManifest` 生成），
Python 侧按产物自己的 schema id 反查 kind 再校验。这里钉的就是这两件事。
"""
import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BIN = Path(os.environ.get("ATLAS_BIN", ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas")))

from atlas_runtime.checks import check_declaration                 # noqa: E402
from atlas_runtime.contract.generated import artifact_id, SCHEMA_IDS  # noqa: E402


def manifest(**overrides):
    doc = {
        "schema": artifact_id("model_manifest", 1),
        "name": "SmolLM2-135M",
        "class": "LlamaForCausalLM",
        "n_params": 110_000_000,
        "n_trainable": 110_000_000,
        "n_modules": 200,
        "n_layers": 5,
        "roles": {"attn": ["layers.0.self_attn.q_proj.weight"],
                  "mlp": ["layers.0.mlp.gate_proj.weight"]},
        "role_params": {"attn": 50_000_000, "mlp": 60_000_000},
        "capabilities": {"is_moe": False, "vocab_size": 49152},
        "structure": {"layers": [{"index": 0, "params": 1_000,
                                  "blocks": {"attn": {"role": "attn", "params": 600}}}],
                      "unmapped": [], "n_unmapped": 0},
        "weight_hash": "80521b40281d6ce7",
    }
    doc.update(overrides)
    return doc


@unittest.skipIf(not BIN.is_file(), "需要 target/debug/atlas（`cargo build --bin atlas`）")
class ModelManifestContractTest(unittest.TestCase):
    def check(self, doc):
        path = Path(tempfile.mkdtemp(prefix="atlas-manifest-")) / "manifest.json"
        path.write_text(json.dumps(doc), encoding="utf-8")
        proc = subprocess.run([str(BIN), "check", str(path), "--json"],
                              text=True, capture_output=True, timeout=60)
        # 不合格是**预期结果**之一（这几条就在验违例），所以不要求退出码；
        # 报告必须仍是机器可读的 JSON，否则等于把判定藏进了退出码。
        self.assertTrue(proc.stdout.strip(), "闸门没有给出报告：" + proc.stderr)
        return json.loads(proc.stdout)

    def test_the_kind_is_registered_and_the_id_is_generated(self):
        self.assertEqual(SCHEMA_IDS["model_manifest"], "atlas.model_manifest/1")
        self.assertEqual(artifact_id("model_manifest", 1), SCHEMA_IDS["model_manifest"])

    def test_a_complete_manifest_passes_the_rust_gate_by_its_own_kind(self):
        report = self.check(manifest())
        self.assertTrue(report["ok"], json.dumps(report["checks"], ensure_ascii=False))
        names = [entry["name"] for entry in report["checks"]]
        self.assertIn("contract:model_manifest", names,
                      "清单必须按自己的 kind 做字段级校验，而不是 legacy 空转：%s" % names)
        self.assertIn("lint:model_manifest.roles_and_counts_consistent", names)

    def test_missing_required_fields_are_field_level_violations(self):
        broken = manifest()
        del broken["n_params"]
        report = self.check(broken)
        self.assertFalse(report["ok"])
        entry = [c for c in report["checks"] if c["name"] == "contract:model_manifest"][0]
        self.assertTrue(any("n_params" in str(item) for item in entry["details"]),
                        "必填字段缺失必须被点名：%s" % entry["details"])

    def test_role_and_param_maps_must_agree(self):
        broken = manifest(role_params={"attn": 50_000_000})
        report = self.check(broken)
        self.assertFalse(report["ok"])
        entry = [c for c in report["checks"]
                 if c["name"] == "lint:model_manifest.roles_and_counts_consistent"][0]
        self.assertFalse(entry["ok"])
        self.assertTrue(any("role_params 没有对应条目" in str(item) for item in entry["details"]),
                        entry["details"])

    def test_python_validation_follows_the_documents_own_kind(self):
        self.assertEqual(check_declaration(manifest()), [])
        # 清单不再走「declaration 的空 schema」：把角色表删掉必须报出来。
        self.assertTrue(check_declaration(manifest(roles={})))
        # 伪造的 schema id 不再被默认放过：没有契约就是没有契约。
        forged = manifest()
        forged["schema"] = "atlas.my_homegrown_contract/7"
        errors = check_declaration(forged)
        self.assertTrue(any("不在 Rust 注册表里" in item for item in errors), errors)


if __name__ == "__main__":
    unittest.main()
