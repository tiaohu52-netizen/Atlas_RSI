#!/usr/bin/env python3
"""Python 标准源码闸（docs/DESIGN_IR_AND_PYTHON_STANDARD_20261101.md §3.3）的回归测试。

与 `test_python_structure.py` 同一纪律，作用在 PY-1..PY-10 全部规则上：

* 扫描非空、规则集完整（每条规则都真的被求值过）；
* 基线之外的新违例 → 失败（新代码不能引入新的违规文件/规则组合）；
* 基线之内计数增长 → 失败（存量违例只能减少，不能变多）；
* 基线条目必须是**当前真实**违例（禁止用过期条目掩盖已修位置）；
* PY-5 词表必须活在 JSON 数据里，闸脚本源码里不得出现模型名字面量；
* 闸作为子进程运行的退出码符合文档（0=干净，1=存在未入基线/增长的违例）。

数据文件：integration/python_standard_baseline.json（known_violations 按
(rule, path) 记录出现次数；缩小/条目消失 = 债务减少，评审后下调）。
"""
from __future__ import annotations
import os

import json
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ATLAS_BIN = Path(os.environ.get("ATLAS_BIN") or
                 ROOT / "target" / "debug" / ("atlas.exe" if os.name == "nt" else "atlas"))
BASELINE = ROOT / "integration" / "python_standard_baseline.json"
GATE = ROOT / "scripts" / "py_standard_gate.py"

EXPECTED_RULES = [
    "PY-1", "PY-2", "PY-3", "PY-4", "PY-5", "PY-6", "PY-7",
    "PY-8", "PY-9", "PY-10", "PY-10b",
]


def run_gate(report_path: Path, baseline_path: Path = BASELINE,
             root: Path = None) -> dict:
    proc = subprocess.run(
        [str(ATLAS_BIN), "tool", "py_standard_gate", "--root", str(root or ROOT),
         "--baseline", str(baseline_path), "--report", str(report_path)],
        capture_output=True, text=True, encoding="utf-8", cwd=str(ROOT),
    )
    with open(report_path, encoding="utf-8") as handle:
        return {"proc": proc, "report": json.load(handle)}


def current_counts(report: dict) -> Counter:
    c = Counter()
    for v in report["violations"]:
        c[(v["rule"], v["path"])] += 1
    return c


@unittest.skipUnless(ATLAS_BIN.exists(), "需要 atlas 二进制；先 cargo build --bin atlas")
class PythonStandardGateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.baseline = json.loads(BASELINE.read_text(encoding="utf-8"))
        cls.tmp = tempfile.TemporaryDirectory()
        out = run_gate(Path(cls.tmp.name) / "py_gate.json")
        cls.proc = out["proc"]
        cls.report = out["report"]
        cls.counts = current_counts(cls.report)
        cls.addClassCleanup(cls.tmp.cleanup)

    def test_scan_not_empty_and_rule_set_complete(self):
        self.assertGreater(len(self.report["files_scanned"]), 100,
                           "扫描结果异常：几乎没有源文件")
        self.assertEqual(self.report["rules_attempted"],
                         [r for r in EXPECTED_RULES if r != "PY-9" or self.baseline.get("py9_contracts")])
        for rule in EXPECTED_RULES:
            self.assertIn(rule, self.report["counts_by_rule"],
                          "规则 %s 没有被评估" % rule)

    def test_no_violation_outside_the_baseline(self):
        unbaselined = self.report["status"]["unbaselined"]
        self.assertFalse(
            unbaselined,
            "出现未入基线的新违例（新代码不得新增违规；修复后请下调基线而不是加条目）：%s"
            % unbaselined[:10],
        )

    def test_baseline_violations_did_not_grow(self):
        recorded = {(e["rule"], e["path"]): int(e["count"])
                    for e in self.baseline["known_violations"]}
        grown = {key: (recorded[key], self.counts[key])
                 for key in recorded
                 if self.counts.get(key, 0) > recorded[key]}
        self.assertFalse(
            grown,
            "基线内违例计数增长（存量债务只能缩小）：%s" % grown,
        )

    def test_baseline_entries_are_real_offenders(self):
        stale = self.report["status"]["stale"]
        self.assertFalse(
            stale,
            "基线条目已不再是真实违例（债务已修，应从基线删除，不许留着掩盖）：%s"
            % stale[:10],
        )

    def test_py5_vocabulary_is_data_not_code(self):
        vocab = self.baseline["py5_literals"]
        self.assertGreaterEqual(len(vocab), 40,
                                "PY-5 词表必须是基线 JSON 里的数据且覆盖现有名字")
        script_src = GATE.read_text(encoding="utf-8")
        distinctive = [t for t in vocab if len(t) >= 5]
        leaked = [t for t in distinctive if t.lower() in script_src.lower()]
        self.assertFalse(
            leaked,
            "闸脚本源码里出现了模型/模块名字面量（词表必须放 JSON）：%s" % leaked,
        )

    def test_gate_exit_codes_as_documented(self):
        # 基线反映现实时退出码为 0。
        self.assertEqual(self.proc.returncode, 0,
                         "基线干净时闸应返回 0：%s" % self.proc.stderr[:400])
        # 空基线 + 一棵**真有违例**的树 ⇒ 必须返回 1（存在未入基线违例）。
        # （真实仓库现在债为 0，所以这里造一棵带违例的树，而不是假设仓库里有。）
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "atlas_runtime").mkdir()
            (root / "atlas_runtime" / "sample.py").write_text(
                "def row(total, n):\n"
                "    rate = total / n\n"
                "    return {'rate': rate}\n", encoding="utf-8")
            fake = json.loads(json.dumps(self.baseline))
            default = run_gate(root / "diagnostics.json", root=root)
            self.assertEqual(default["proc"].returncode, 0)
            self.assertTrue(any(v["rule"] == "PY-1" for v in default["report"]["advisories"]))
            fake["enforced_rules"] = ["PY-1"]
            fake["known_violations"] = []
            fake_path = root / "empty_baseline.json"
            fake_path.write_text(json.dumps(fake), encoding="utf-8")
            out = run_gate(root / "py_gate2.json", baseline_path=fake_path, root=root)
            self.assertEqual(out["proc"].returncode, 1,
                             "有未入基线违例时闸应返回 1")
            self.assertTrue(out["report"]["status"]["unbaselined"])

    def test_py2_contract_id_lookup_is_not_a_numeric_threshold(self):
        """PY-7 的查表写法（`artifact_id("plan.run", 1)`）不得被 PY-2 当数值名单。

        版本号的整数是**契约身份**的一部分，不是策略阈值；把它当阈值会让「消除契约 id
        字面量」这件事自己制造假违例，进而诱导入们把 id 再写回字面量。真实阈值仍要抓到。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        def hits(src: str) -> list:
            return gate.scan_py_2(ast.parse(src), "sample.py", gate.VERDICT_KEYS_FALLBACK)

        lookup = '''
SCHEMA_RUN = artifact_id("plan.run", 1)


def execute(node):
    if node.get("op") == SCHEMA_RUN:
        return {"next_action": "continue"}
    return {}
'''
        threshold = '''
DELTA_MAX = 0.25


def execute(node):
    if node.get("delta") > DELTA_MAX:
        return {"next_action": "stop"}
    return {}
'''
        self.assertEqual(hits(lookup), [], "查表得到的契约 id 被误判成数值阈值名单")
        self.assertEqual([v.rule for v in hits(threshold)], ["PY-2"],
                         "真阈值必须仍然被抓到")

    def test_py1_path_join_is_not_derived_arithmetic(self):
        """`Path / "models"` 是 pathlib 拼接，不是 L2 派生量（闸门过检会逼人绕闸）。

        数值除法不可能以字符串为右操作数，所以右侧必然是字符串的 `Div` 一律不算派生算术；
        真正的数值除法仍必须被抓到。判定只看形状，不看变量名（PY-5 禁止按名字识别）。
        """
        import ast
        import re
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        pat = re.compile(gate.SHAPE_NAME_FALLBACK)

        def ops(src: str) -> list:
            return gate.py1_derived_ops(ast.parse(src).body[0].value, pat)

        self.assertEqual(ops('handover_root() / "ref" / "models"'), [])
        self.assertEqual(ops('ckpt_dir() / ("lora_step%d.pt" % step)'), [])
        self.assertEqual(ops('env / f"model_{i}.safetensors"'), [])
        self.assertEqual(ops('p / "{}.json".format(name)'), [])
        self.assertEqual(ops("total / n"), ["/"], "真除法仍然必须被 PY-1 抓到")


    def test_py1_trusts_the_declared_type_not_the_variable_name(self):
        """除数是**声明成 `str` 的形参** ⇒ 那条 `Div` 只可能是路径拼接；没声明或声明成数值 ⇒ 照抓。

        `Path / "models"` 与 `a / b` 在 AST 上是同一个 `Div`。字面量与 f-string 那一侧已经能认，
        剩下的是 `atlas_runtime/paths.py:_find_named` 这种「除数是形参」的写法：
        它的 `name: str` 就是声明。判定按声明走，不看变量名（PY-5 禁止按名字识别），
        所以声明成 `int` 或干脆不写标注的除法必须仍然被抓 —— 否则这条规则就成了绕闸的口子。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        joined = (
            "def _find_named(roots, name: str):\n"
            "    hits = []\n"
            "    for d in roots:\n"
            "        p = d / name\n"
            "        hits.append(p)\n"
            "    return hits\n"
        )
        self.assertEqual([v.evidence for v in gate.scan_py_1(ast.parse(joined), "sample.py")],
                         [], "pathlib 拼接（除数声明成 str）不该记成 L2 派生量")

        unannotated = (
            "def row(total, n):\n"
            "    rate = total / n\n"
            "    return {\"rate\": rate}\n"
        )
        self.assertEqual([v.rule for v in gate.scan_py_1(ast.parse(unannotated), "sample.py")],
                         ["PY-1"], "没声明的除数仍按数值除法处理")

        numeric_annotation = (
            "def row(total, n: int):\n"
            "    rate = total / n\n"
            "    return {\"rate\": rate}\n"
        )
        self.assertEqual([v.rule for v in gate.scan_py_1(ast.parse(numeric_annotation), "sample.py")],
                         ["PY-1"], "除数声明成数值时必须照抓：这条规则不许成为绕闸的口子")

        local_declaration = (
            "def where(base, leaf):\n"
            "    label: str = leaf\n"
            "    path = base / label\n"
            "    return path\n"
        )
        self.assertEqual(gate.scan_py_1(ast.parse(local_declaration), "sample.py"), [],
                         "函数体内声明成 str 的局部名同样算文本")

    def test_py1_module_forward_is_the_measured_model_not_a_readout(self):
        """`nn.Module` 子类的 `forward` 是**被测模型的前向本身**，不是测量读数的推导。

        桥接模块（atlas_runtime/bridges.py）的路由 softmax 流进 forward 返回值是模型
        语义，不是把 L2 派生量走私进产物。豁免判定按**声明形状**（类基类名末段是
        `Module`），不看文件、不看调用方（PY-5 禁止按名字绕闸）。反向钉死：非 Module
        类的同名方法、`op_*` 读数路径里的派生算术仍然照抓。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        model_forward = (
            "import torch\n"
            "import torch.nn as nn\n"
            "class Router(nn.Module):\n"
            "    def forward(self, logits):\n"
            "        probs = torch.nn.functional.softmax(logits, dim=-1)\n"
            "        acc = probs.sum()\n"
            "        return acc\n"
        )
        self.assertEqual([v.rule for v in gate.scan_py_1(ast.parse(model_forward), "sample.py")],
                         [], "模型前向里的派生算术是模型语义，不是读数走私")

        plain_class = (
            "class Router:\n"
            "    def forward(self, logits):\n"
            "        probs = torch.nn.functional.softmax(logits, dim=-1)\n"
            "        return probs\n"
        )
        self.assertEqual([v.rule for v in gate.scan_py_1(ast.parse(plain_class), "sample.py")],
                         ["PY-1"], "非 Module 类的同名方法没有协议语义，照抓")

        op_function = (
            "def op_measure(logits):\n"
            "    probs = torch.nn.functional.softmax(logits, dim=-1)\n"
            "    return {\"probs\": probs}\n"
        )
        self.assertEqual([v.rule for v in gate.scan_py_1(ast.parse(op_function), "sample.py")],
                         ["PY-1"], "op_* 读数路径的派生算术照抓")

    def test_py1_display_text_is_not_a_reading(self):
        """PY-1 管的是**进入产物的数值读数**；整条表达式产出文本时里面那点算术不是读数。

        人读卡片里把数换算成千/百万（`"%.1f 万" % (vs / 10000.0)`、`f"{np.mean(v):.3f}"`、
        `"x=" + str(a / b)`）不改写可比性身份：字符串既不是 bundle 的值，也不参与单位与
        估计器比较。把这类展示算式记成 L2 派生量是闸门过检 —— 它会逼人把字符串拆成变量绕闸，
        反而把真正要看的算术埋掉。反面必须成立：数值进了返回值照抓。
        """
        import ast
        import re
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        pat = re.compile(gate.SHAPE_NAME_FALLBACK)

        def ops(src: str) -> list:
            return gate.py1_derived_ops(ast.parse(src).body[0].value, pat)

        self.assertEqual(ops('"词表 %.1f 万 token" % (vs / 10000.0)'), [])
        self.assertEqual(ops('f"mean={np.mean(v):.3f}"'), [])
        self.assertEqual(ops('"x=" + str(a / b)'), [])
        self.assertEqual(ops('str(sum(xs) / len(xs))'), [])
        # 正面对照：数值读数（含被换算后放进结构体的）必须仍然被抓
        self.assertEqual(ops("total / n"), ["/"])
        self.assertEqual(ops('float(np.mean(vals))'), ["np.mean"])
        self.assertEqual(ops('{"mean": total / n}'), ["/"])
        self.assertEqual(ops("(a / b, c)"), ["/"])

    def test_py1_still_flags_a_number_that_is_also_printed(self):
        """既算成数值返回、又顺手打印 —— 打印那条可以不算，返回那条必须算。"""
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_gate as gate

        source = (
            "def row(a, b):\n"
            "    mean_loss = a / b\n"
            '    label = "mean=%.3f" % mean_loss\n'
            "    return {\"mean_loss\": mean_loss, \"label\": label}\n"
        )
        hits = gate.scan_py_1(ast.parse(source), "sample.py")
        self.assertEqual([v.rule for v in hits], ["PY-1"], [v.evidence for v in hits])
        self.assertIn("mean_loss", hits[0].evidence)

    def test_py1_module_level_string_constant_is_text(self):
        """除数是**模块级字符串常量** ⇒ 那条 `Div` 只可能是路径拼接，不是派生算术。

        `int / str` 是 TypeError，所以右侧是字符串常量的除法不可能是数值读数。
        判据是模块级字面量赋值这一**声明事实**，不是变量名（PY-5）。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        source = (
            'DEFAULT = "integration/baseline.json"\n'
            "def locate(root):\n"
            "    path = root / DEFAULT\n"
            "    return path\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(source), "sample.py"), [],
                         "模块级字符串常量做除数不该记成 L2 派生量")

        numeric = (
            'DIVISOR = 8\n'
            "def row(total):\n"
            "    rate = total / DIVISOR\n"
            "    return {'rate': rate}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(numeric), "sample.py")],
                         ["PY-1"], "模块级**数值**常量做除数仍必须照抓")

    def test_py1_display_only_name_in_return_is_not_a_reading(self):
        """只出现在 return 的字符串子表达式里的名字是展示换算，不是读数。

        `v = n / 1e8; return "%.2f 亿" % (v, unit)` 里那个 `Div` 只把数换算成给人看
        的量纲，进不了 bundle 的值。反面向下成立：同一个名字只要还作为数值出现在
        return 里（dict / list / 元组），就必须照抓。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        display_only = (
            "def human(n, unit):\n"
            "    v = n / 10000.0\n"
            '    return "%.2f %s" % (v, unit)\n'
        )
        self.assertEqual(rules.scan_py_1(ast.parse(display_only), "sample.py"), [],
                         "只用于人话格式化的换算不是读数")

        also_a_value = (
            "def human(n, unit):\n"
            "    v = n / 10000.0\n"
            '    return {"value": v, "label": "%.2f %s" % (v, unit)}\n'
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(also_a_value), "sample.py")],
                         ["PY-1"], "同一个名字还作为数值进 return 时必须照抓")

    def test_py1_class_attribute_module_call_is_not_a_derived_op(self):
        """类体里 `self.<path> = <Call>(...)` 声明的属性是子模块/对象，不是统计函数。

        `self.model.norm(x)` 是 LayerNorm 前向，把它记成 `norm` 派生量是闸门过检
        （`own_nodes` 的注释已经写明这个意图，但只处理了嵌套作用域，没处理本函数）。
        判据是「这个属性被构造出来」这一声明事实，不是属性名。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        source = (
            "class Toy(nn.Module):\n"
            "    def __init__(self):\n"
            "        self.model = nn.Module()\n"
            "        self.model.norm = nn.LayerNorm(8)\n"
            "        self.head = nn.Linear(8, 4)\n"
            "    def forward(self, x):\n"
            "        x = self.model.norm(x)\n"
            "        logits = self.head(x)\n"
            "        return logits\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(source), "sample.py"), [],
                         "子模块前向不该记成 L2 派生量")

        plain_tensor = (
            "def row(x):\n"
            "    n = x.norm()\n"
            "    return {'n': n}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(plain_tensor), "sample.py")],
                         ["PY-1"], "普通张量上的 .norm() 仍必须照抓")

    def test_py1_annotation_with_a_str_key_is_not_text(self):
        """`List[Dict[str, Any]]` 不是文本标注：它含 `str` 只是字典键的类型。

        旧实现递归进任意泛型，于是每个带 str 键的容器都被判成文本，PY-1 把这些
        名字当文本放过（假阴性）。反面向下：真的 `x: str` 仍然是文本。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        container = (
            "def row(total, n):\n"
            "    out: List[Dict[str, Any]] = []\n"
            "    rate = total / n\n"
            "    out.append(rate)\n"
            "    return out\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(container), "sample.py")],
                         ["PY-1"], "带 str 键的容器标注不该把读数名字放过")

        text_param = (
            "def join(base, leaf: str):\n"
            "    return base / leaf\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(text_param), "sample.py"), [],
                         "显式 `str` 形参仍然算文本（路径拼接）")

        optional_text = (
            "def join(base, leaf: Optional[str]):\n"
            "    return base / leaf\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(optional_text), "sample.py"), [],
                         "`Optional[str]` 仍然算文本")

        mixed_union = (
            "def row(total, n: Union[int, str]):\n"
            "    return {'rate': total / n}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(mixed_union), "sample.py")],
                         ["PY-1"], "数值/文本混合的 Union 不得当成文本放过")


    def test_py1_transform_and_presentation_sinks_are_not_readings(self):
        """只在「变换/展示槽」里消费的名字不是读数（G3/G5）。

        张量变换（`g_mean = g_sum / n` 随后 `.square()`/送进 SVD、`deq = q / 127.0
        * amax` 随后 `.view()`）与场景坐标（`dx` 只被 `round(..., 4)` 消费）、
        人读卡片（`"%.2f" % spacing`）都不进产物的数值位。反面向下：同一个名字
        只要有一处是读数使用（`float(x)`、返回结构里的数值位），照抓。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        tensor_mean = (
            "def stats(g_sum, n, x):\n"
            "    g_mean = g_sum / n\n"
            "    norm2 = float(g_mean.square().sum().item())\n"
            "    return {'norm2': norm2}\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(tensor_mean), "sample.py"), [],
                         "张量均值再取标量不是 L2 读数")

        dequant = (
            "def deq(q, amax):\n"
            "    deq = q / 127.0 * amax\n"
            "    return deq.view(-1)\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(dequant), "sample.py"), [],
                         "反量化是变换，不是读数")

        scene = (
            "def layout(k, n):\n"
            "    dx = 1.0 / max(1, n - 1)\n"
            "    return {'x': round(-0.5 + k * dx, 4)}\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(scene), "sample.py"), [],
                         "只被 round(..., 4) 消费的场景坐标不是读数")

        also_reading = (
            "def row(a, b):\n"
            "    v = a / b\n"
            "    _ = v.view(-1)\n"
            "    return {'v': v}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(also_reading), "sample.py")],
                         ["PY-1"], "同一个名字还作为数值进 return 时必须照抓")

        scalar_extract = (
            "def row(a, b):\n"
            "    v = a / b\n"
            "    return {'v': float(v)}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(scalar_extract), "sample.py")],
                         ["PY-1"], "`float(v)` 是读数使用，照抓")


    def test_py1_tensor_operands_are_transforms_not_readings(self):
        """逐元素算术打在张量上是**变换**，不是读数（G6）。

        `(grad**2).sum()`、`torch.dot(v,v)`、`torch.linalg.vector_norm(resid)`、
        `total / float(cnt)` 的操作数是张量；标量/向量 IR 通道接不住任意大张量，
        真要迁需要 URI 层支持任意大张量（另一个功能）。反面向下：**归约**产出标量
        读数，仍要抓（`hit.mean()` 是可迁的 L2）；标量操作数也仍要抓。
        """
        import ast
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules

        tensor_pow = (
            "def sq(grad):\n"
            "    local_sq = float((grad.detach().double() ** 2).sum().item())\n"
            "    return {'norm_sq': local_sq}\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(tensor_pow), "sample.py"), [],
                         "张量逐元素平方是变换")

        tensor_div = (
            "def mean_term(total: torch.Tensor, cnt):\n"
            "    val = total / float(cnt)\n"
            "    return {'val': float(val)}\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(tensor_div), "sample.py"), [],
                         "张量除标量是变换")

        annotated = (
            "def disp(deltas):\n"
            "    out = {}\n"
            "    for layer, (delta, _) in deltas.items():\n"
            "        delta: torch.Tensor = delta\n"
            "        out[layer] = float((delta[0] ** 2).sum().item())\n"
            "    return out\n"
        )
        self.assertEqual(rules.scan_py_1(ast.parse(annotated), "sample.py"), [],
                         "标注声明为张量的局部名，其逐元素算术是变换")

        reduction = (
            "def readout(hit):\n"
            "    return {'hit': float(hit.mean().item())}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(reduction), "sample.py")],
                         ["PY-1"], "归约（.mean()）产出标量读数，仍必须抓")

        scalar_ratio = (
            "def row(total, n):\n"
            "    rate = total / n\n"
            "    return {'rate': rate}\n"
        )
        self.assertEqual([v.rule for v in rules.scan_py_1(ast.parse(scalar_ratio), "sample.py")],
                         ["PY-1"], "标量操作数的除法仍必须抓")


class Py1TextAssignmentTest(unittest.TestCase):
    """无标注赋值 `x = str(...)` 也声明了文本：`root / x` 是路径拼接，不是 L2 派生量。

    这一类不需要二进制（纯 AST 判定），所以与上面依赖 `atlas tool` 的报告测试分开，
    可以在没有构建产物的环境里真跑。反面控制同批钉住：数值重赋值、非文本标注、
    真除法都必须仍然红，否则这条放宽就成了绕闸的口子。
    """

    def rules(self):
        import sys
        sys.path.insert(0, str(ROOT / "scripts"))
        import py_standard_rules_a as rules
        return rules

    def hits(self, src: str) -> list:
        import ast
        return [v.rule for v in self.rules().scan_py_1(ast.parse(src), "sample.py")]

    def test_str_assigned_divisor_is_a_path_join(self):
        src = (
            "def _resolve(root, spec_doc):\n"
            "    spec_id = str(spec_doc.get('id'))\n"
            "    candidate = root / spec_id\n"
            "    return candidate\n"
        )
        self.assertEqual(self.hits(src), [],
                         "除数由 str(...) 赋值而来，只能是文本 ⇒ 这条 Div 是路径拼接")

    def test_chained_text_assignments_resolve(self):
        src = (
            "def f(root, a):\n"
            "    x = str(a)\n"
            "    y = x + '.json'\n"
            "    p = root / y\n"
            "    return p\n"
        )
        self.assertEqual(self.hits(src), [], "文本性沿赋值链传递（y 由 x 拼出）")

    def test_numeric_reassignment_revokes_text_qualification(self):
        src = (
            "def f(root, a):\n"
            "    x = str(a)\n"
            "    x = 5\n"
            "    p = root / x\n"
            "    return p\n"
        )
        self.assertEqual(self.hits(src), ["PY-1"],
                         "任一次数值重赋值即取消文本资格：宁可多报，不可漏报")

    def test_non_text_annotation_wins_over_a_str_rhs(self):
        src = (
            "def f(root, a):\n"
            "    x: int = str(a)\n"
            "    p = root / x\n"
            "    return p\n"
        )
        self.assertEqual(self.hits(src), ["PY-1"], "标注声明成数值时以标注为准")

    def test_real_numeric_division_still_red(self):
        src = (
            "def row(total, n):\n"
            "    rate = total / n\n"
            "    return {'rate': rate}\n"
        )
        self.assertEqual(self.hits(src), ["PY-1"], "真除法仍必须被抓")

    def test_foundry_resolve_is_clean(self):
        """债务原址回归锚：`atlas_runtime/adapters/foundry.py` 的 `_resolve` 不得再报 PY-1。"""
        import ast
        path = ROOT / "atlas_runtime" / "adapters" / "foundry.py"
        tree = ast.parse(path.read_text(encoding="utf-8"))
        resolve = [n for n in ast.walk(tree)
                   if isinstance(n, ast.FunctionDef) and n.name == "_resolve"]
        self.assertEqual(len(resolve), 1, "锚点函数必须存在，否则这条检查是空转")
        names = self.rules().text_valued_names(resolve[0])
        self.assertIn("spec_id", names, "spec_id = str(...) 必须被认成文本")
        self.assertEqual([v.rule for v in self.rules().scan_py_1(tree, "foundry.py")], [],
                         "foundry 适配器不该有 PY-1 债务")


if __name__ == "__main__":
    unittest.main()
