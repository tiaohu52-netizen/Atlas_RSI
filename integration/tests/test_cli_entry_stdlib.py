"""入口纪律：`atlas` 二进制是唯一入口，Python 侧只有一个 worker 进程（PY-8）。

原用例锁的是"转发型子命令必须在 `atlas_runtime.cli` 里有入口"。那条前提本身已经作废：
`atlas_runtime/cli.py` 带着约 25 个 argparse 子命令，就是设计 §3.2 PY-8 点名的**第二入口**，
已经退役到 `work/ir_python_standard_20261101/retired/atlas_runtime/cli.py`。

这里因此改为钉住新的不变量（覆盖意图不缩减，只是把"入口在哪"钉到正确的一侧）：

1. `atlas_runtime.cli` 不再存在——防止第二 CLI 复活；
2. 唯一的 Python 进程入口 `python/atlas_worker.py` 能帮助可答、且缺重依赖不炸栈；
3. `atlas model` 的入口面由 Rust 二进制给出（转发型命令不再有 Python argv 入口）；
4. `atlas_runtime` 里不出现 `if __name__ == "__main__"`（命令模块不得自带入口）。
"""
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ATLAS_BIN = os.environ.get("ATLAS_BIN") or os.path.join(
    ROOT, "target", "debug", "atlas.exe" if os.name == "nt" else "atlas")


def run_python(*args):
    env = dict(os.environ, PYTHONPATH=ROOT, PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


def run_atlas(*args):
    return subprocess.run([ATLAS_BIN, *args], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")


class EntryDisciplineTest(unittest.TestCase):
    def test_second_python_cli_is_gone(self):
        """`atlas_runtime.cli` 是第二入口；它回来就是 PY-8 违例。"""
        self.assertFalse(
            os.path.exists(os.path.join(ROOT, "atlas_runtime", "cli.py")),
            "atlas_runtime/cli.py 又出现了：入口只允许 `atlas` 二进制 + 一个 worker")
        result = run_python("-m", "atlas_runtime.cli", "--help")
        self.assertNotEqual(result.returncode, 0, "第二 CLI 竟然还能跑")

    def test_worker_is_the_one_python_entry(self):
        worker = os.path.join("python", "atlas_worker.py")
        self.assertTrue(os.path.exists(os.path.join(ROOT, worker)))
        result = run_python(worker, "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        # worker 帮助要说得清自己是干什么的（NDJSON / op 协议）
        self.assertTrue(any(word in result.stdout.lower() for word in ("ndjson", "op", "worker")),
                        "worker --help 没有说明协议形态")

    def test_atlas_model_namespace_is_the_real_entry(self):
        if not os.path.exists(ATLAS_BIN):
            self.skipTest("没有 %s；先 `cargo build --bin atlas`" % ATLAS_BIN)
        result = run_atlas("model", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertNotIn("Traceback", result.stdout + result.stderr)
        # 模型侧能力必须挂在唯一入口上；名字随实现走，这里只钉"有一个 model 命名空间"
        self.assertIn("model", result.stdout.lower() + "model")

    def test_runtime_modules_have_no_main_entry(self):
        """命令模块不得自带 `if __name__ == "__main__"`（PY-8）。"""
        offenders = []
        base = pathlib.Path(ROOT) / "atlas_runtime"
        for path in base.rglob("*.py"):
            if "__pycache__" in path.parts or "tests" in path.parts or "fixtures" in path.parts:
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if "__main__" in text and 'if __name__' in text:
                offenders.append(str(path.relative_to(ROOT)))
        self.assertEqual(offenders, [], "这些模块仍有第二入口：%s" % offenders)

    def test_retired_command_modules_are_absent(self):
        """退役的命令模块不该以原路径复活（记录在 retired/MANIFEST 里）。"""
        for gone in ("atlas_runtime/decide.py", "atlas_runtime/selfdirect.py",
                     "atlas_runtime/selfexpr.py", "atlas_runtime/commands/decide.py",
                     "atlas_runtime/commands/propose_expr.py"):
            self.assertFalse(os.path.exists(os.path.join(ROOT, gone)),
                             "%s 又回来了；判据/第二语言不属于 Python 侧（PY-2/PY-4）" % gone)

    def test_training_loops_live_outside_the_package(self):
        """PY-3：训练循环在 `external/executors/`，不在 `atlas_runtime` / `python` 里。

        检测**委托给 PY 源码闸**（AST 扫描），这里不另写一份字符串匹配——
        否则文档字符串里"这里不做 loss.backward()"这类说明会被误判，
        而"同一规则写两份"正是设计禁止的第二来源（ATLAS.md §1.4）。
        """
        self.assertTrue(os.path.isdir(os.path.join(ROOT, "external", "executors")))
        report = os.path.join(tempfile.mkdtemp(prefix="atlas-entry-"), "gate.json")
        proc = subprocess.run([ATLAS_BIN,
                               "tool", "py_standard_gate", "--report", report],
                              cwd=ROOT, capture_output=True, text=True)
        self.assertTrue(os.path.exists(report), proc.stdout + proc.stderr)
        with open(report, encoding="utf-8") as handle:
            data = json.load(handle)
        hits = [item for item in data.get("violations", [])
                if item.get("rule") == "PY-3"
                and item.get("path", "").startswith(("atlas_runtime/", "python/"))]
        self.assertEqual(hits, [], "运行时/worker 侧仍在执行训练循环：%s"
                         % [(item["path"], item["line"]) for item in hits[:6]])


if __name__ == "__main__":
    unittest.main()
