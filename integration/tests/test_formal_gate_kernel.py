import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from atlas_runtime import formal_gate  # noqa: E402


def _fake_lean(tmp_path, lines, exit_code=0):
    """写一个只打印给定行的假 lean：kernel_probe 的解析口径由它决定。"""
    binary = tmp_path / "lean"
    body = ["#!/bin/sh", "cat > /dev/null"]
    body.extend("printf '%s\\n' %s" % ("%s", _shell_quote(line)) for line in lines)
    body.append("exit %d" % exit_code)
    binary.write_text("\n".join(body) + "\n", encoding="utf-8")
    binary.chmod(0o755)
    return str(binary)


def _shell_quote(text):
    return "'" + text.replace("'", "'\\''") + "'"


def test_kernel_probe_accepts_both_check_output_forms(tmp_path):
    """``#check @name`` 对无隐式参数的声明打印 ``name :``，有隐式参数时打印 ``@name :``。

    只认行首 ``@`` 会把没有隐式参数的声明全判成被内核证伪。
    """
    names = ["Atlas.A.plain", "Atlas.B.implicit"]
    lean = _fake_lean(tmp_path, [
        "Atlas.A.plain : Nat",
        "@Atlas.B.implicit : ∀ {α : Type}, α",
        "Nat.add : Nat → Nat → Nat",
    ])
    result = formal_gate.kernel_probe(tmp_path, names, lean, 60.0)
    assert result["status"] == "ok", result
    assert result["missing"] == [], result


def test_kernel_probe_reports_a_declaration_the_kernel_rejects(tmp_path):
    names = ["Atlas.A.plain", "Atlas.B.absent"]
    lean = _fake_lean(tmp_path, [
        "Atlas.A.plain : Nat",
        "Nat.add : Nat → Nat → Nat",
    ])
    result = formal_gate.kernel_probe(tmp_path, names, lean, 60.0)
    assert result["status"] == "violation", result
    assert result["missing"] == ["Atlas.B.absent"], result


def test_kernel_probe_is_undetermined_when_the_probe_itself_cannot_run(tmp_path):
    """自检声明不被接受说明 Lean 探测本身没跑起来，那是环境未判定，不是主张被证伪。"""
    names = ["Atlas.A.plain"]
    binary = tmp_path / "lean"
    binary.write_text("#!/bin/sh\ncat > /dev/null\n"
                     "echo 'error: no default toolchain configured' >&2\nexit 1\n",
                     encoding="utf-8")
    binary.chmod(0o755)
    result = formal_gate.kernel_probe(tmp_path, names, str(binary), 60.0)
    assert result["status"] == "undetermined", result
    assert result["missing"] == names, result
    assert "no default toolchain" in result["reason"], result


def test_lean_binary_rejects_a_candidate_that_cannot_start(tmp_path, monkeypatch):
    binary = tmp_path / "lean"
    binary.write_text("#!/bin/sh\necho 'error: no default toolchain configured' >&2\nexit 1\n",
                     encoding="utf-8")
    binary.chmod(0o755)
    monkeypatch.setenv("ATLAS_LEAN", str(binary))
    candidate, reason = formal_gate._lean_binary()
    assert candidate is None
    assert "启动失败" in reason, reason
