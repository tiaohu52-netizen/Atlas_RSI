"""Check a fresh Atlas checkout before the first build.

This script uses only the standard library and does not import the model
runtime. It reports missing tools instead of failing later inside Cargo.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
MIN_PYTHON = (3, 10)
MIN_RUST = (1, 75)
MIN_FREE_BYTES = 2 * 1024**3

if os.name == "nt":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


def version_tuple(text: str) -> tuple[int, ...]:
    parts = []
    for token in text.replace("-", ".").replace("+", ".").split("."):
        if token.isdigit():
            parts.append(int(token))
        elif parts:
            break
    return tuple(parts)


def command_version(command: str) -> tuple[bool, str]:
    executable = shutil.which(command)
    if executable is None:
        return False, f"{command} 不在 PATH"
    try:
        output = subprocess.check_output(
            [executable, "--version"], text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError) as error:
        return False, f"{command} --version 失败：{error}"
    return True, output.strip()


def check_python() -> dict:
    ok = sys.version_info[:2] >= MIN_PYTHON
    return {
        "name": "python",
        "ok": ok,
        "required": True,
        "detail": "%d.%d.%d（建议 >= %d.%d）" % (sys.version_info[:3] + MIN_PYTHON),
    }


def check_rust() -> list[dict]:
    checks = []
    for name in ("rustc", "cargo"):
        found, detail = command_version(name)
        parts = detail.split()
        version = version_tuple(parts[1]) if found and len(parts) > 1 else ()
        ok = found and (name != "rustc" or version >= MIN_RUST)
        checks.append({
            "name": name,
            "ok": ok,
            "required": True,
            "detail": detail if found else f"{name} 不在 PATH；先安装 Rust >= %d.%d" % MIN_RUST,
        })
    return checks


def check_toolchain() -> dict | None:
    if os.name != "nt":
        return None
    rustc = shutil.which("rustc")
    if rustc is None:
        return None
    try:
        host = subprocess.check_output(
            [rustc, "-vV"], text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError):
        return None
    for line in host.splitlines():
        if line.startswith("host:"):
            triple = line.split(":", 1)[1].strip()
            if triple.endswith("-gnu"):
                return {"name": "toolchain", "ok": True, "required": True, "detail": triple}
            return {
                "name": "toolchain",
                "ok": False,
                "required": True,
                "detail": "当前 host 是 %s；已验证与发行构建使用 GNU 工具链，请安装 stable-x86_64-pc-windows-gnu" % triple,
            }
    return None


def check_dlltool() -> dict | None:
    if os.name != "nt":
        return None
    if shutil.which("dlltool"):
        return {"name": "dlltool", "ok": True, "required": True, "detail": "在 PATH 中"}
    rustc = shutil.which("rustc")
    if rustc:
        try:
            libdir = Path(subprocess.check_output(
                [rustc, "--print", "target-libdir"], text=True,
                encoding="utf-8", errors="replace").strip())
            candidate = libdir.parent / "bin" / "self-contained" / "dlltool.exe"
            if candidate.is_file():
                return {
                    "name": "dlltool",
                    "ok": True,
                    "required": True,
                    "detail": "使用 Rust 自带的 self-contained dlltool",
                }
        except (OSError, subprocess.CalledProcessError):
            pass
    return {
        "name": "dlltool",
        "ok": False,
        "required": True,
        "detail": "Windows GNU 构建需要 dlltool；可用 --binutils 指向工具目录",
    }


def check_disk() -> dict:
    free = shutil.disk_usage(tempfile.gettempdir()).free
    return {
        "name": "disk",
        "ok": free >= MIN_FREE_BYTES,
        "required": False,
        "detail": "临时目录剩余 %.1f GiB（建议 >= 2 GiB）" % (free / 1024**3),
    }


def check_work() -> dict:
    configured = os.environ.get("ATLAS_WORK")
    work = Path(configured).resolve() if configured else ROOT.parent / "atlas-work"
    inside = work == ROOT or ROOT in work.parents
    writable = False
    try:
        work.mkdir(parents=True, exist_ok=True)
        probe = work / ".atlas-preflight"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        writable = True
    except OSError:
        pass
    ok = writable and not inside
    detail = str(work)
    if inside:
        detail += "；位于源码树内，请设置 ATLAS_WORK 到源码树外"
    elif not writable:
        detail += "；不可写"
    return {"name": "work", "ok": ok, "required": True, "detail": detail}


def optional_modules() -> dict:
    names = [name for name in ("numpy", "torch", "transformers", "jsonschema", "safetensors")
             if importlib.util.find_spec(name) is not None]
    return {
        "name": "python_modules",
        "ok": True,
        "required": False,
        "detail": "已安装：" + ", ".join(names) if names else "未检测到 NumPy/Torch；纯引擎与符号路径仍可构建",
    }


def collect() -> list[dict]:
    checks = [check_python(), *check_rust()]
    for optional in (check_toolchain(), check_dlltool()):
        if optional:
            checks.append(optional)
    checks.extend([check_disk(), check_work(), optional_modules()])
    return checks


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    checks = collect()
    ok = all(item["ok"] or not item["required"] for item in checks)
    if args.json:
        print(json.dumps({"ok": ok, "platform": platform.platform(), "checks": checks},
                         ensure_ascii=False, indent=2))
    else:
        print("Atlas 构建前检查（%s）" % platform.platform())
        for item in checks:
            mark = "ok" if item["ok"] else ("缺失" if item["required"] else "提示")
            print("  [%s] %-14s %s" % (mark, item["name"], item["detail"]))
        print("结论：" + ("可以构建" if ok else "先补齐缺失项，再运行 build_atlas.py"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())