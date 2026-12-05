#!/usr/bin/env python3
"""仓内薄入口：把发布树里的 formal 主张目录与它的生成器、输入、闸段号对齐。

发布树里有两件产物，都由这里记录同一构建事实：

  * ``atlas_runtime/formal/claims_catalog.json`` —— 生成器
    ``atlas-formal/scripts/build_claims_catalog.py`` 的输出；
  * ``atlas_runtime/formal/PROVENANCE.json`` —— 生成器标识、输入 sha256、闸段号。

生成器与输入在 formal 包里。``ATLAS_FORMAL_ROOT`` 指向那个包；闸段号从该包的
``scripts/formal_gate.sh`` 的分段标题里推导（段 N/M 的口径本身就是登记表）。

用法::

    ATLAS_FORMAL_ROOT=<formal-package> python scripts/formal_claims.py --check
    ATLAS_FORMAL_ROOT=<formal-package> python scripts/formal_claims.py --write

``--check`` 对账（默认）：退出码 0 表示记录与 formal 包+发布产物一致，1 表示漂移，
2 表示 ATLAS_FORMAL_ROOT 没给或指错的包，3 表示闸分段标题读不出登记段号。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "atlas_runtime" / "formal" / "claims_catalog.json"
PROVENANCE = ROOT / "atlas_runtime" / "formal" / "PROVENANCE.json"
SCHEMA = "atlas.formal_provenance/1"

#: 生成器与它导入的模块：改任何一个都会改目录内容，因此一起登记。
GENERATOR = "scripts/build_claims_catalog.py"
GENERATOR_MODULES = ("scripts/axis_classifier.py", "scripts/formal_conformance.py")
RENDERER = "scripts/render_axis_monograph.py"
GATE = "scripts/formal_gate.sh"

#: 输入文件与它们在目录 ``sources`` 段里的键名。
INPUTS = (
    ("map_sha256", "atlas_map.json"),
    ("ledger_sha256", "conformance_ledger.json"),
    ("claim_evidence_sha256", "claim_evidence.json"),
    ("axis_definitions_sha256", "axis_definitions.json"),
    ("universe_declaration_sha256", "universe_declaration.json"),
)

STAGE = re.compile(r"^echo \"== (\d+)/(\d+) (.*)\"")
LEDGER_TITLE = "Lean declaration liveness"
CATALOG_TITLE = "claim catalog"


def digest(path: Path) -> str:
    """``sha256:`` 前缀的摘要（与目录 sources 段同口径）。"""
    hasher = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def _fail(code: int, message: str) -> NoReturn:
    """具名失败：退出码 >0，消息进 stderr。"""
    print(message, file=sys.stderr)
    raise SystemExit(code)


def formal_root(args) -> Path:
    """``ATLAS_FORMAL_ROOT`` 给出的 formal 包；没给就具名报错。"""
    raw = (args.formal_root or os.environ.get("ATLAS_FORMAL_ROOT", "")).strip()
    if not raw:
        _fail(2, "ATLAS_FORMAL_ROOT must point at the Atlas formal package")
    package = Path(raw)
    required = ("atlas_map.json", "conformance_ledger.json", "claim_evidence.json",
                "axis_definitions.json", "universe_declaration.json",
                GENERATOR, GATE)
    missing = [name for name in required if not (package / name).is_file()]
    if missing:
        _fail(2, "ATLAS_FORMAL_ROOT is not a formal package: %s missing %s"
              % (package, missing))
    return package


def gate_stages(package: Path) -> dict:
    """从闸脚本的分段标题读段号：产 ledger 的段、产 catalog 的段、总段数。"""
    text = (package / GATE).read_text(encoding="utf-8")
    stages = []
    for line in text.splitlines():
        match = STAGE.match(line.strip())
        if match:
            stages.append((int(match.group(1)), int(match.group(2)), match.group(3)))
    if not stages:
        _fail(3, "gate script carries no numbered stages: %s" % (package / GATE))
    total = stages[0][1]
    ledger = [number for number, _, title in stages if LEDGER_TITLE in title]
    catalog = [number for number, _, title in stages if CATALOG_TITLE in title]
    if len(ledger) != 1 or len(catalog) != 1:
        _fail(3, "gate script does not name one ledger stage and one catalog stage: %s"
              % (package / GATE))
    return {"stages": total, "ledger_stage": ledger[0], "catalog_stage": catalog[0]}


def describe(package: Path) -> dict:
    """发布产物 + 生成器 + 输入 + 闸段号的同一次读取。"""
    catalog = json.loads(CATALOG.read_text(encoding="utf-8"))
    ledger = json.loads((package / "conformance_ledger.json").read_text(encoding="utf-8"))
    stages = gate_stages(package)
    stages["script"] = "atlas-formal/" + GATE
    stages["ledger_epoch"] = ledger.get("epoch", "")
    return {
        "schema": SCHEMA,
        "catalog": {
            "path": CATALOG.relative_to(ROOT).as_posix(),
            "schema": catalog.get("schema", ""),
            "counts": catalog.get("counts", {}),
        },
        "generator": {"path": "atlas-formal/" + GENERATOR, "sha256": digest(package / GENERATOR)},
        "generator_modules": [
            {"path": "atlas-formal/" + name, "sha256": digest(package / name)}
            for name in GENERATOR_MODULES
        ],
        "renderer": {"path": "atlas-formal/" + RENDERER, "sha256": digest(package / RENDERER)},
        "inputs": {key: digest(package / name) for key, name in INPUTS},
        "gate": stages,
    }


def mismatches(recorded: dict, computed: dict) -> list:
    """逐字段对账，返回可读的漂移清单。"""
    out = []

    def walk(path, left, right):
        if isinstance(left, dict) and isinstance(right, dict):
            for key in sorted(set(left) | set(right)):
                if key not in left:
                    out.append("%s.%s: missing from the record" % (path, key))
                elif key not in right:
                    out.append("%s.%s: unexpected in the record" % (path, key))
                else:
                    walk("%s.%s" % (path, key), left[key], right[key])
        elif left != right:
            out.append("%s: %r -> %r" % (path, left, right))

    walk("provenance", recorded, computed)
    return out


def main(argv) -> int:
    parser = argparse.ArgumentParser(description="Atlas formal claim catalog provenance")
    parser.add_argument("--formal-root", default="", help="formal package (or set ATLAS_FORMAL_ROOT)")
    parser.add_argument("--check", action="store_true", help="compare the record with the package")
    parser.add_argument("--write", action="store_true", help="refresh atlas_runtime/formal/PROVENANCE.json")
    args = parser.parse_args(argv)
    package = formal_root(args)
    computed = describe(package)
    if args.write:
        PROVENANCE.write_text(json.dumps(computed, indent=2, ensure_ascii=False) + "\n",
                              encoding="utf-8")
        print("wrote %s" % PROVENANCE)
        return 0
    if not PROVENANCE.is_file():
        print("missing provenance record: %s" % PROVENANCE)
        return 1
    recorded = json.loads(PROVENANCE.read_text(encoding="utf-8"))
    drift = mismatches(recorded, computed)
    if drift:
        for line in drift:
            print("PROVENANCE DRIFT %s" % line)
        return 1
    sources = json.loads(CATALOG.read_text(encoding="utf-8")).get("sources", {})
    linkage = ["%s: record %r != catalog %r" % (key, computed["inputs"][key], sources.get(key))
               for key, _ in INPUTS if computed["inputs"][key] != sources.get(key)]
    if linkage:
        for line in linkage:
            print("PROVENANCE DRIFT %s" % line)
        return 1
    print("provenance matches the formal package and the published catalog: %s" % PROVENANCE)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))