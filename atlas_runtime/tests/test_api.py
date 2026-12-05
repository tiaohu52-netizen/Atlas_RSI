#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_api.py -- **组件的编程入口**（替代被剥离的 test_server.py）

网页与 HTTP 服务已整体剥离 ⇒ 对外的面只有两个：**命令（atlas）** 与 **库（atlas_runtime.api）**。
这个自检守的就是这两个面。

覆盖：
  B1 api.declare：模型自己声明自己（跨家族都能）
  B2 api.scene：由声明 + 剖面长出空间规格（几何/场/视图/挂载物/内部）
  B3 api.judge / api.ask：判据求值与问答
  B4 api.check：产出闸
  B5 api.report：终端绑定（**没有网页也能看全部读数**）
  B6 组件里**没有前端残留**：不 import server / 不依赖 fastapi / 没有 site3d
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import api  # noqa: E402

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def main() -> int:
    print("=" * 90)
    print("B1 api.declare")
    print("=" * 90)
    d = tempfile.mkdtemp()
    doc = api.declare("hfcfg:llama", device="cpu", out=d)
    chk("声明有角色表", bool(doc.get("roles")), str(list(doc.get("roles") or {})))
    chk("声明有逐层结构", len((doc.get("structure") or {}).get("layers") or []) >= 2,
        str((doc.get("structure") or {}).get("layers")))
    chk("声明落盘", os.path.exists(os.path.join(d, "declaration.json")))

    print()
    print("=" * 90)
    print("B2 api.scene（声明 + 剖面 ⇒ 空间规格）")
    print("=" * 90)
    snap_dir = tempfile.mkdtemp()
    os.makedirs(snap_dir, exist_ok=True)
    with open(os.path.join(snap_dir, "declaration.json"), "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False)
    spec = api.scene(snap_dir)
    chk("场景有实例", len(spec.get("instances") or []) > 0)
    chk("场景有视图", len(spec.get("views") or []) > 0)
    chk("场景有 timeline", bool(spec.get("timeline")))
    chk("每个实例都有出处",
        all((i.get("provenance") or {}).get("source") for i in spec.get("instances") or []))

    print()
    print("=" * 90)
    print("B3 api.judge / api.ask")
    print("=" * 90)
    # 用一个最小的合成快照（bundle 手写一个）来判
    from atlas_runtime.contract import Bundle, Caliber, Provenance, Snapshot
    s = Snapshot(snap_dir, "unit", {"name": "unit"})
    s.put(Bundle(key="readout.hit", value=0.5, kind="scalar", unit="probability",
                caliber=Caliber(estimator="unit", rowset="unit", n=1,
                                aggregation="mean_over_positions", scope="n/a"),
                provenance=Provenance(script="unit"), meta={}))
    s.save()
    js = api.judge(snap_dir)
    chk("判据有输出", isinstance(js, list) and len(js) > 0, str(type(js)))
    ans = api.ask(snap_dir, "命中率")
    chk("问答能命中", bool(ans.get("matched")), str(ans)[:200])
    chk("答案带口径", bool(ans.get("answers")) and bool(ans["answers"][0].get("caliber")))

    print()
    print("=" * 90)
    print("B4 api.check（产出闸）")
    print("=" * 90)
    errs = api.check(snap_dir)
    chk("快照过闸", not errs, "; ".join(errs[:3]))

    print()
    print("=" * 90)
    print("B5 api.report（终端绑定）")
    print("=" * 90)
    txt = api.report(snap_dir)
    chk("报告有模型行", "模型：" in txt, txt[:80])
    chk("报告有视图人话", "【" in txt, txt[:120])

    print()
    print("=" * 90)
    print("B6 组件里没有前端残留")
    print("=" * 90)
    chk("没有 server.py", not os.path.exists(os.path.join(RUNTIME, "server.py")))
    chk("没有 site3d", not os.path.exists(os.path.join(PKG_PARENT, "site3d")))
    chk("没有 site_runtime", not os.path.exists(os.path.join(RUNTIME, "site_runtime")))
    try:
        import atlas_runtime.server  # noqa: F401
        chk("import server 会失败（已剥离）", False, "还能 import")
    except ImportError:
        chk("import server 会失败（已剥离）", True)
    # 组件**不依赖** fastapi/uvicorn：干净的解释器里 import 组件后，
    # fastapi/uvicorn 不该被拉进来（环境里装了不算依赖）
    import subprocess
    # 当前真实模块面：组件只有 `atlas_runtime` 与 `atlas_runtime.api` 两个库面，
    # 命令面是 Rust 的 `atlas` 二进制 —— `atlas_runtime.cli` 已删除（见 api.py 的模块说明）。
    # 断言**不放宽成永真**：干净解释器里 import 组件后 fastapi/uvicorn 不该被拉进来；
    # 子进程起不来（stdout 不是那两行）时断言照样红。
    chk("组件没有 cli 入口（命令面是 Rust 的 atlas）",
        not os.path.exists(os.path.join(RUNTIME, "cli.py")))
    code = ("import sys, atlas_runtime, atlas_runtime.api;"
            "print('fastapi' in sys.modules, 'uvicorn' in sys.modules)")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       cwd=PKG_PARENT)
    chk("import 组件不会拉进 fastapi/uvicorn", p.stdout.strip() == "False False",
        "out=%r err=%s" % (p.stdout.strip(), p.stderr[-200:]))
    # 源码里不许再 import 前端/服务相关的东西
    bad = []
    for fn in sorted(os.listdir(RUNTIME)):
        if not fn.endswith(".py"):
            continue
        src = open(os.path.join(RUNTIME, fn), encoding="utf-8").read()
        for token_name in ("fastapi", "uvicorn", "from .server", "import server"):
            if token_name in src:
                bad.append("%s: %s" % (fn, token_name))
    chk("运行时源码里没有 fastapi/uvicorn/server 的引用", not bad, str(bad[:4]))

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
