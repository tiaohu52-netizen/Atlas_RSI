from atlas_runtime.py_discipline import recognition
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""gate_space.py -- 「模型空间」的验收闸（**由父代理持有**：子代理不得修改）

逐条验收目标里的硬指标（达不到不许收工）：
  G1 **通用**：不同规模/深度/宽度/MoE/混合 的模型 ⇒ **同一份代码**生成各自场景
              （夹具 + 真实 GGUF 都走 `weights → resolve_structure → build_scene`）
  G2 **形状可见**：大/小、深/浅、稠密/MoE 的场景**几何上真的不同**（实例数/体积/分叉/层类型）
  G3 **不许手绘**：每个实例/边/场都有出处；场景构建源码里没有写死的规模常量
  G4 **自描述**：场景规格过 `validate_scene`（零错误）
  G5 **人话**：视图说明里不出现 role id、不出现裸符号堆砌
  G6 **场景由数据驱动**：没有剖面时场为空（缺就是缺，不造假）

**本模块不是进程入口**（设计 §3.2 PY-8：Python 只有一个进程入口 = worker，由 ``atlas`` 调起）：
不解析 argv、没有 argparse。这是**执行类**检查的函数形态 ``main() -> int``
（无输入参数：它检查的是仓库里的那六条码级判据）；命令行表面属于唯一的 ``atlas`` 二进制，
待迁 op 清单见 ``work/ir_python_standard_20261101/retired/MANIFEST.md``。
"""
import os
import re
import sys
import json

from atlas_runtime import paths
from atlas_runtime.space_schema import SceneSpec, validate_scene, assert_no_hardcoded_geometry
from atlas_runtime.space_builder import build_scene
from atlas_runtime.weights import (resolve_structure, source_from_path,
                                   structure_to_declaration, container_kind)

PKG_PARENT = str(paths.project_root())
sys.path.insert(0, PKG_PARENT)

FAILED = []


def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   << " + str(detail)[:220]))
    if not cond:
        FAILED.append(name)


def scene_of(decl):
    return build_scene(decl, None)


def main():
    print("=" * 96)
    print("G3 源码纪律：场景构建里不许写死规模常量")
    print("=" * 96)
    for f in ("space_builder.py", "space_schema.py"):
        src = open(os.path.join(PKG_PARENT, "atlas_runtime", f), encoding="utf-8").read()
        bad = assert_no_hardcoded_geometry(src)
        chk("%s 无写死规模常量" % f, not bad, bad[:3])

    print()
    print("=" * 96)
    print("G1 通用：多个模型 ⇒ 同一份代码 ⇒ 各自场景")
    print("=" * 96)
    models = []

    # (a) 真实 GGUF（只读索引）
    try:
        gguf = str(paths.gguf_path())
    except paths.MissingArtifact as e:
        chk("真实 GGUF 在位", False, e)
    else:
        st = resolve_structure(source_from_path(gguf))
        models.append(("real-gguf", structure_to_declaration(st)))

    # (b) 夹具（F 代理产出；没有就跳过）
    fx = os.path.join(PKG_PARENT, "atlas_runtime", "fixtures")
    skipped = []
    if os.path.isdir(fx):
        for fn in sorted(os.listdir(fx)):
            p = os.path.join(fx, fn)
            # 是不是权重工件：**读容器**（GGUF 魔数 / safetensors 的头部），或它是声明目录；
            # 按后缀名筛会让改过名的工件悄悄漏出这一批。
            if not (os.path.isdir(p) or container_kind(p)):
                skipped.append(fn)
                continue
            try:
                st = resolve_structure(source_from_path(p))
                models.append((fn, structure_to_declaration(st)))
            except Exception as e:
                chk("夹具 %s 可声明" % fn, False, str(e))
    if skipped:
        print("[gate] 这些条目说不出自己是权重容器 ⇒ 不进通路：%s" % ", ".join(skipped))

    chk("至少两个模型进入同一条通路（真实 GGUF + 夹具）", len(models) >= 2, "models=%d" % len(models))

    scenes = {}
    for name, decl in models:
        sc = scene_of(decl)
        scenes[name] = (decl, sc)
        errs = validate_scene(sc)
        chk("%s 场景自检零错误" % name, not errs, errs[:3])
        miss = sc.provenance_report()
        chk("%s 每个几何量都有出处" % name, sum(miss.values()) == 0, miss)
        chk("%s 层类型分布非空（模型自己说的）" % name,
            bool((decl.get("capabilities") or {}).get("layer_kinds")),
            decl.get("capabilities"))

    print()
    print("=" * 96)
    print("G2 形状可见：不同模型 ⇒ 几何真的不同")
    print("=" * 96)
    if len(scenes) >= 2:
        sig = {}
        for name, (decl, sc) in scenes.items():
            kinds = (decl.get("capabilities") or {}).get("layer_kinds") or {}
            sig[name] = {
                "layers": decl.get("n_layers"),
                "params": decl.get("n_params"),
                "instances": len(sc.instances),
                "kinds": tuple(sorted(kinds)),
                "route_edges": sum(1 for e in sc.edges if e["kind"] == "route"),
                "vol_hi": max([i["transform"]["scale"][0] for i in sc.instances] or [0]),
                "vol_lo": min([i["transform"]["scale"][0] for i in sc.instances] or [0]),
            }
            print("  %-22s 层=%-4s 实例=%-4d 体积比=%6.2f 路由边=%-3d 层型=%s" % (
                name, sig[name]["layers"], sig[name]["instances"],
                (sig[name]["vol_hi"] / max(1e-9, sig[name]["vol_lo"])),
                sig[name]["route_edges"], list(sig[name]["kinds"])[:3]))
        sigs = {v["kinds"] for v in sig.values()}
        chk("不同模型的层类型分布不同（形状真的会变）", len(sigs) >= 2, sigs)
        insts = {v["instances"] for v in sig.values()}
        chk("不同模型的实例数不同（深度/宽度真的影响空间）", len(insts) >= 2, insts)
        moes = [n for n, v in sig.items() if v["route_edges"] > 0]
        denses = [n for n, v in sig.items() if v["route_edges"] == 0]
        if moes and denses:
            chk("MoE 有分叉边、稠密没有（几何上天然不同）", True)
        else:
            print("  NOTE  当前模型集里没有同时出现 MoE 与稠密（moe=%s dense=%s）" % (moes, denses))

    print()
    print("=" * 96)
    print("G5 人话：视图说明里不许出现 role id / 裸符号")
    print("=" * 96)
    for name, (decl, sc) in scenes.items():
        for v in sc.views:
            t = v["what_it_says"]
            chk("%s 视图[%s] 不含 role id" % (name, v["id"]),
                not re.search(recognition("role_patterns"), t), t[:120])
            chk("%s 视图[%s] 是完整句子" % (name, v["id"]),
                len(t) > 12 and ("。" in t or "：" in t), t[:80])

    print()
    print("=" * 96)
    print("G6 没有剖面 ⇒ 场为空（不造假）")
    print("=" * 96)
    for name, (decl, sc) in scenes.items():
        chk("%s 无剖面时场为空" % name, len(sc.fields) == 0, [f["id"] for f in sc.fields])

    print()
    print("=" * 96)
    if FAILED:
        print("验收 RESULT: FAIL %d" % len(FAILED))
        for f in FAILED:
            print("   - " + f)
        return 1
    print("验收 RESULT: ALL PASS")
    return 0


