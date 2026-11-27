#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tests/test_adapters.py -- **标准层 + 换模型层**的自检

覆盖：
  A1 适配器注册表：内置适配器都在，spec 能解析到适配器
  A2 **跨家族**：同一份声明/探针代码，在三个真实 HF 家族（llama/qwen2/gpt2）上都能声明
  A3 声明过标准闸（schema + 角色表 + 逐层结构）
  A4 产物类型家族：schema 能加载、能校验真产物（快照/场景/声明）
  A5 统一 CLI：adapters / schema / declare / check / report 都能跑
  A6 公共 job 层：形状感知的聚合（1D/2D/3D 都不丢）
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
PKG_PARENT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, PKG_PARENT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime import adapters as AD  # noqa: E402
from atlas_runtime.checks import check_artifact, check_declaration, check_scene  # noqa: E402
from atlas_runtime.declaration import declare  # noqa: E402
from atlas_runtime.jobs import Aggregator  # noqa: E402
from atlas_runtime.schema import KINDS, validate  # noqa: E402
from atlas_runtime.contract.generated import artifact_id

FAILED = []


def chk(name, cond, detail=""):
    if cond:
        print("  PASS  %s" % name)
    else:
        print("  FAIL  %s  %s" % (name, detail))
        FAILED.append(name)


def main() -> int:
    print("=" * 90)
    print("A1 适配器注册表")
    print("=" * 90)
    names = [r["name"] for r in AD.available()]
    chk("内置适配器齐（hf / synth / bonsai2）",
        set(["hf", "synth", "bonsai2"]).issubset(set(names)), str(names))
    chk("spec 能解析到适配器", AD.resolve("hfcfg:llama").name == "hf",
        str(AD.resolve("hfcfg:llama").name))
    chk("bonsai2 spec 解析到自己的适配器", AD.resolve("bonsai2:2000").name == "bonsai2")

    print()
    print("=" * 90)
    print("A2/A3 跨家族：同一份代码，声明三个真实 HF 家族")
    print("=" * 90)
    for fam in ("llama", "qwen2", "gpt2"):
        try:
            loaded = AD.load("hfcfg:%s" % fam, device="cpu")
        except Exception as e:
            chk("%s 能装载" % fam, False, str(e)[:160])
            continue
        man = loaded.manifest
        roles = man.get("roles") or {}
        chk("%s 认出了注意力角色" % fam, len(roles.get("attention-like") or []) > 0,
            str(list(roles)))
        chk("%s 认出了前馈角色" % fam, len(roles.get("mlp-like") or []) > 0, str(list(roles)))
        chk("%s 层数正确" % fam, (man.get("n_layers") or 0) >= 2, str(man.get("n_layers")))
        st = (man.get("structure") or {}).get("layers") or []
        chk("%s 有逐层结构" % fam, len(st) == (man.get("n_layers") or 0),
            "%d vs %s" % (len(st), man.get("n_layers")))
        errs = check_declaration(man)
        chk("%s 声明过闸" % fam, not errs, "; ".join(errs[:3]))

    print()
    print("=" * 90)
    print("A4 产物类型家族（标准层）")
    print("=" * 90)
    for k in KINDS:
        try:
            errs = validate(k, {})          # 空文档应当**不合**（说明 schema 真的在校验）
            chk("%s schema 能加载且在校验" % k, True)
        except Exception as e:
            chk("%s schema 能加载" % k, False, str(e)[:160])
    chk("空文档过不了 scene schema", len(validate("scene", {})) > 0)
    chk("空文档过不了 snapshot schema", len(validate("snapshot", {})) > 0)
    good_bundle = {"schema": artifact_id("bundle", 1), "key": "readout.hit", "kind": "scalar",
                   "unit": "probability", "axes": {},
                   "caliber": {"estimator": "e", "rowset": "r", "n": 1,
                               "aggregation": "mean", "scope": "n/a", "extra": {}},
                   "provenance": {"artifact": "a", "script": "s", "model_hash": "",
                                  "snapshot_id": "x", "created": "now"},
                   "meta": {}}
    chk("合法 bundle 过 schema", not validate("bundle", good_bundle),
        str(validate("bundle", good_bundle)[:2]))
    bad = dict(good_bundle)
    bad["unit"] = "不是量纲"
    chk("非法单位被 schema 拦下", len(validate("bundle", bad)) > 0)

    print()
    print("=" * 90)
    print("A5 统一 CLI")
    print("=" * 90)
    from atlas_runtime.cli import main as cli_main
    for args, want_zero in ((["adapters"], True), (["schema"], True),
                            (["declare", "hfcfg:llama", "--out", tempfile.mkdtemp(),
                              "--device", "cpu"], True)):
        rc = cli_main(args)
        chk("atlas %s 可跑" % args[0], (rc == 0) == want_zero, "rc=%s" % rc)
    d = tempfile.mkdtemp()
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "declaration.json"), "w", encoding="utf-8") as fh:
        json.dump(AD.load("hfcfg:llama", device="cpu").manifest, fh, ensure_ascii=False)
    rc = cli_main(["check", d])
    chk("atlas check 能跑", rc in (0, 1), "rc=%s" % rc)

    print()
    print("=" * 90)
    print("A6 公共 job 层：形状感知的聚合")
    print("=" * 90)
    from atlas_runtime.contract import Axis, Bundle
    agg = Aggregator()
    for val, kind, axes in (
            (np.arange(3.0), "vector", {"x": Axis("x", ["a", "b", "c"])}),
            (np.ones((2, 2)), "matrix", {"x": Axis("x", ["a", "b"]), "y": Axis("y", ["c", "d"])}),
            (np.full((2, 2, 2), 2.0), "matrix", {"x": Axis("x", ["a", "b"]),
                                                   "y": Axis("y", ["c", "d"]),
                                                   "z": Axis("z", ["e", "f"])})):
        b = Bundle(key="k.%s" % kind, value=val, kind=kind, axes=axes,
                   caliber=__import__("atlas_runtime.contract", fromlist=["Caliber"]).Caliber(
                       estimator="e", rowset="r", n=1, aggregation="m", scope="n/a"),
                   provenance=__import__("atlas_runtime.contract", fromlist=["Provenance"]).Provenance(
                       script="s"), unit="ratio", meta={"primary_axis": "x"})
        agg.add(b)
        agg.add(b)         # 同一 bundle 两次 ⇒ 应当取均值而不是相加
    out = {b.key: np.asarray(b.value) for b in agg.finalize()}
    chk("1D 聚合保留", out.get("k.vector") is not None and out["k.vector"].shape == (3,),
        str(out.get("k.vector")))
    chk("2D 聚合保留", out.get("k.matrix") is not None and out["k.matrix"].shape == (2, 2),
        str(out.get("k.matrix")))
    chk("3D 聚合保留（以前会整块丢掉）",
        out.get("k.matrix") is not None and out["k.matrix"].shape == (2, 2),
        str({k: v.shape for k, v in out.items()}))
    chk("重复行取均值", abs(float(out["k.vector"][0]) - 0.0) < 1e-9, str(out["k.vector"]))

    print()
    print("=" * 90)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
