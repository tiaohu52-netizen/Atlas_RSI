"""atlas_runtime.checks -- **产出检查闸**（产物必须过闸才被接受）

对应 archify 的 `check-render-output.mjs`：那里查「生成的 HTML/SVG 结构异常、
SVG 出现非有限值、误生成两点斜线箭头、箭头穿过图例」；这里查同一类问题：

  * schema 不合（字段契约破了）
  * 溯源缺失（几何/场没有出处 ⇒ 手绘的）
  * 非有限值（NaN/Inf 混进产物）
  * 退化几何（零尺寸、位置非有限、连线端点不存在）
  * 轴标签与值长度不一致
  * 快照：manifest 与 bundle 侧车对不上、npz 形状与轴不匹配

用法：``check_artifact(path)``（自动判类型）或 ``check_scene/check_snapshot``。
"""
from __future__ import annotations

import json
import math
import os
from typing import Any, Dict, List, Optional


from ..schema import kind_of_schema, validate as schema_validate


# --------------------------------------------------------------------- 数值
def _nonfinite(vals: Any, where: str, errs: List[str], warn: Optional[List[str]] = None,
               limit: int = 5) -> None:
    """**NaN 与 Inf 分开判**：NaN = 该单元没有值（可接受，但要记账）；Inf = 一定错。"""
    import numpy as np
    arr = np.asarray(vals, dtype=np.float64)
    if arr.size == 0:
        return
    inf = np.isinf(arr)
    nan = np.isnan(arr)
    ni = int(inf.sum())
    if ni:
        idx = np.nonzero(inf.reshape(-1))[0][:limit]
        errs.append("%s：%d 个 Inf（例: %s）"
                    % (where, ni, [float(arr.reshape(-1)[i]) for i in idx]))
    nn = int(nan.sum())
    if nn and warn is not None:
        warn.append("%s：%d 个 NaN（该单元没有值）" % (where, nn))


# --------------------------------------------------------------------- 声明
def check_declaration(decl: Dict[str, Any], warn: Optional[List[str]] = None) -> List[str]:
    """按产物**自己声明的 kind** 校验（清单走 `model_manifest`，声明走 `declaration`）。

    以前这里写死 `"declaration"`：权重扫描出来的清单（roles / n_params / structure）
    被拿去比对 `atlas.declaration` 的 schema —— 那个类型除了 `schema` 全是缺省字段，
    所以怎么填都过，等于没校验。现在 kind 由产物自己的 schema id 反查
    （`kind_of_schema`，来源是 Rust 注册表）；id 不在注册表里就是**伪造的契约**，直接报错。
    """
    schema_id = str(decl.get("schema") or "")
    kind = kind_of_schema(schema_id) if schema_id else None
    if kind is None:
        return ["schema 标识 %r 不在 Rust 注册表里 ⇒ 无法确定按哪个契约校验" % schema_id]
    errs = list(schema_validate(kind, decl))
    roles = decl.get("roles") or {}
    if not roles:
        errs.append("声明没有角色表 ⇒ 探针无钩可挂")
    for r, names in roles.items():
        if not names:
            errs.append("角色 %r 为空" % r)
    # 逐层结构：**有 structure 键就必须有层明细**；没有 structure 键（运行期声明）不算错
    # （但会在 warn 里记一笔：空间会退化成「每层按角色摊平」）
    st = decl.get("structure")
    if isinstance(st, dict) and st.get("layers") is not None and not st.get("layers"):
        errs.append("structure 存在但 layers 为空")
    elif st is None and decl.get("n_layers"):
        if warn is not None:
            warn.append("声明没有逐层结构（structure.layers）⇒ 空间将按角色摊平重建层块")
    return errs


# --------------------------------------------------------------------- 快照
def check_snapshot(root: str, warn: Optional[List[str]] = None) -> List[str]:
    import numpy as np
    errs: List[str] = []
    mp = os.path.join(root, "manifest.json")
    if not os.path.exists(mp):
        return ["快照没有 manifest.json：%s" % root]
    with open(mp, encoding="utf-8") as fh:
        man = json.load(fh)
    errs += ["manifest: %s" % e for e in schema_validate("snapshot", man)]
    listed = set(man.get("bundles") or [])
    bdir = os.path.join(root, "bundles")
    if not os.path.isdir(bdir):
        errs.append("快照没有 bundles/ 目录")
        return errs
    on_disk = set()
    for fn in sorted(os.listdir(bdir)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(bdir, fn), encoding="utf-8") as fh:
            d = json.load(fh)
        on_disk.add(d.get("key", ""))
        errs += ["bundle %s: %s" % (d.get("key"), e) for e in schema_validate("bundle", d)]
        npz = os.path.join(bdir, fn[:-5] + ".npz")
        if os.path.exists(npz):
            with np.load(npz) as z:
                v = z["value"]
            ax = d.get("axes") or {}
            prim = (d.get("meta") or {}).get("primary_axis")
            if prim and prim in ax and v.ndim >= 1:
                want = len(ax[prim].get("labels") or [])
                if want and v.shape[0] != want:
                    errs.append("bundle %s: 轴 %s 长度 %d != 值首维 %d"
                                % (d.get("key"), prim, want, v.shape[0]))
            _nonfinite(v, "bundle %s 的值" % d.get("key"), errs, warn)
    missing = listed - on_disk
    extra = on_disk - listed
    if missing:
        errs.append("manifest 列了但盘上没有：%s" % sorted(missing)[:8])
    if extra:
        errs.append("盘上有但 manifest 没列：%s" % sorted(extra)[:8])
    if man.get("n_bundles") != len(on_disk):
        errs.append("manifest.n_bundles=%s != 实际 %d" % (man.get("n_bundles"), len(on_disk)))
    return errs


# --------------------------------------------------------------------- 场景
def check_scene(scene: Dict[str, Any], warn: Optional[List[str]] = None) -> List[str]:
    errs = list(schema_validate("scene", scene))
    ids = set()
    for it in scene.get("instances") or []:
        i = it.get("id")
        if i in ids:
            errs.append("实例 id 重复：%s" % i)
        ids.add(i)
        if not (it.get("provenance") or {}).get("source"):
            errs.append("实例 %s 没有出处" % i)
        tr = it.get("transform") or {}
        for k in ("position", "scale"):
            v = tr.get(k) or []
            _nonfinite(v, "实例 %s 的 %s" % (i, k), errs)
            if k == "scale" and v and all(abs(float(x)) < 1e-12 for x in v):
                errs.append("实例 %s 尺寸为零（退化几何）" % i)
    for e in scene.get("edges") or []:
        for k in ("from", "to"):
            if e.get(k) not in ids:
                errs.append("连线 %s 的端点 %s 不存在" % (e.get("id"), e.get(k)))
        if not (e.get("provenance") or {}).get("source"):
            errs.append("连线 %s 没有出处" % e.get("id"))
    for f in scene.get("fields") or []:
        if not (f.get("provenance") or {}).get("source"):
            errs.append("场 %s 没有出处" % f.get("id"))
        vals = f.get("values")
        if isinstance(vals, list) and vals and isinstance(vals[0], (int, float)):
            _nonfinite(vals, "场 %s 的值" % f.get("id"), errs, warn)
        n = len(f.get("layer_ids") or [])
        if n and isinstance(vals, list) and len(vals) != n:
            errs.append("场 %s：layer_ids %d != 值 %d" % (f.get("id"), n, len(vals)))
    for key in ("mounts", "internals"):
        for c in scene.get(key) or []:
            if not (c.get("plain") or "").strip():
                errs.append("%s 卡片 %s 没有人话" % (key, c.get("name")))
    return errs


# --------------------------------------------------------------------- 入口
def check_artifact(path: str, warn: Optional[List[str]] = None) -> List[str]:
    """自动判类型后检查一个产物（文件或目录）。"""
    p = os.path.abspath(path)
    if os.path.isdir(p):
        if os.path.exists(os.path.join(p, "manifest.json")):
            return check_snapshot(p, warn)
        if os.path.exists(os.path.join(p, "declaration.json")):
            with open(os.path.join(p, "declaration.json"), encoding="utf-8") as fh:
                return check_declaration(json.load(fh), warn)
        return ["不知道该检查什么（既不是快照也不是声明目录）：%s" % p]
    if p.endswith(".json"):
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if doc.get("schema", "").startswith("atlas.scene/"):
            return check_scene(doc, warn)
        if doc.get("schema", "").startswith("atlas.snapshot/"):
            errs = list(schema_validate("snapshot", doc))
            for k in doc.get("bundles") or []:
                if not isinstance(k, str):
                    errs.append("bundles 里有非字符串条目")
            return errs
        if doc.get("schema", "").startswith("atlas.bundle/"):
            return list(schema_validate("bundle", doc))
        if "roles" in doc and "n_layers" in doc:
            return check_declaration(doc)
        return ["不认识的 json（没有 schema 标识）：%s" % p]
    return ["不认识的产物类型：%s" % p]
