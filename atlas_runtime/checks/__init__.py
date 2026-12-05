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


from ..schema import ROOT_SCHEMA_IDS, kind_of_schema, validate as schema_validate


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
def _find_manifest(root: str):
    """找清单：库布局（snapshots/<id>/manifest.json）优先，其次根上的兼容别名。"""
    snaps = os.path.join(root, "snapshots")
    found = []
    if os.path.isdir(snaps):
        for name in sorted(os.listdir(snaps)):
            path = os.path.join(snaps, name, "manifest.json")
            if os.path.isfile(path):
                found.append(path)
    alias = os.path.join(root, "manifest.json")
    if os.path.isfile(alias):
        found.append(alias)
    if not found:
        return None, None
    preferred = os.path.join(snaps, os.path.basename(root), "manifest.json")
    if preferred in found:
        found.remove(preferred)
        found.insert(0, preferred)
    path = found[0]
    with open(path, encoding="utf-8") as fh:
        return path, json.load(fh)


def _blob_path(objects: str, digest) -> str:
    """blob 的落盘位置：objects/<hash[0:2]>/<hash>（PROTOCOL §2）。"""
    return os.path.join(objects, str(digest)[:2], str(digest))


def _read_sidecar(objects: str, digest, key: str, snapshot_id: str, errs: List[str]):
    """取 sidecar；取不到就记一条**具名缺失边**（不补 0、不当「没有量」）。"""
    if not isinstance(digest, str) or not digest:
        errs.append("missing edge: snapshot %s reaches %s（清单里的摘要不是字符串：%r）"
                    % (snapshot_id, key, digest))
        return None
    path = _blob_path(objects, digest)
    if not os.path.isfile(path):
        errs.append("missing edge: snapshot %s reaches %s（sidecar blob %s 不在 %s）"
                    % (snapshot_id, key, digest, objects))
        return None
    with open(path, "rb") as fh:
        raw = fh.read()
    try:
        doc = json.loads(raw.decode("utf-8"))
    except Exception as exc:
        errs.append("sidecar %s（blob %s）不是合法 JSON：%s" % (key, digest, exc))
        return None
    if not isinstance(doc, dict):
        errs.append("sidecar %s（blob %s）不是 JSON 对象" % (key, digest))
        return None
    return doc


def _read_value(objects: str, digest, key: str, snapshot_id: str, errs: List[str]):
    """取值 blob；取不到就记一条**具名缺失边**。"""
    if not isinstance(digest, str) or not digest:
        errs.append("missing edge: snapshot %s reaches %s（sidecar 的 value.digest 不是字符串：%r）"
                    % (snapshot_id, key, digest))
        return None
    path = _blob_path(objects, digest)
    if not os.path.isfile(path):
        errs.append("missing edge: snapshot %s reaches %s（值 blob %s 不在 %s）"
                    % (snapshot_id, key, digest, objects))
        return None
    with open(path, "rb") as fh:
        return fh.read()


def _expected_bytes(dtype, shape) -> Optional[int]:
    """按 dtype/shape 算应有的字节数；dtype 不认识就返回 None（不猜宽度）。"""
    from ..contract.core import NUMPY_BY_DTYPE
    name = NUMPY_BY_DTYPE.get(dtype)
    if name is None:
        return None
    import numpy as np
    total = np.dtype(name).itemsize
    for dim in shape:
        total *= int(dim)
    return total


def check_snapshot(root: str, warn: Optional[List[str]] = None) -> List[str]:
    """按 **PROTOCOL §2 的库布局**检查一个快照目录。

    闸门与写入器用**同一个契约**：清单与 sidecar 都按**它们自己声明的 kind**
    校验（`kind_of_schema` 反查，不写死 kind）；缺 blob 报**具名缺失边**
    （`missing edge: ... reaches ...`），不补 0、不当成「没有量」。
    """
    errs: List[str] = []
    man_path, man = _find_manifest(root)
    if man is None:
        return ["快照没有 manifest.json：%s" % root]
    schema_id = str(man.get("schema") or "")
    kind = kind_of_schema(schema_id) if schema_id else None
    if kind is None:
        return ["清单 %s 的 schema 标识 %r 不在 Rust 注册表里 ⇒ 无法确定按哪个契约校验"
                % (man_path, schema_id)]
    snapshot_id = str(man.get("snapshot_id") or "")
    listed = man.get("bundles")
    if schema_id != ROOT_SCHEMA_IDS.get("snapshot") or not isinstance(listed, dict):
        names = ", ".join(str(n) for n in listed) if isinstance(listed, list) else "?"
        errs.append("missing edge: snapshot %s reaches %s（清单声明 %r，bundles 是 %s）"
                    "⇒ 格式版本与形状不符；v1 的迁移在 Rust 侧（atlas-store::migrate），"
                    "Python 侧不自写迁移"
                    % (snapshot_id, names, schema_id, type(listed).__name__))
        return errs
    errs += ["manifest: %s" % e for e in schema_validate(kind, man)]
    objects = os.path.join(root, "objects")
    for key in sorted(listed):
        sidecar = _read_sidecar(objects, listed[key], key, snapshot_id, errs)
        if sidecar is None:
            continue
        skind = kind_of_schema(str(sidecar.get("schema") or ""))
        if skind is None:
            errs.append("sidecar %s 的 schema 标识 %r 不在 Rust 注册表里 ⇒ 无法确定按哪个契约校验"
                        % (key, sidecar.get("schema")))
            continue
        errs += ["sidecar %s: %s" % (key, e) for e in schema_validate(skind, sidecar)]
        value_ref = sidecar.get("value") or {}
        raw = _read_value(objects, value_ref.get("digest"), key, snapshot_id, errs)
        if raw is None:
            continue
        expected = _expected_bytes(value_ref.get("dtype"), value_ref.get("shape") or [])
        if expected is None:
            errs.append("sidecar %s: 值的 dtype %r 不在协议的类型集合里 ⇒ 不猜宽度"
                        % (key, value_ref.get("dtype")))
            continue
        if expected != len(raw):
            errs.append("sidecar %s: 值的字节数 %d 与声明的 dtype/shape 不符（应为 %d）"
                        % (key, len(raw), expected))
        axes = sidecar.get("axes") or {}
        prim = (sidecar.get("meta") or {}).get("primary_axis")
        shape = list(value_ref.get("shape") or [])
        if prim and prim in axes and shape:
            want = len(axes[prim].get("labels") or [])
            if want and shape[0] != want:
                errs.append("bundle %s: 轴 %s 长度 %d != 值首维 %d"
                            % (key, prim, want, shape[0]))
        import numpy as np
        from ..contract.core import NUMPY_BY_DTYPE
        name = NUMPY_BY_DTYPE.get(value_ref.get("dtype"))
        if name and raw:
            _nonfinite(np.frombuffer(raw, dtype=np.dtype(name).newbyteorder("<")),
                        "bundle %s 的值" % key, errs, warn)
    if man.get("n_bundles") != len(listed):
        errs.append("manifest.n_bundles=%s != 实际 %d" % (man.get("n_bundles"), len(listed)))
    alias = os.path.join(root, "manifest.json")
    if man_path != alias and os.path.isfile(alias):
        with open(alias, encoding="utf-8") as fh:
            alias_doc = json.load(fh)
        if alias_doc != man:
            errs.append("清单 %s 与兼容别名 %s 内容不一致 ⇒ 两处必须同一份" % (man_path, alias))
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
            decl_path = os.path.join(p, "declaration.json")
            with open(decl_path, encoding="utf-8") as fh:
                doc = json.load(fh)
            if not isinstance(doc, dict):
                return ["%s 的顶层不是 object（实际是 %s）⇒ 产物契约要求 JSON 对象"
                        % (decl_path, type(doc).__name__)]
            return check_declaration(doc, warn)
        # 库布局（PROTOCOL §2）：快照在 snapshots/<id>/manifest.json。
        snaps = os.path.join(p, "snapshots")
        if os.path.isdir(snaps) and any(
                os.path.isfile(os.path.join(snaps, name, "manifest.json"))
                for name in os.listdir(snaps)):
            return check_snapshot(p, warn)
        return ["不知道该检查什么（既不是快照也不是声明目录）：%s" % p]
    if p.endswith(".json"):
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        if not isinstance(doc, dict):
            return ["%s 的顶层不是 object（实际是 %s）⇒ 产物契约要求 JSON 对象"
                    % (p, type(doc).__name__)]
        schema_id = str(doc.get("schema") or "")
        kind = kind_of_schema(schema_id) if schema_id else None
        if schema_id.startswith("atlas.scene/"):
            return check_scene(doc, warn)
        if kind is None:
            if schema_id:
                return ["schema 标识 %r 不在 Rust 注册表里 ⇒ 无法确定按哪个契约校验"
                        % schema_id]
            if "roles" in doc and "n_layers" in doc:
                return check_declaration(doc)
            return ["不认识的 json（没有 schema 标识）：%s" % p]
        if kind == "snapshot":
            if schema_id != ROOT_SCHEMA_IDS.get("snapshot"):
                return ["清单声明 %s（旧格式）⇒ 迁移在 Rust 侧（atlas-store::migrate），"
                        "Python 侧不自写迁移" % schema_id]
            errs = list(schema_validate(kind, doc))
            listed = doc.get("bundles")
            if not isinstance(listed, dict):
                errs.append("bundles 不是 {key: digest} 映射（实际是 %s）⇒ 格式版本与形状不符"
                            % type(listed).__name__)
            else:
                for name, digest in listed.items():
                    if not isinstance(digest, str):
                        errs.append("bundles[%r] 的摘要不是字符串" % name)
            return errs
        return list(schema_validate(kind, doc))
    return ["不认识的产物类型：%s" % p]
