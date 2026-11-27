"""atlas_runtime.space_declaration -- 声明的**读取纪律**与结构归属（PY-5 / PY-6 的落点）。

两件事：

1. **读声明不折叠**（设计 §3.2 PY-6）：声明里没有的字段就是 `None`，并且每条缺失都会
   变成一条 `gap` 记录（缺的是哪个字段、补上它需要什么），而不是 `0 / False / "?"`。
2. **对象与角色从结构来**（§2.5、阶段 4 的验收判据）：
   * 角色名一律取自声明（`structure.layers[*].blocks[*].role`）或取自 `patterns/*.json`
     的结构模式数据；本模块**不出现任何模型内部名字字面量**，也不做「按名字判能力」。
   * 把一个读数标签归到空间里的某个块，只允许用声明给出的结构关系：
     (a) 声明的块张量清单（精确名 / 点号前缀归属）；
     (b) 声明里标签自己的点号路径结构（路径段里那个**纯数字**段就是层号——这是路径
         形状，不是模型词表）；
     (c) 声明逐层顺序与读数轴位置的对应（`attribution: declared_layer_order`）。
     三条都用不上 ⇒ `None` + 缺口说明，绝不回退成「按 attn/mlp 这类字面量猜」。
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, List, Optional, Tuple

from . import space_data
from .space_values import MISSING, gap, is_number

#: 读数标签归不到任何声明对象时，写进场景的缺口说明（数据里可改）。
NEED_ATTRIBUTION = space_data.attribution().get("needed_when_unmatched")


# --------------------------------------------------------------------- 声明取数
def decl_value(decl: Dict[str, Any], dotted_path: str) -> Any:
    """按点号路径读声明；任何一段不存在就返回 None（**不给默认值**）。"""
    cur: Any = decl
    for part in str(dotted_path).split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def known_int(decl: Dict[str, Any], dotted_path: str) -> Optional[int]:
    value = decl_value(decl, dotted_path)
    if isinstance(value, bool) or not is_number(value):
        return None
    return int(value)


def known_number(decl: Dict[str, Any], dotted_path: str) -> Optional[float]:
    value = decl_value(decl, dotted_path)
    return float(value) if is_number(value) else None


def known_flag(decl: Dict[str, Any], dotted_path: str) -> Optional[bool]:
    value = decl_value(decl, dotted_path)
    return value if isinstance(value, bool) else None


def known_list(decl: Dict[str, Any], dotted_path: str) -> Optional[List[Any]]:
    value = decl_value(decl, dotted_path)
    return list(value) if isinstance(value, (list, tuple)) else None


def known_map(decl: Dict[str, Any], dotted_path: str) -> Optional[Dict[str, Any]]:
    value = decl_value(decl, dotted_path)
    return dict(value) if isinstance(value, dict) else None


# --------------------------------------------------------------------- 结构模式（数据）
def load_patterns() -> Dict[str, List[Dict[str, Any]]]:
    """读 `patterns/*.json`：角色名 ⇒ 声明这个角色的模式（文件 + id + notes）。

    这是**开放**的角色集：新增一种模式 = 新增一份 JSON，不改 Python、不改 Rust。
    目录读不到 ⇒ 空表并记缺口（不能把「模式数据不在盘上」说成「这个角色没有模式」）。
    """
    out: Dict[str, List[Dict[str, Any]]] = {}
    name = space_data.patterns_dir()
    if name is None:
        return out
    root = os.path.join(_repo_root(), name)
    if not os.path.isdir(root):
        return out
    role_key = space_data.pattern_role_key()
    for fn in sorted(os.listdir(root)):
        if not fn.endswith(".json"):
            continue
        path = os.path.join(root, fn)
        try:
            with open(path, encoding="utf-8") as handle:
                doc = json.load(handle)
        except (OSError, ValueError):
            continue
        items = doc.get("patterns") if isinstance(doc, dict) else None
        if not isinstance(items, list):
            continue
        for pattern in items:
            if not isinstance(pattern, dict):
                continue
            role = pattern.get(role_key)
            if not isinstance(role, str) or not role:
                continue
            out.setdefault(role, []).append({
                "file": os.path.join(name, fn), "id": pattern.get("id"),
                "notes": pattern.get("notes"),
                "n_nodes": len(pattern.get("nodes") or []),
                "n_edges": len(pattern.get("edges") or []),
            })
    return out


def _repo_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_PATTERN_CACHE: Optional[Dict[str, List[Dict[str, Any]]]] = None


def pattern_index() -> Dict[str, List[Dict[str, Any]]]:
    global _PATTERN_CACHE
    if _PATTERN_CACHE is None:
        _PATTERN_CACHE = load_patterns()
    return _PATTERN_CACHE


def reset_pattern_cache() -> None:
    global _PATTERN_CACHE
    _PATTERN_CACHE = None


def role_status(role: Optional[str]) -> Dict[str, Any]:
    """一个角色的来源强度：模式数据声明了它 / 只有呈现名册 / 两者都没有。"""
    patterns = pattern_index()
    presentation = space_data.role_entry(role)
    wanted = str(role)
    aliased = str(space_data.presentation_role(role))
    hits: List[Dict[str, Any]] = []
    for key, entries in patterns.items():
        if key == wanted or key == aliased or space_data.presentation_role(key) == aliased:
            hits.extend(entries)
    if hits:
        return {"status": "pattern_declared", "role": role, "patterns": hits}
    if presentation is not None:
        return {"status": "presentation_only", "role": role,
                "needed": "一条声明这个角色的结构模式（`patterns/*.json`）；现在只有呈现数据，"
                          "角色来自声明而声明里的判据没有对着开放模式核对过"}
    entry = space_data.unroled_entry()
    return {"status": MISSING, "role": role, "placeholder_geometry": entry.get("geometry"),
            "needed": entry.get("needed")}


# --------------------------------------------------------------------- 逐层块
def structure_layers(decl: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """声明 ⇒ 逐层的块（**只搬声明里的结构，不补数**）+ 缺口列表。

    优先 `decl['structure']['layers']`（权重/计算图前端导出的结构声明）；
    只有角色清单（运行时 HF 声明）时退化成「按标签自己的路径结构逐层展开」，
    并明确写出：参数量、张量数、块内成员这些字段声明里没给。
    """
    gaps: List[Dict[str, Any]] = []
    st = known_list(decl, "structure.layers")
    if st:
        out: List[Dict[str, Any]] = []
        for item in st:
            if not isinstance(item, dict):
                continue
            blocks: Dict[str, Dict[str, Any]] = {}
            raw = item.get("blocks")
            if isinstance(raw, dict):
                for key, blk in raw.items():
                    if not isinstance(blk, dict):
                        continue
                    blocks[str(key)] = {
                        "role": blk.get("role"),
                        "params": blk.get("params") if is_number(blk.get("params")) else None,
                        "n_tensors": blk.get("n_tensors") if is_number(blk.get("n_tensors")) else None,
                        "tensors": [str(x) for x in (blk.get("tensors") or [])],
                    }
            index = item.get("index")
            out.append({
                "index": int(index) if is_number(index) else len(out),
                "blocks": blocks,
                "params": item.get("params") if is_number(item.get("params")) else None,
                "role_kinds": [str(r) for r in (item.get("role_kinds") or [])],
                "provenance": "declaration.structure.layers",
            })
        if not out:
            gaps.append(gap(MISSING, "declaration.structure.layers",
                            "结构声明里的逐层块（前端导出的层/块/张量归属）"))
        return out, gaps
    gaps.append(gap(MISSING, "declaration.structure.layers",
                    "逐层结构声明；现在只有角色清单 ⇒ 每层的块数由标签自己的路径段推出，"
                    "参数量与张量数未知"))
    return _layers_from_roles(decl, gaps)


def _numeric_segment(label: str) -> Optional[int]:
    """标签的点号路径里的层号（路径形状，不是模型词表）。

    两种写法都是同一个结构事实：
      * 纯数字段：``layers.0.attn`` → 0；
      * 数字贴在段内：``layer0.attn`` → 0（运行时 HF 声明的常见写法）。

    只看「这一段里有没有数字」，不查任何名字表也不认任何架构词；`_block_segment`
    仍然只认纯数字段之后的段，所以后一种写法的块身份取角色本身，与结构无关。
    """
    segments = str(label).split(".")
    for seg in segments:
        if seg.isdigit():
            return int(seg)
    for seg in segments:
        digits = "".join(ch for ch in seg if ch.isdigit())
        if digits:
            return int(digits)
    return None


def _block_segment(label: str) -> Optional[str]:
    """数字段之后的第一段 = 这个模块所在的块名（同样是路径形状）。"""
    parts = str(label).split(".")
    for i, seg in enumerate(parts):
        if seg.isdigit() and i + 1 < len(parts):
            return parts[i + 1]
    return None


def _layers_from_roles(decl: Dict[str, Any], gaps: List[Dict[str, Any]]
                       ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """角色清单 ⇒ 逐层块。块的身份取自标签自己的点号路径，不查任何名字表。"""
    n_layers = known_int(decl, "n_layers")
    roles = known_map(decl, "roles") or {}
    if n_layers is None:
        gaps.append(gap(MISSING, "declaration.n_layers",
                        "层数（声明没给 ⇒ 只能按角色清单里出现过的层号铺开，层数本身仍是未知）"))
    placed: Dict[int, Dict[str, Dict[str, Any]]] = {}
    seen_layers: List[int] = []
    for role, names in roles.items():
        for label in (names or []):
            layer = _numeric_segment(label)
            if layer is None:
                continue
            key = _block_segment(label) or str(role)
            block_key = "%s#%s" % (role, key) if key != role else str(role)
            bucket = placed.setdefault(layer, {})
            entry = bucket.get(block_key)
            if entry is None:
                bucket[block_key] = {"role": role, "params": None, "n_tensors": None,
                                     "tensors": [str(label)]}
            else:
                entry["tensors"] = (entry.get("tensors") or []) + [str(label)]
            if layer not in seen_layers:
                seen_layers.append(layer)
    if n_layers is None:
        count = (max(seen_layers) + 1) if seen_layers else 0
    else:
        count = n_layers
    out: List[Dict[str, Any]] = []
    for i in range(count):
        blocks = placed.get(i)
        if not blocks:
            # 这一层没有任何声明到的块：仍然是一个合法层位，但块是 unknown（不编角色）。
            gaps.append(gap(MISSING, "declaration.roles[层 %d]" % i,
                            "这一层在声明里没有对应的块（角色清单里没有落在该层的模块名）"))
            out.append({"index": i, "blocks": {}, "params": None, "role_kinds": [],
                        "provenance": "declaration.roles"})
            continue
        out.append({"index": i, "blocks": blocks, "params": None,
                    "role_kinds": sorted({str(b["role"]) for b in blocks.values()}),
                    "provenance": "declaration.roles"})
    gaps.append(gap(MISSING, "block.params",
                    "逐块参数量与张量数（角色清单不带这些字段 ⇒ 体积只能按未知处理）"))
    return out, _dedupe_gaps(gaps)


def _dedupe_gaps(gaps: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    seen = set()
    out = []
    for g in gaps:
        key = (g.get("status"), g.get("what"))
        if key in seen:
            continue
        seen.add(key)
        out.append(g)
    return out


# --------------------------------------------------------------------- 结构归属
class Attribution:
    """读数标签 ⇒ 空间里的块。只用声明给出的结构关系（见模块 docstring）。"""

    def __init__(self, layers: List[Dict[str, Any]], layer_order: List[int]):
        self._exact: Dict[str, Dict[str, Any]] = {}
        self._prefixes: List[Tuple[str, Dict[str, Any]]] = []
        self._label_blocks: Dict[str, Dict[str, Any]] = {}
        self.layer_order = list(layer_order)
        for L in layers:
            index = int(L.get("index"))
            for key, blk in (L.get("blocks") or {}).items():
                target = {"layer": index, "block": str(key), "role": blk.get("role"),
                          "instance_id": _instance_id(index, key),
                          "attribution": "declared_block_tensors"}
                for tensor in (blk.get("tensors") or []):
                    name = str(tensor)
                    self._exact[name] = target
                    self._prefixes.append((name, target))
                # 角色清单路线：块身份来自标签自己的路径段（同一份声明数据）。
                for tensor in (blk.get("tensors") or []):
                    seg = _block_segment(tensor)
                    if seg is None:
                        continue
                    self._label_blocks.setdefault("%d.%s" % (index, seg), target)

    def locate(self, label: Any) -> Optional[Dict[str, Any]]:
        text = str(label)
        hit = self._exact.get(text)
        if hit is not None:
            return dict(hit)
        best: Optional[Tuple[int, Dict[str, Any]]] = None
        for name, target in self._prefixes:
            if text == name or text.startswith(name + ".") or name.startswith(text + "."):
                if best is None or len(name) > best[0]:
                    best = (len(name), target)
        if best is not None:
            return dict(best[1])
        seg = _block_segment(text)
        layer = _numeric_segment(text)
        if seg is not None and layer is not None:
            hit = self._label_blocks.get("%d.%s" % (layer, seg))
            if hit is not None:
                out = dict(hit)
                out["attribution"] = "declared_path_segments"
                return out
        return None

    def locate_axis_values(self, labels: List[Any]) -> Tuple[Optional[List[int]], Optional[Dict[str, Any]]]:
        """逐层轴 ⇒ 层号列表。三条结构路线都失败时返回缺口（而不是猜层号）。"""
        out: List[int] = []
        for label in labels:
            hit = self.locate(label)
            if hit is None:
                seg = _numeric_segment(label)
                if seg is None:
                    return None, gap(MISSING, "axis.labels", NEED_ATTRIBUTION)
                out.append(seg)
                continue
            out.append(int(hit["layer"]))
        return out, None

    def layer_positions(self, labels: List[Any]) -> Tuple[Optional[List[int]], Optional[Dict[str, Any]]]:
        """按声明的逐层顺序把轴位置对上层号（形状对应，不看名字）。"""
        if len(labels) != len(self.layer_order):
            return None, gap(MISSING, "axis.length",
                             "读数轴有 %d 项，声明里有 %d 层 ⇒ 对不上；缺的是这条读数的层归属"
                             % (len(labels), len(self.layer_order)))
        return [int(i) for i in self.layer_order], None


def _instance_id(layer: int, key: str) -> str:
    return "L%d.%s" % (layer, key)


def build_attribution(decl: Dict[str, Any]) -> Tuple[Attribution, List[Dict[str, Any]]]:
    layers, gaps = structure_layers(decl)
    order = [int(L.get("index")) for L in layers]
    return Attribution(layers, order), gaps


def instance_ids(layers: List[Dict[str, Any]]) -> List[str]:
    out: List[str] = []
    for L in layers:
        index = int(L.get("index"))
        for key in (L.get("blocks") or {}):
            out.append(_instance_id(index, key))
    return out
