# -*- coding: utf-8 -*-
"""节点解析：把声明（角色 / 精确路径 / 正则）落到具体 ``nn.Module``。

三条硬约束：

1. **只解析模块**：``input`` / ``output`` 端口语义由 attachment 决定，resolver
   不区分端口，只回答“这串 target 落在哪些模块上”；
2. **一次遍历**：:class:`TreeIndex` 在构造时 ``named_modules()`` 一次，建立
   ``path -> module`` 与 ``role -> [path]`` 的索引；之后的每个节点解析都是查表，
   不再重复遍历（大模块树上这决定了 attach 的复杂度从 O(节点×层) 降到 O(层)）；
3. **selector 过滤**：``selector="layers.3"`` 或 ``selector=r"layers\\.\\d+$"``
   把角色/正则的匹配结果再按“层号”或“名字正则”收窄，换模型家族不改代码。
"""
from __future__ import annotations
from .. import data_tables

import re
from typing import Any, Dict, List, Optional, Pattern, Sequence, Tuple


from .contracts import NodeSpec

__all__ = data_tables.ref("protocol_tables", "resolver.__all__", kind="list")


class TreeIndex:
    """模块树的只读索引：构造时遍历一次，之后全是查表。

    ``path -> module`` 保留 ``named_modules()`` 的顺序（父在前、子在后）；
    ``role -> [path]`` 来自 manifest 的 ``roles``；``children`` 记录父子关系，
    供 selector 的“层号 / 名字”过滤使用。
    """

    def __init__(self, model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                 *, named_modules=None):
        self.model = model
        self.manifest = manifest or {}
        source = named_modules if named_modules is not None else model.named_modules
        # —— 唯一一次全树遍历 ——
        self.modules: Dict[str, nn.Module] = dict(source())
        # 同名模块在不同路径下会出现多次；按对象记录它第一次出现的路径。
        self.by_id: Dict[int, str] = {}
        for path, module in self.modules.items():
            self.by_id.setdefault(id(module), path)
        self.roles: Dict[str, List[str]] = {}
        for role in (self.manifest.get("roles") or {}):
            self.roles[str(role)] = self._role_paths_of(role, self.manifest)
        self.children: Dict[str, List[str]] = {}
        for path in self.modules:
            parent = path.rsplit(".", 1)[0] if "." in path else ""
            self.children.setdefault(parent, []).append(path)

    def _role_paths_of(self, role: str, manifest: Dict[str, Any]) -> List[str]:
        """按**给定声明**解释角色，只保留索引里确实存在的模块路径。

        不遍历模块树：查的是构造时那一次遍历留下的表。
        """
        names = (manifest.get("roles") or {}).get(role) or ()
        if isinstance(names, str):
            names = [names]
        return [n for n in names if n in self.modules]

    def path_of(self, module: nn.Module) -> Optional[str]:
        """模块对应的路径（以首次遍历到的为准）。"""
        return self.by_id.get(id(module))

    def paths(self) -> List[str]:
        return list(self.modules)

    def get(self, path: str) -> Optional[nn.Module]:
        return self.modules.get(path)

    def role_paths(self, role: str,
                   manifest: Optional[Dict[str, Any]] = None) -> List[str]:
        """角色路径列表。

        显式给 ``manifest`` 时以它为准：索引可能是别人按另一份声明建的，
        角色的解释权属于当前 resolver，不属于索引构造时的那份声明。
        不给时沿用索引构造时的角色表。
        """
        if manifest is None:
            return list(self.roles.get(role, ()))
        return self._role_paths_of(role, manifest or {})

    def is_strict_ancestor(self, parent: str, child: str) -> bool:
        return parent != child and child.startswith(parent + ".")


def _layer_number(path: str) -> Optional[int]:
    """从路径里取“层号”：优先取 ``…layers.3…`` / ``…h.3…`` 里的数字段。"""
    parts = path.split(".")
    for part in parts:
        if part.isdigit():
            return int(part)
    return None


def _layer_pattern(number: int) -> Pattern:
    """层号 → 名字正则：``…<section>.3.<…>``（任何 section 名都认）。"""
    return re.compile(r"(?:^|\.)%d(?=\.|$)" % int(number))


def parse_selector(selector: Any) -> Tuple[str, Any]:
    """把 selector 规范化成 ``(kind, value)``，kind ∈ {``layer``, ``name``, ``none``}。

    接受：

    * ``None`` / ``""``：不过滤；
    * ``int`` 或纯数字串（``3``）：层号；
    * ``"layers.3"`` / ``"layers[3]"`` / ``"h.3"``：层号（section 名任意）；
    * 其它字符串：名字正则（编译失败 → ValueError，明确报错而不是静默不过滤）；
    * ``re.Pattern``：直接用；
    * ``{"layer": 3}`` / ``{"layers": [1, 3]}`` / ``{"name": "…"}``：显式形式；
    * 列表：全为层号 → 层号集合；混有名字 → 都折成正则集合。
    """
    if selector is None or selector == "":
        return "none", None
    if isinstance(selector, bool):
        raise ValueError("无法识别的 selector: %r" % (selector,))
    if isinstance(selector, int):
        return "layer", int(selector)
    if isinstance(selector, re.Pattern):
        return "name", [selector]
    if isinstance(selector, dict):
        if "layer" in selector:
            return "layer", int(selector["layer"])
        if "layers" in selector:
            return "layer", [int(v) for v in selector["layers"]]
        if "name" in selector:
            return parse_selector(selector["name"])
        raise ValueError("selector dict 只接受 layer / layers / name: %r" % (selector,))
    if isinstance(selector, (list, tuple)):
        items = list(selector)
        if not items:
            return "none", None
        parsed = [parse_selector(item) for item in items]
        if all(kind == "layer" for kind, _ in parsed):
            numbers = []
            for _kind, value in parsed:
                numbers.extend(value if isinstance(value, (list, tuple)) else [value])
            return "layer", [int(v) for v in numbers]
        patterns = []
        for kind, value in parsed:
            if kind == "layer":
                numbers = value if isinstance(value, (list, tuple)) else [value]
                patterns.extend(_layer_pattern(int(v)) for v in numbers)
            else:
                patterns.extend(value)
        return "name", patterns
    if isinstance(selector, str):
        text = selector.strip()
        if re.fullmatch(r"\d+", text):
            return "layer", int(text)
        match = (re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\[\s*(\d+)\s*\]", text)
                 or re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*\.(\d+)", text))
        if match:
            return "layer", int(match.group(1))
        try:
            return "name", [re.compile(text)]
        except re.error as exc:
            raise ValueError("selector 正则无效 %r: %s" % (selector, exc)) from exc
    raise ValueError("无法识别的 selector: %r" % (selector,))


def matches_selector(path: str, kind: str, value: Any) -> bool:
    """判断一个模块路径是否命中 selector（``none`` 恒为真）。"""
    # kind ⇒ 判定函数（查表，不是 name-dispatch 链；PY-4）。
    def _none():
        return True

    def _layer():
        numbers = value if isinstance(value, (list, tuple)) else [value]
        return _layer_number(path) in set(int(v) for v in numbers)

    def _name():
        patterns = value if isinstance(value, (list, tuple)) else [value]
        return any(p.search(path) for p in patterns)

    handlers = {"none": _none, "layer": _layer, "name": _name}
    handler = handlers.get(kind)
    if handler is None:
        raise ValueError("未知 selector kind: %s" % kind)
    return handler()


class NodeResolver:
    """把 :class:`NodeSpec` 解析成模块；不做端口区分，不做附着。"""

    def __init__(self, model: nn.Module, manifest: Optional[Dict[str, Any]] = None,
                 *, index: Optional[TreeIndex] = None, named_modules=None):
        self.model = model
        self.manifest = manifest or {}
        self.index = index if index is not None else TreeIndex(model, self.manifest,
                                                               named_modules=named_modules)
        # 兼容旧字段：直接暴露 path -> module 的字典（只读）。
        self.modules = self.index.modules

    # ------------------------------------------------------------------ 解析
    def resolve(self, spec: NodeSpec) -> List[nn.Module]:
        """解析成模块列表（按全树遍历顺序去重）；解析不到返回空列表。"""
        return [self.index.modules[p] for p in self.resolve_paths(spec)]

    def resolve_paths(self, spec: NodeSpec) -> List[str]:
        """解析成模块路径列表（attachment 用它做 fail-closed 与顺序控制）。"""
        kind = spec.target_kind

        # kind ⇒ 解析函数（查表，不是 name-dispatch 链；PY-4）。
        def _module():
            return [spec.target] if spec.target in self.index.modules else []

        def _role():
            return self.index.role_paths(spec.target, self.manifest)

        def _path():
            path = self._walk_path(spec.target)
            return [path] if path is not None else []

        def _regex():
            return self._regex_paths(spec.target)

        handlers = {"module": _module, "role": _role, "path": _path, "regex": _regex}
        handler = handlers.get(kind)
        if handler is None:
            raise ValueError("unknown node target kind: %s" % kind)
        return self._filter(handler(), spec, kind)

    def _walk_path(self, path: str) -> Optional[str]:
        """按属性/下标走一遍对象树，再用对象身份回查索引路径。

        返回值一定是 ``named_modules()`` 里的模块（不引入第二次全树遍历）；
        走不到、或走到的不是模块，返回 ``None``。
        """
        import torch.nn as nn
        if path in self.index.modules:
            return path
        current: Any = self.model
        for part in path.split("."):
            if isinstance(current, (nn.ModuleList, list, tuple)):
                if not part.isdigit():
                    return None
                index = int(part)
                if index >= len(current):
                    return None
                current = current[index]
                continue
            try:
                current = getattr(current, part)
            except AttributeError:
                return None
        if not isinstance(current, nn.Module):
            return None
        return self.index.path_of(current)

    def _regex_paths(self, pattern: str) -> List[str]:
        compiled = pattern if isinstance(pattern, re.Pattern) else re.compile(pattern)
        return [p for p in self.index.modules if compiled.search(p)]

    def _filter(self, paths: Sequence[str], spec: NodeSpec, kind: str) -> List[str]:
        """应用 selector；``module`` 精确路径不受 selector 影响（显式即精确）。

        selector 可以写在 ``spec.selector``（首选），也可以放在
        ``spec.metadata['selector']``（从 plan 读入时的兼容位置）。
        """
        seen = set()
        ordered: List[str] = []
        for path in paths:
            if path not in seen:
                seen.add(path)
                ordered.append(path)
        selector = spec.selector
        if selector is None:
            selector = (spec.metadata or {}).get("selector")
        # 注意 ``selector=0`` 是合法层号（``if selector:`` 会把它当成"没有 selector"）。
        if kind == "module" or selector is None or selector == "":
            return ordered
        sel_kind, sel_value = parse_selector(selector)
        return [p for p in ordered if matches_selector(p, sel_kind, sel_value)]

    # ------------------------------------------------------------------ 描述
    def describe(self, spec: NodeSpec) -> Dict[str, Any]:
        """只读描述：解析到几个模块、分别是哪些路径、端口与 selector 是什么。"""
        try:
            paths = self.resolve_paths(spec)
            error = None
        except (ValueError, re.error) as exc:  # 解析失败也是数据：报 missing + 原因
            paths, error = [], str(exc)
        selector = spec.selector if spec.selector is not None else (spec.metadata or {}).get("selector")
        try:
            selector_kind = parse_selector(selector)[0]
        except ValueError:
            selector_kind = "invalid"
        row = {
            "id": spec.id,
            "target": spec.target,
            "target_kind": spec.target_kind,
            "port": spec.port,
            "selector": selector,
            "selector_kind": selector_kind,
            "resolved": len(paths),
            "module_paths": paths,
            "mode": spec.mode.value,
            "phase": spec.phase.value,
            "status": "ok" if paths else "missing",
        }
        if error is not None:
            row["error"] = error
        return row
