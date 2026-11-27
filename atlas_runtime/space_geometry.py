"""atlas_runtime.space_geometry -- 空间坐标与体积：**归一化全部走 IR 公式**。

设计 §3.2 PY-1：「不访问模型、仅由已有值算出」的量都是 L2。层号除以层数、块参数量除以
参照参数量、按深度调明度——这些以前都在 Python 里除，现在都点名 `atlas.*` 公式，
由唯一的 `atlas` 二进制求值（`space_ir.SpaceIr`），结果自带 computation 出处。

口径参数（居中量、体积映射的 a/b、明度衰减的 a/b、退化坐标）全部来自
`space_roster.json` 的 `layout` 段：摆在数据里，不藏在实现里（设计 §2.1）。

**退化与缺失**：分母为 0 或未知（只有一层、层数没声明、块参数量没声明）时，
这里不请求任何除法，直接给出 `undetermined` / `missing`，坐标退回数据声明的退化值，
并把「用了退化值」这件事写进实例。绝不出现 `1/(n-1)` 除零、也不把未知当 0。

留下的唯一 Python 算术是「每个颜色通道乘以同一个 IR 求出的因子」——那是渲染通道缩放，
不产生任何关于模型的新数；因子的来源仍然逐条写在 provenance 里。
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from . import space_data
from .space_ir import NodeRef, SpaceIr
from .space_values import UNDETERMINED, MISSING, gap, is_number

STATUS_OK = "ok"


class Derived:
    """一个派生几何量：要么有 IR 求出的值，要么带着「为什么没有」。"""

    def __init__(self, ir: SpaceIr, ref: Optional[NodeRef] = None,
                 gap_info: Optional[Dict[str, Any]] = None,
                 fallback: Optional[float] = None):
        self._ir = ir
        self._ref = ref
        self._gap = gap_info
        self._fallback = fallback
        self.used_fallback = False

    @property
    def ok(self) -> bool:
        return self._gap is None and self._ref is not None

    @property
    def value(self) -> Optional[float]:
        if not self.ok:
            return None
        return self._ir.value(self._ref)

    @property
    def status(self) -> str:
        if not self.ok:
            return (self._gap or {}).get("status") or MISSING
        item = self._ir.result(self._ref)
        return str(item.get("status") or UNDETERMINED) if item.get("value") is None else STATUS_OK

    @property
    def gap(self) -> Optional[Dict[str, Any]]:
        if self.ok:
            item = self._ir.result(self._ref)
            return None if item.get("value") is not None else item
        return self._gap

    def provenance(self) -> Dict[str, Any]:
        if self.ok:
            return self._ir.provenance(self._ref)
        return {"source": "geometry.undetermined", "status": self.status,
                "reason": (self.gap or {}).get("reason"), "needed": (self.gap or {}).get("needed")}

    def meta(self) -> Dict[str, Any]:
        """进场景 meta 的一句话：值 / 单位 / 公式 / 出处（或缺口）。"""
        if self.ok and self.value is not None:
            return {"value": self.value, "unit": (self._ir.result(self._ref) or {}).get("unit"),
                    "ir": self._ir.provenance(self._ref), "used_fallback": self.used_fallback}
        out = dict(self.gap or gap(UNDETERMINED, "geometry", "IR 求值通道"))
        out["used_fallback"] = self.used_fallback
        return out

    def coordinate(self, digits: int = 4) -> Optional[float]:
        """渲染坐标：有值就舍入；没值时退回数据声明的退化值并标 used_fallback。"""
        value = self.value
        if value is not None:
            return round(float(value), digits)
        if self._fallback is None:
            return None
        self.used_fallback = True
        return float(self._fallback)


class Placer:
    """把「层号 / 块序号 / 参数量」变成空间坐标与体积（全部经 IR）。"""

    def __init__(self, ir: SpaceIr, spec: Optional[Dict[str, Any]] = None):
        self.ir = ir
        self.spec = spec if spec is not None else space_data.layout()

    # ------------------------------------------------------------------ 深度轴
    def depth(self, layer: int, n_layers: Optional[int]) -> Derived:
        z = self.spec.get("z") or {}
        den = None if n_layers is None else int(n_layers) - 1
        if den is None:
            return Derived(self.ir, gap_info=gap(
                MISSING, "n_layers", "声明里的层数（没有层数就没有深度轴）"))
        if den == 0:
            coord = z.get("single_layer_coordinate")
            if coord is None:
                return Derived(self.ir, gap_info=gap(
                    MISSING, "depth.single_layer_coordinate",
                    "只有一层 ⇒ 1/(n-1) 没有定义；单层深度坐标需要一个口径参数"))
            return Derived(self.ir, gap_info=gap(
                UNDETERMINED, "depth.spacing",
                "只有一层 ⇒ 1/(n-1) 没有定义；深度间距不可由层数归一（缺的是别的口径声明）",
            ), fallback=float(coord))
        ref = self.ir.request(z.get("fraction_formula") or "ratio",
                              [("x", int(layer), "count"), ("y", den, "count")],
                              out_unit="ratio", what="depth.fraction",
                              estimator="ir.space.depth")
        return Derived(self.ir, ref=ref)

    # ------------------------------------------------------------------ 横向轴
    def lateral(self, index: int, count: int) -> Derived:
        x = self.spec.get("x") or {}
        den = int(count) - 1
        if den == 0:
            coord = x.get("single_block_coordinate")
            if coord is None:
                return Derived(self.ir, gap_info=gap(
                    MISSING, "lateral.single_block_coordinate",
                    "这一层只有一个块 ⇒ 横向坐标需要一个口径参数"))
            return Derived(self.ir, gap_info=gap(
                UNDETERMINED, "lateral.spacing",
                "这一层只有一个块 ⇒ 横向间距没有可归一的跨度"),
                fallback=float(coord))
        frac = self.ir.request(x.get("fraction_formula") or "ratio",
                               [("x", int(index), "count"), ("y", den, "count")],
                               out_unit="ratio", what="lateral.fraction",
                               estimator="ir.space.lateral")
        affine = x.get("center_affine") or {}
        return self._affine(frac, affine, what="lateral.coordinate")

    # ------------------------------------------------------------------ 体积
    def volume(self, params: Optional[float], reference: Optional[float]) -> Derived:
        vol = self.spec.get("volume") or {}
        if not is_number(params):
            return Derived(self.ir, gap_info=gap(
                MISSING, "block.params", "该块的参数量（声明没给 ⇒ 体积只能未知）"))
        if not is_number(reference) or float(reference) == 0.0:
            return Derived(self.ir, gap_info=gap(
                UNDETERMINED, "volume.reference",
                "参照参数量（逐层块参数量的中位）不可用：没有参数量，或参照为零"))
        ratio_ref = self.ir.request(vol.get("ratio_formula") or "ratio",
                                    [("x", float(params), "count"),
                                     ("y", float(reference), "count")],
                                    out_unit="ratio", what="volume.ratio",
                                    estimator="ir.space.volume_ratio")
        return self._affine(ratio_ref, vol.get("size_affine") or {},
                            what="volume.size_factor")

    def reference_volume(self, params: List[float]) -> Derived:
        """参照 = 声明里逐块参数量的中位（`atlas.estimator_median`，不是 Python 的 np.median）。"""
        vol = self.spec.get("volume") or {}
        clean = [float(p) for p in params if is_number(p)]
        if not clean:
            return Derived(self.ir, gap_info=gap(
                MISSING, "volume.reference",
                "逐块参数量（一块都没有 ⇒ 中位不存在；不把参照编成 1）"))
        ref = self.ir.request(vol.get("reference_formula") or "estimator_median",
                              [("x", clean, "count")], out_unit="count",
                              what="volume.reference", estimator="ir.space.volume_reference")
        return Derived(self.ir, ref=ref)

    # ------------------------------------------------------------------ 明度
    def dim(self, depth: Derived) -> Derived:
        color = self.spec.get("color") or {}
        if not depth.ok or depth.value is None:
            return Derived(self.ir, gap_info=depth.gap or gap(
                UNDETERMINED, "color.dim", "深度分数（没有它就没有明度）"))
        return self._affine(depth._ref, color.get("dim_affine") or {}, what="color.dim_factor")

    # ------------------------------------------------------------------ 通用
    def ratio(self, numerator: Any, denominator: Any, unit: str, what: str,
              estimator: str = "") -> Derived:
        """两个已有读数之比（场景里所有「倍/成%/保留比例」都用它，不在 Python 里除）。"""
        if not is_number(numerator) or not is_number(denominator):
            return Derived(self.ir, gap_info=gap(
                MISSING, what, "两个参与相除的读数（其中之一没有有限值）"))
        if float(denominator) == 0.0:
            return Derived(self.ir, gap_info=gap(
                UNDETERMINED, what,
                "分母为零 ⇒ 这个比值在数学上不可识别（不夹一个 epsilon 把它变成数）"))
        ref = self.ir.request("ratio", [("x", float(numerator), unit),
                                        ("y", float(denominator), unit)],
                              out_unit="ratio", what=what, estimator=estimator)
        return Derived(self.ir, ref=ref)

    def aggregate(self, formula: str, values: List[float], unit: str, what: str,
                  estimator: str = "") -> Derived:
        """逐块/逐层的聚合（中位、均值、最大、最小、求和）都由 IR 公式求值。"""
        clean = [float(v) for v in values if is_number(v)]
        if not clean:
            return Derived(self.ir, gap_info=gap(
                MISSING, what, "这个量所需的读数（一个有限值都没有；不把空聚合编成 0）"))
        ref = self.ir.request(formula, [("x", clean, unit)], out_unit=None,
                              what=what, estimator=estimator or ("ir.%s" % formula))
        return Derived(self.ir, ref=ref)

    def _affine(self, ref: NodeRef, spec: Dict[str, Any], what: str) -> Derived:
        a = spec.get("a")
        b = spec.get("b")
        if not is_number(a) or not is_number(b):
            return Derived(self.ir, gap_info=gap(
                MISSING, what, "口径参数 a/b（`space_roster.json` 的 layout 段没给）"))
        out = self.ir.request(spec.get("formula") or "affine",
                              [("x", ref, "ratio"), ("a", float(a), "scalar"),
                               ("b", float(b), "ratio")],
                              out_unit="ratio", what=what,
                              estimator="ir.space.%s" % what)
        return Derived(self.ir, ref=out)

    def resolve(self) -> None:
        self.ir.resolve()
