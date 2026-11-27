"""atlas_runtime.contract -- 权威契约（Snapshot / Bundle / Caliber / Provenance / Criterion）

**这个文件是整个运行时的地基，子代理与判据都必须服从它。**

设计目标（对应"任何模型进来都能自己解剖、自己算好"）：
  * **自描述**：每个量自带 轴(axes) + 口径(caliber) + 溯源(provenance) ⇒ 不依赖"某个脚本作者知道它是什么"
  * **口径机器强制**：判据声明自己需要的口径，bundle 的口径不符 ⇒ 拒绝出数（把踩过的坑机器化）
  * **判据是纯函数**：judge = f(bundles)，不 import torch、不碰模型 ⇒ 换 checkpoint 只换 bundle
  * **零 GPU 可求值**：契约层与判据层纯 CPU

**版本与字段契约不在这里定义**（PY-7 / PROTOCOL §3）：`SNAPSHOT_SCHEMA` / `BUNDLE_SCHEMA`
与必填字段都来自 `atlas_runtime.contract.generated`，那个模块由
`scripts/gen_python_contract.py` 从 `atlas schema --list` 生成。以前这里写死
`atlas.bundle/1`，而 Rust 与 worker 都在发 `atlas.bundle/2` —— 同一契约两个来源必然漂移。
`integration/tests/test_contract_generated.py` 会重跑生成器并比对，漂了就红。

判据（Criterion）在 Rust 注册表里**没有**对应契约：`atlas.criterion/1` 是 Python 自定的版本号，
已删除；判据的 L3 语义按设计 §3.2 PY-2 归 Rust 组件，恢复前它不再对外声明契约身份。
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

class _LazyNumpy:
    """第一次真的取 np.<attr> 时才导入 numpy（PY-10b 的惰性要求）。"""

    def __init__(self):
        self._module = None

    def __getattr__(self, item):
        if self._module is None:
            import importlib
            self._module = importlib.import_module("numpy")
        return getattr(self._module, item)


np = _LazyNumpy()

from .generated import SCHEMA_IDS, SCHEMA_SHAPE, required_fields

SNAPSHOT_SCHEMA = SCHEMA_IDS["snapshot"]
BUNDLE_SCHEMA = SCHEMA_IDS["bundle"]

# 单位是**开放词表**（ATLAS.md §3）：这里不维护允许名单。
# 量的维度是否成立由 Rust 的公式类型检查决定（`log/exp/softmax` 只接受无量纲输入），
# Python 侧再挂一张名单就是第二套类型规则，且会挡掉合法的新单位。
#: 单位名单已从契约层移除；需要一个可检查的单位规则时，写 IR 公式由 CLI 检查。
#: 判据（Criterion）同理：它没有 Rust 契约，所以不带自定版本号（见下方 Judgment 的说明）。


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def check_contract(kind: str, doc: dict, carried_elsewhere=()) -> None:
    """按**生成的**契约检查必填字段；缺字段就抛错，不补默认值。

    字段清单来自 `atlas_runtime.contract.generated`（由 `atlas schema --list` /
    `atlas schema --all` 生成），所以 Python 侧不可能再悄悄定义一套字段标准（PY-7）。

    `carried_elsewhere` 只用于**指明**那些按 PROTOCOL §1.2 走带外存储的字段：
    snapshot 的 bundle 把数值载荷放在同名的 `.npz` 边车文件里，因此内联 JSON 不带
    `value`。这里把它显式列出来、而不是把整条检查放宽：其余必填字段仍然一个都不能少，
    边车文件缺失时 `Snapshot.load` 会读不到值（不补 0）。
    """
    skip = set(carried_elsewhere)
    missing = [name for name in required_fields(kind)
               if name not in doc and name not in skip]
    if missing:
        raise ValueError("产物不满足生成的契约 %s（%s）：缺字段 %s"
                         % (kind, SCHEMA_IDS.get(kind, "?"), ", ".join(sorted(missing))))


def _sha(obj: Any, n: int = 16) -> str:
    h = hashlib.sha256()
    h.update(repr(obj).encode("utf-8"))
    return h.hexdigest()[:n]


# --------------------------------------------------------------------------- 口径
#: `caliber.extra` 里放**估计器定义摘要**的键。这是 wire 上的契约词汇，出处在 Rust：
#: `crates/atlas-core/src/definition.rs:29`（`ESTIMATOR_DIGEST_KEY`），比较链路按它取身份
#: （`Caliber::estimator_identity()` / `estimator_admission()`）。这里只登记名字，判定规则不复制。
ESTIMATOR_DIGEST_KEY = "estimator_digest"
#: 聚合口径的定义摘要键（同上，Rust 侧 `AGGREGATION_DIGEST_KEY`）。
AGGREGATION_DIGEST_KEY = "aggregation_digest"


@dataclass
class Caliber:
    """口径：读数**怎么算出来的**。判据靠它拒绝不可比的求值。

    五个字段都是**必填**（`field(kw_only=True)` 且没有默认值），因为 Rust 的
    `Caliber`（`crates/atlas-core/src/bundle.rs`）五个都没有 `serde(default)`：
    Python 里写一个 `n: int = 0` 就等于给没声明的读数编一个「量过 0 行」的事实，
    写 `estimator: str = "?"` 就等于把一个占位符当成估计器名 —— 而同一份缺字段的
    产物交给 `atlas` 是拒收的。两套标准里更松的那套不会成为被检验的那套。
    「确实没有行集/估计器」要由调用方**明写**哨兵（`"?"`）而不是靠缺省得到，
    `Bundle.validate()` 据此仍然拒收。
    """
    estimator: str = field(kw_only=True)              # 估计器名（如 atlas_forward.run_row / rng.LOOSupply）
    rowset: str = field(kw_only=True)                 # 行集口径（如 pool_compliant 96 行 / FINAL3 10,104 章）
    n: int = field(kw_only=True)                      # 参与聚合的位置 / 行数
    aggregation: str = field(kw_only=True)            # 聚合口径（如 mean_over_rows(mean_over_positions)）
    scope: str = field(kw_only=True)                  # 'train' | 'generalization' | 'n/a'（训练口径 vs LOO 口径）
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    #: Rust 的 `Caliber` 必填面（`crates/atlas-core/src/bundle.rs`，没有 `serde(default)`）：
    #: wire 上缺一个就是产物不合格，**不在 Python 补默认值**。补出来的 `n=0` / `"?"`
    #: 会被下游当成「量过 0 行」「估计器叫 ?」的事实，而 Rust 侧同一份产物直接拒收。
    REQUIRED_FIELDS = ("estimator", "rowset", "n", "aggregation", "scope")

    @staticmethod
    def from_dict(d: dict) -> "Caliber":
        raw = dict(d or {})
        missing = [key for key in Caliber.REQUIRED_FIELDS if key not in raw]
        if missing:
            raise ValueError("口径缺字段 %s：Rust 的 Caliber 要求逐个声明，不补默认值"
                             % ", ".join(missing))
        return Caliber(estimator=raw["estimator"], rowset=raw["rowset"], n=int(raw["n"]),
                       aggregation=raw["aggregation"], scope=raw["scope"],
                       extra=dict(raw.get("extra") or {}))

    def compatible_with(self, other: "Caliber", keys=("scope",)) -> List[str]:
        """返回不兼容的口径字段名列表（空 = 可比）。"""
        bad = []
        for k in keys:
            a, b = getattr(self, k, "n/a"), getattr(other, k, "n/a")
            if a not in ("n/a", "?") and b not in ("n/a", "?") and a != b:
                bad.append(k)
        return bad

    def with_estimator_digest(self, digest: str) -> "Caliber":
        """把估计器的**定义摘要**写进 `extra`，返回新对象（不改原口径）。

        这是设计 §2.3 要的「生产者默认写法」：读数出到 wire 上时带上定义摘要，比较链路才不必
        退化成「估计器名字相等」。摘要的取值只有一条来源（`ir_eval.definition_digest`，即
        `atlas formula list --json` 的 `digest`），这里不计算、也不接受空串 —— 空串会被
        Rust 侧当没有摘要，那与「生产者忘了盖章」在产物里长得一模一样。
        """
        text = str(digest)
        if not text.startswith("sha256:"):
            raise ValueError("定义摘要必须是 `sha256:…`（由规范化算出），得到 %r" % (digest,))
        extra = dict(self.extra)
        extra[ESTIMATOR_DIGEST_KEY] = text
        return dataclasses.replace(self, extra=extra)


# --------------------------------------------------------------------------- 溯源
@dataclass
class Provenance:
    artifact: str = ""                   # 产物文件
    script: str = ""                     # 产出它的脚本
    model_hash: str = ""                 # 模型/权重哈希
    snapshot_id: str = ""                # 所属快照 id
    created: str = ""
    backend: Optional[str] = None        # 执行后端身份；缺省 = 未声明
    code_version: Optional[str] = None   # 产出该值的代码版本；缺省 = 未声明

    def to_dict(self) -> dict:
        doc = dataclasses.asdict(self)
        return {key: value for key, value in doc.items() if value not in (None, "")}

    @staticmethod
    def from_dict(d: dict) -> "Provenance":
        d = dict(d or {})
        return Provenance(artifact=d.get("artifact", ""), script=d.get("script", ""),
                          model_hash=d.get("model_hash", ""), snapshot_id=d.get("snapshot_id", ""),
                          created=d.get("created", ""),
                          backend=d.get("backend"), code_version=d.get("code_version"))


# --------------------------------------------------------------------------- 轴
@dataclass
class Axis:
    """一条轴（层 / 位置 / 模块 / 行）。"""
    name: str
    labels: List[Any] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {"name": self.name, "labels": list(self.labels)}

    @staticmethod
    def from_dict(d: dict) -> "Axis":
        # 同 Caliber：Rust 的 `Axis { name, labels }` 两个字段都没有 serde(default)，
        # 缺 `labels` 与「声明了 0 个标签」在 wire 上是两件事，不能都读成空列表。
        raw = dict(d or {})
        missing = [key for key in ("name", "labels") if key not in raw]
        if missing:
            raise ValueError("轴缺字段 %s：Rust 的 Axis 要求逐个声明，不补默认值"
                             % ", ".join(missing))
        return Axis(name=raw["name"], labels=list(raw["labels"]))


# --------------------------------------------------------------------------- Bundle
@dataclass
class Bundle:
    """按轴、单位和测量条件组织的数值。"""
    key: str                              # 唯一 id，如 'readout.hit' / 'attn.seg_share'
    value: Any                           # np.ndarray / float / list
    kind: str = "scalar"                  # scalar | vector | matrix | table
    axes: Dict[str, Axis] = field(default_factory=dict)
    # 没有 default_factory：造一个空口径的 bundle 正是 §1.3 不变量 4 要拒的事，
    # 缺它必须在这里就报 TypeError，而不是带着 `?`/0 出厂后再被 validate() 挡下。
    caliber: Caliber = field(kw_only=True)
    provenance: Provenance = field(default_factory=Provenance)
    unit: str = "scalar"
    meta: Dict[str, Any] = field(default_factory=dict)
    # 由生产方提供的比较与精度信息。
    reference: Optional[Any] = None
    uncertainty: Optional[Any] = None

    # ---- 形状与轴对齐的自检（所有 bundle 出库前必须过）----
    def validate(self) -> List[str]:
        errs: List[str] = []
        if self.kind in ("vector", "matrix") and isinstance(self.value, np.ndarray):
            n = self.value.shape[0] if self.value.ndim else 1
            ax = self.axes.get(self.meta.get("primary_axis", ""), None)
            if ax is not None and len(ax.labels) != n:
                errs.append("轴 %s 长度 %d != 值首维 %d" % (ax.name, len(ax.labels), n))
        if not self.caliber.estimator or self.caliber.estimator == "?":
            errs.append("缺估计器口径")
        if not self.caliber.rowset or self.caliber.rowset == "?":
            errs.append("缺行集口径")
        return errs

    def to_dict(self) -> dict:
        doc = {"schema": BUNDLE_SCHEMA, "key": self.key, "kind": self.kind,
               "unit": self.unit, "axes": {k: v.to_dict() for k, v in self.axes.items()},
               # axes 是按名字排序的映射，「第 i 条轴对应第 i 维」在 wire 上本来没有来源；
               # 这里按 self.axes 的构造顺序把它声明出来，由 Rust 闸门逐维核对。
               "axis_of_dim": list(self.axes.keys()),
               "caliber": self.caliber.to_dict(),
               "meta": self.meta}
        if source := self.provenance.to_dict():
            doc["provenance"] = source
        if self.reference is not None:
            doc["reference"] = self.reference
        if self.uncertainty is not None:
            doc["uncertainty"] = self.uncertainty
        # 出库前按**生成的**契约自查必填字段：Python 不再抄一份字段清单当标准（PY-7）。
        # `value` 走 `.npz` 边车（PROTOCOL §1.2），因此内联 meta 不含它。
        check_contract("bundle", doc, carried_elsewhere=("value",))
        return doc

    @staticmethod
    def from_dict(d: dict, value: Any) -> "Bundle":
        raw = d.get("axes") or {}
        # 按声明的维序恢复顺序：wire 上的 `axes` 是个映射（Rust 侧按轴名排序），
        # 照原顺序读回来会把字母序当成形状序，再写出去就是一条假的 axis_of_dim。
        declared = [name for name in (d.get("axis_of_dim") or []) if name in raw]
        names = declared + [name for name in raw if name not in declared]
        return Bundle(key=d["key"], value=value, kind=d.get("kind", "scalar"),
                      axes={name: Axis.from_dict(raw[name]) for name in names},
                      caliber=Caliber.from_dict(d.get("caliber")),
                      provenance=Provenance.from_dict(d.get("provenance")),
                      unit=d.get("unit", "scalar"), meta=d.get("meta") or {},
                      reference=d.get("reference"), uncertainty=d.get("uncertainty"))

    # ---- 便捷取数 ----
    def as_float(self) -> float:
        return float(np.asarray(self.value).mean()) if np.size(self.value) else float("nan")

    def summary(self) -> str:
        v = self.value
        shape = getattr(v, "shape", None)
        return "%-28s %-8s shape=%-14s scope=%-14s n=%-4d %s" % (
            self.key, self.unit, str(shape), self.caliber.scope, self.caliber.n,
            self.caliber.estimator)


# --------------------------------------------------------------------------- Snapshot
class Snapshot:
    """一个 checkpoint（或任意被分析对象）的全部剖面。**换 checkpoint = 换 snapshot。**"""
    SCHEMA = SNAPSHOT_SCHEMA

    def __init__(self, root: str, snapshot_id: str = "", model: Optional[dict] = None):
        self.root = os.path.abspath(root)
        self.snapshot_id = snapshot_id or os.path.basename(self.root)
        self.model = model or {}
        self.bundles: Dict[str, Bundle] = {}
        self.created = _now()

    # ---- 落盘 ----
    @property
    def _bdir(self) -> str:
        return os.path.join(self.root, "bundles")

    def put(self, b: Bundle) -> Bundle:
        errs = b.validate()
        if errs:
            raise ValueError("bundle %r 未通过自检: %s" % (b.key, "; ".join(errs)))
        if b.provenance.snapshot_id != self.snapshot_id:
            b.provenance.snapshot_id = self.snapshot_id
        self.bundles[b.key] = b
        return b

    def save(self) -> str:
        os.makedirs(self._bdir, exist_ok=True)
        for b in self.bundles.values():
            fn = b.key.replace("/", "__").replace(".", "__")
            np.savez_compressed(os.path.join(self._bdir, fn + ".npz"), value=np.asarray(b.value))
            with open(os.path.join(self._bdir, fn + ".json"), "w", encoding="utf-8") as fh:
                json.dump(b.to_dict(), fh, ensure_ascii=False, indent=1)
        man = {"schema": self.SCHEMA, "snapshot_id": self.snapshot_id, "created": self.created,
               "model": self.model, "n_bundles": len(self.bundles),
               "bundles": sorted(self.bundles.keys())}
        with open(os.path.join(self.root, "manifest.json"), "w", encoding="utf-8") as fh:
            json.dump(man, fh, ensure_ascii=False, indent=1)
        return os.path.join(self.root, "manifest.json")

    # ---- 读回 ----
    @staticmethod
    def load(root: str) -> "Snapshot":
        mp = os.path.join(root, "manifest.json")
        with open(mp, encoding="utf-8") as fh:
            man = json.load(fh)
        if man.get("schema") != SNAPSHOT_SCHEMA:
            raise ValueError("snapshot schema 不匹配: %r" % man.get("schema"))
        s = Snapshot(root, man.get("snapshot_id", ""), man.get("model"))
        s.created = man.get("created", _now())
        bdir = os.path.join(s.root, "bundles")
        for fn in sorted(os.listdir(bdir)):
            if not fn.endswith(".json"):
                continue
            with open(os.path.join(bdir, fn), encoding="utf-8") as fh:
                d = json.load(fh)
            npz = os.path.join(bdir, fn[:-5] + ".npz")
            val = np.load(npz)["value"] if os.path.exists(npz) else None
            s.bundles[d["key"]] = Bundle.from_dict(d, val)
        return s

    def get(self, key: str) -> Bundle:
        if key not in self.bundles:
            raise KeyError("snapshot %r 无 bundle %r（现有: %s）"
                           % (self.snapshot_id, key, ", ".join(sorted(self.bundles)[:12])))
        return self.bundles[key]

    def has(self, key: str) -> bool:
        return key in self.bundles

    def keys(self) -> List[str]:
        return sorted(self.bundles)

    def table(self) -> str:
        rows = [b.summary() for b in (self.bundles[k] for k in self.keys())]
        return "\n".join(["%-28s %-8s %-14s %-14s %-5s %s" %
                          ("key", "unit", "shape", "scope", "n", "estimator")] + rows)

    def content_hash(self) -> str:
        return _sha([(k, np.asarray(self.bundles[k].value).shape,
                      float(np.asarray(self.bundles[k].value).sum())
                      if np.issubdtype(np.asarray(self.bundles[k].value).dtype, np.number)
                      else str(self.bundles[k].value)) for k in self.keys()])


# --------------------------------------------------------------------------- 判据
@dataclass
class Criterion:
    """一条判据：**纯函数** + 声明式规格。

    fn(ctx) -> dict，ctx 只提供 bundle 访问（见 criteria.core.EvalCtx）。
    返回 dict 至少含：verdict(str) / value(float|dict) / detail(str)
    """
    key: str
    proposition: str                      # 可判命题（人话；答案的第一句）
    fn: Callable[[Any], Dict[str, Any]]
    inputs: List[str] = field(default_factory=list)     # 依赖的 bundle key
    unit: str = "scalar"
    requires: Dict[str, Any] = field(default_factory=dict)  # 口径要求，如 {'scope':'train'}
    compare: bool = False                 # 是否是"两个 bundle 的比较型"判据
    plots: List[Dict[str, Any]] = field(default_factory=list)   # 建议的图（渲染层用）
    note: str = ""
    plain: str = ""                       # ★ 人话模板（界面/文档直接填 ⇒ 界面不必懂模型）

    def spec(self) -> dict:
        # 判据没有 Rust 生成的契约（`atlas.criterion/N` 以前是 Python 自定的版本号，已删）。
        # 语义按 PY-2 归 Rust 组件；在契约生成之前，这里只输出内容，不声明身份。
        return {"key": self.key, "proposition": self.proposition,
                "inputs": list(self.inputs), "unit": self.unit, "requires": dict(self.requires),
                "compare": self.compare, "note": self.note, "plain": self.plain}

    def __call__(self, ctx) -> Dict[str, Any]:
        return self.fn(ctx)


@dataclass
class Judgment:
    """判据的求值结果。"""
    criterion: str
    proposition: str
    status: str                 # 'ok' | 'rejected' | 'error'
    verdict: str = ""
    value: Any = None
    detail: str = ""
    unit: str = "scalar"
    caliber: Dict[str, Any] = field(default_factory=dict)
    inputs: List[str] = field(default_factory=list)
    snapshot_id: str = ""
    reason: str = ""
    plots: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def line(self) -> str:
        v = self.value
        vs = ("%.6g" % v) if isinstance(v, (int, float)) else str(v)[:60]
        return "[%s] %-26s %-52s %s" % (self.status, self.criterion, self.proposition[:52], vs)
