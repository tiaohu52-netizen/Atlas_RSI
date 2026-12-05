"""atlas_runtime.measure -- **通用执行器**：按观测计划从模型内部**读**量（只出 L1）。

为什么要有它：探针是**现象驱动**的（一个现象一个探针），换个家族就漏；
自测量是**声明驱动**的 —— 模型自报内部通路与可观测量 ⇒ 引擎生成计划 ⇒
**按计划取量**。取不到就说取不到（missing），不猜、不静默 0。

``computes`` 是**自由串**（声明里人话写的），本模块的**契约表**说明每个名字
对应**读哪个地址**、以及它的 L2 值由哪条 IR 公式产出。注册表里没有的 computes
⇒ 那一项 missing，并说清「没有这个量的算法」。

**设计 §3.2 PY-1（本次迁移的核心）**：执行器过去在 Python 里算 RMS 范数、熵、
有效秩、top-1 命中、NLL —— 那些量不访问模型就能从已有读数算出来，因此是 L2，
必须在 IR 上由 Rust 求值。现在执行器只做两件事：
  ① 在计划点名的通路上做**一次前向 + 抓输出**（真实的模型访问）；
  ② 把抓到的张量按评测位置切好交出去（读数，不做归约 / 除法 / 对数）。
每条读数自带 ``ir`` 说明：公式名（已在 ``crates/atlas-formula/formulas`` 分发）
或 ``needs_formula``（还没有公式 —— 问题与定义保留，值不由 Python 代算）。
"""
from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .contract.generated import schema_id


# --------------------------------------------------------------------- 上下文
class MeasureContext:
    """一次前向里被抓下来的东西：模块输出、输入 token、评测位置。"""

    def __init__(self, model, ids, eval_pos, captured: Dict[str, Any]):
        self.model = model
        self.ids = ids
        self.eval_pos = eval_pos
        self.captured = captured          # pathway_id -> 输出张量

    def tensor(self, pathway_id: str, invocation=None):
        value = self.captured.get(pathway_id)
        if isinstance(value, list):
            if invocation is None:
                if len(value) != 1:
                    raise ValueError("module ran multiple times in one forward; invocation selection is required")
                return value[0]
            if isinstance(invocation, bool) or not isinstance(invocation, int) or not 0 <= invocation < len(value):
                raise ValueError("invocation must be an integer in [0, %d)" % len(value))
            return value[invocation]
        if invocation is not None:
            raise ValueError("invocation cannot select a missing module output")
        return value

    def array(self, pathway_id: str, *, next_token: bool = False, invocation=None):
        """Select a module invocation and output positions; targets are at position + 1."""
        import numpy as np
        arr = _as_2d(self.tensor(pathway_id, invocation))
        if arr is None:
            return None, None
        limit = arr.shape[0]
        if next_token:
            if self.ids is None:
                return None, None
            ids = self.ids.detach().to("cpu").numpy()
            if ids.ndim == 2 and ids.shape[0] == 1:
                ids = ids[0]
            if ids.ndim != 1:
                raise ValueError("next-token measurement requires one token sequence")
            limit = min(limit, len(ids) - 1)
        positions = np.arange(limit) if self.eval_pos is None else np.asarray(
            self.eval_pos.detach().cpu().numpy() if hasattr(self.eval_pos, "detach") else self.eval_pos)
        if positions.ndim != 1 or positions.size == 0 or positions.dtype.kind not in "iu":
            raise ValueError("eval_pos must be a nonempty sequence of integer positions")
        if np.any(positions < 0) or np.any(positions >= limit):
            raise ValueError("eval_pos contains a position outside the measurable range [0, %d)" % limit)
        selected = arr[positions]
        if not np.isfinite(selected).all():
            raise ValueError("selected output contains non-finite values")
        return selected, ids[positions + 1] if next_token else None


class MeasureRegistry:
    """computes 名字 ⇒ **读数函数**（不是算量函数）。契约表 + 机器可读 self-index。"""

    def __init__(self):
        self._fns: Dict[str, Callable[[MeasureContext, Dict[str, Any]], Any]] = {}

    def register(self, name: str):
        def deco(fn):
            self._fns[name] = fn
            return fn
        return deco

    def get(self, name: str):
        return self._fns.get(name)

    def names(self) -> List[str]:
        return sorted(self._fns)

    def describe(self, name: str) -> Dict[str, str]:
        """这条 computes 读什么、它的 L2 由哪条 IR 公式产出（表在函数里构造，PY-4）。"""
        table = _contract_table()
        return dict(table.get(name) or {"read": "?", "formula": "", "formula_inputs": "",
                                        "returns": "", "needs_formula": ""})

    def self_index(self) -> List[Dict[str, Any]]:
        """Return the stable ComponentIndex records for registered reads."""
        table = _contract_table()
        return [{
            "schema": schema_id("component_index"),
            "version": "1",   # ComponentRecord 必填；与 crates/atlas-assembly 的记录版本同义
            "id": "measure.%s" % name,
            "kind": "measure",
            "name": name,
            "origin": "declared",
            "status": "ready",
            "synthetic": False,
            "capabilities": {"readout": True, "reset": False},
            "extensions": {"measure": {"computes": name, "estimator": "atlas_runtime.measure",
                                       "level": "l1",
                                       "read": (table.get(name) or {}).get("read", ""),
                                       "ir_formula": (table.get(name) or {}).get("formula", ""),
                                       "ir_inputs": (table.get(name) or {}).get("formula_inputs", ""),
                                       "needs_formula": (table.get(name) or {}).get(
                                           "needs_formula", "")}},
        } for name in self.names()]


REGISTRY = MeasureRegistry()


def estimator_digest(computes: str) -> str:
    """一条 computes 的定义摘要：只取 `atlas formula list --json` 的 `digest`。

    摘要指不到公式就报错——不返回空串、不退回名字：那会把「没说清」写成「说清了」。
    """
    from . import ir_eval

    formula = str(REGISTRY.describe(computes).get("formula") or "")
    if not formula:
        raise ValueError("量 %r 没有指名 IR 公式，不能给出定义摘要" % computes)
    signature = ir_eval.formula_signatures().get(formula)
    if not signature or not signature.get("digest"):
        raise ValueError("公式 %r 没有在 `atlas formula list --json` 里发布摘要" % formula)
    return str(signature["digest"])


def _contract_table() -> Dict[str, Dict[str, str]]:
    """computes ⇒ (读哪个地址, 哪条 IR 公式产出该量, 还需要哪些口径输入, 公式产出单位, 还缺什么)。

    **为什么写在函数里**：模块级的「名字→算子」字典就是 PY-4 禁止的第二张算子表；
    这里不是算子表，是**读数与 IR 文档的引用**，随 `ir/*.json` 一同演化。

    **`formula` 必须是 `atlas formula list` 里真实存在的名字**（不是散文描述）：
    `atlas_runtime/tests/test_measure_formula_oracle.py` 逐条核对，指到不存在的公式就是失败。
    过去这一列写的是「mean(norm(x, feature) …)」这类人话，名字对不对没人能查 ——
    IR 引用就此变成装饰，L2 到底有没有实现无人可见。

    `returns` 是**这条公式声明的产出单位**，写在这里而不是让调用方一律猜 `scalar`：
    `graph.unit_equality` 按单位标签核对输出端口（`share` 与 `scalar` 不做隐式换算），
    单位猜错就是 `compute check` 当场拒。`atlas_runtime/tests/test_measure_formula_oracle.py`
    用这张表里的单位去跑 Rust 求值 —— 表与公式不一致就失败，不靠注释维持。
    """
    rows = [
        ("rms_norm", "activations", "rms", "", "scalar", ""),
        ("l2_norm", "activations", "l2_mean", "", "scalar", ""),
        # 历史名 effective_rank：它算的是坐标能量的 exp(H)，从来不是矩阵的奇异值有效秩。
        ("effective_rank", "activations", "coordinate_energy_effective_count",
         "caliber.entropy.clamp_floor", "count", ""),
        ("mean_abs", "activations", "mean_abs", "", "scalar", ""),
        ("output_entropy", "activations", "output_entropy", "caliber.entropy.clamp_floor",
         "nat", ""),
        ("logit_entropy", "logits", "softmax_entropy_mean", "", "nat", ""),
        # 命中率是「命中数 / 位置数」：公式声明的产出单位是 probability。
        # 图闸 `graph.unit_equality` 按标签比，不做隐式换算 —— 少写一个标签就拒。
        ("top1_hit", "next_token_logits", "top1_hit", "", "probability", ""),
        # logits -> 逐位置 NLL 是 `nll`，对位置取均是 `nll_mean`；比较与读数用的是后者。
        ("nll", "next_token_logits", "nll_mean", "", "nll", ""),
    ]
    return {name: {"read": read, "formula": formula, "formula_inputs": inputs,
                   "returns": returns, "needs_formula": needs}
            for name, read, formula, inputs, returns, needs in rows}


# --------------------------------------------------------------------- 执行器 dtype
#: 执行器把抓到的模块输出铸成这个 dtype 再交出（``_as_2d`` 用它做 ``.to(...)``）。
#: 读数的数值精度由它决定 ⇒ 它是可比性身份的一部分：不同 dtype 的均值不能
#: 直接相减。worker 把它写进口径（``caliber.extra.source_dtype``），
#: 比较时校验；这里改 dtype，口径记录跟着改，不会两处漂移。
EXECUTOR_VALUE_DTYPE = "float32"


def _as_2d(t) -> "np.ndarray":
    """把抓到的输出整理成 [位置, 维] 的二维数组（**搬运**：搬 CPU、定 dtype）。"""
    import torch
    if t is None:
        return None
    arr = t.detach().to("cpu").to(getattr(torch, EXECUTOR_VALUE_DTYPE)).numpy()
    if arr.ndim == 3:
        if arr.shape[0] != 1:
            raise ValueError("measurement requires batch size 1; process each sequence separately")
        arr = arr[0]
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or not all(arr.shape):
        raise ValueError("measurement requires a nonempty [position, feature] tensor")
    return arr


def _read_activation(ctx: MeasureContext, spec: Dict[str, Any]):
    """读该通路在被评测位置上的激活（L1）：不做任何归约、除法或对数。"""
    arr, _ = ctx.array(spec["pathway_id"], invocation=spec.get("invocation"))
    return arr


def _read_logits(ctx: MeasureContext, spec: Dict[str, Any]):
    """读输出头的 logits 与逐位置目标 token（L1 两端）；NLL / 命中由 IR 公式产出。"""
    arr, targets = ctx.array(spec["pathway_id"], next_token=True,
                            invocation=spec.get("invocation"))
    if arr is None:
        return None
    return {"logits": arr, "target": targets}


for _name in ("rms_norm", "l2_norm", "effective_rank", "mean_abs", "output_entropy"):
    REGISTRY.register(_name)(_read_activation)
REGISTRY.register("logit_entropy")(_read_activation)
for _name in ("top1_hit", "nll"):
    REGISTRY.register(_name)(_read_logits)
del _name


# --------------------------------------------------------------------- 执行
def capture_forward(model, ids, pathway_ids: Sequence[str], eval_pos=None, *, forward_call=None):
    """跑一次前向，把要的那些模块输出抓下来。

    只抓**输出**（forward hook / HookBus）⇒ 兼容 PyTorch 模块与 Atlas 虚构模型替身。
    """
    import torch
    captured: Dict[str, Any] = {}
    if hasattr(model, "attach_hook_bus"):
        from .hooks import HookBus, model_hooks

        bus = HookBus()
        per_target: Dict[str, List[List[float]]] = {}

        def _cap(ctx):
            vec = ctx.output
            if isinstance(vec, (list, tuple)) and vec and not isinstance(vec[0], (list, tuple)):
                per_target.setdefault(ctx.target, []).append([float(v) for v in vec])

        for pid in pathway_ids:
            bus.register("post_forward", _cap, target=pid)
        with model_hooks(model, bus):
            (model if forward_call is None else forward_call)(input_ids=ids)
        for pid, rows in per_target.items():
            captured[pid] = [torch.tensor([rows], dtype=torch.float64)]
        return captured

    mods = dict(model.named_modules())
    handles = []

    def make(name):
        def fn(mod, inp, out):
            t = out
            if isinstance(t, (tuple, list)):
                t = t[0] if t else None
            captured.setdefault(name, []).append(t.detach().clone() if torch.is_tensor(t) else None)
        return fn

    for pid in pathway_ids:
        m = mods.get(pid)
        if m is None:
            continue
        handles.append(m.register_forward_hook(make(pid)))
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            (model if forward_call is None else forward_call)(input_ids=ids)
    finally:
        model.train(was_training)
        for h in handles:
            h.remove()
    return captured


def _reading_result(computes: str, payload: Any) -> Dict[str, Any]:
    """把一条读数包成执行器的返回：张量 + 这条读数对应的 IR 说明。"""
    meta = REGISTRY.describe(computes)
    readings = payload if isinstance(payload, dict) else {"activations": payload}
    return {"readings": readings,
            "level": "l1",
            "computes": computes,
            "read": meta["read"],
            "ir_formula": meta["formula"],
            "ir_inputs": meta["formula_inputs"],
            "needs_formula": meta["needs_formula"]}


#: `atlas.observation_plan/1` 里标识一条计划项的通路模式字段。
_PLAN_ITEM_PATH_FIELD = "path"


def _plan_item_status(item: Dict[str, Any]) -> Optional[str]:
    """计划项的可用性：``status`` 必须由计划声明；缺字段不是就绪。

    ``atlas.observation_plan/1`` 的计划项以 ``path``（声明里的通路模式）标识；
    带 ``path`` 却没有 ``status`` 的项是残项 => ``None``，由执行器记入 missing。
    只有 ``quantity`` / ``pathway_id`` / ``computes`` / ``invocation`` 的项是
    协议 §1.1 的直接测量请求，本身没有可用性字段。
    """
    if "status" in item:
        status = item.get("status")
        return status if isinstance(status, str) and status else None
    if _PLAN_ITEM_PATH_FIELD in item:
        return None
    return "ready"


def run_plan(model, ids, plan: Sequence[Dict[str, Any]], eval_pos=None, *, forward_call=None):
    """按计划执行 ⇒ (读数清单, 缺失清单)。

    读数：**按通路分组** —— ``{quantity: {pathway_id: {"readings": {...}, "ir_formula": …}}}``。
    为什么按通路分组而不是按量合并：同一个量在每一层各有一个值，
    合并成一个平均数就把「哪一层」这个信息弄丢了（口径里没有轴 ⇒ 不可复算）。
    缺失：``[{quantity, path, reason}]``；``needs_formula: …`` 开头的缺失是
    「读数拿到了、但 L2 还写不成公式」⇒ 问题保留，值不由 Python 代算。
    """
    # A result is keyed by (quantity, pathway); distinct plan items must not
    # silently overwrite one another under the same identity.
    import numpy as np
    seen = set()
    for item in plan:
        if _plan_item_status(item) != "ready":
            continue
        key = (item.get("quantity"), item.get("pathway_id"))
        if key in seen:
            raise ValueError("duplicate quantity/pathway in plan: %r" % (key,))
        seen.add(key)
    wanted: Dict[str, str] = {}          # pathway_id -> quantity（一个通路可能读多个量）
    for item in plan:
        if _plan_item_status(item) != "ready":
            continue
        pid = item.get("pathway_id")
        if not pid:
            continue
        wanted.setdefault(pid, item.get("quantity", ""))
    capture_options = {"forward_call": forward_call} if forward_call is not None else {}
    captured = capture_forward(model, ids, list(wanted.keys()), eval_pos, **capture_options)
    ctx = MeasureContext(model, ids, eval_pos, captured)
    values: Dict[str, Dict[str, Any]] = {}
    missing: List[Dict[str, Any]] = []
    for item in plan:
        qty = item.get("quantity", "?")
        status = _plan_item_status(item)
        if status != "ready":
            missing.append({"quantity": qty, "path": item.get("path", ""),
                            "reason": (item.get("reason") or
                                       ("计划项缺 status（缺字段或不是非空字符串）："
                                        "未声明的可用性不是 ready"
                                        if status is None else
                                        "声明里说该通路不提供此量"))})
            continue
        computes = item.get("computes", "")
        fn = REGISTRY.get(computes)
        if fn is None:
            missing.append({"quantity": qty, "path": item.get("path", ""),
                            "reason": "通用执行器没有 computes=%r 的读数（契约表里没有）" % computes})
            continue
        pid = item.get("pathway_id")
        spec = {"pathway_id": pid,
                "quantity": qty,
                "invocation": item.get("invocation"),
                "estimator": item.get("estimator", ""),
                "scope": item.get("scope", "n/a")}
        try:
            payload = fn(ctx, spec)
        except Exception as exc:                       # 取不到就说取不到
            missing.append({"quantity": qty, "path": item.get("path", ""),
                            "reason": "读数失败：%s" % str(exc)[:160]})
            continue
        if payload is None:
            missing.append({"quantity": qty, "path": item.get("path", ""),
                            "reason": "该通路这次前向没有输出可用"})
            continue
        for arr in (payload.values() if isinstance(payload, dict) else [payload]):
            if not np.isfinite(arr).all():
                missing.append({"quantity": qty, "path": item.get("path", ""),
                                "reason": "读数含非有限值"})
                break
        else:
            result = _reading_result(computes, payload)
            values.setdefault(qty, {})[pid or "?"] = result
            if result["needs_formula"]:
                missing.append({"quantity": qty, "path": item.get("path", ""),
                                "reason": "needs_formula: %s（读数已交出，L2 值待 Rust 公式）"
                                          % result["needs_formula"]})
    return values, missing
