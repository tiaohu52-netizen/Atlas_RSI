"""atlas_runtime.tensor_capture -- **只采集张量**（读出寻址），不算任何指标

这里是原 ``atlas_runtime/selfdirect.py`` 里唯一站得住的那一半：在**给定地址**上
抓 act / param / grad / update 的张量本身（L1 读出）。
另一半（``ATOMS`` / ``UNARY_OPS`` / ``BINARY_OPS`` / ``OPS`` / ``UNIT_BY_OP`` /
``DIRECTION_BY_OP`` / ``_eval`` 求值器）**已删除** —— 那是 Atlas 内部的第二门表达式
语言，违反 ATLAS.md §1.4「禁止手写」与设计 §3.2 PY-4。

指标归约（rms / l2 / mean_abs / entropy / effective_rank / spectral_gap / cos / ratio）
**不在这里也不在任何 Atlas Python 模块里**：它们是 L2 派生量，必须由 IR 公式表达、
由 Rust 公式引擎求值。对应 IR 文档见 ``ir/producers/model_metrics/``
（能按现有公式表达的已写出并可被 ``atlas compute run`` 求值；
表达不了的显式记 ``needs_formula``，不补实现）。

# needs_rust_component: formula_eval_on_captured_tensor
#   「把这里抓到的张量交给公式引擎按**公式名**求值」这条边还不存在
#   （``atlas compute run`` 只吃 computation 文档里的 inline/tensor 引用）。
#   在它接通之前，任何要指标数值的调用点都必须显式报 needs_backend，
#   不许在 Python 里补一个归约实现，也不许把缺失折成 0。

纪律（ATLAS.md §1.4 / §2）：
  * 缺张量 / 缺模块 ⇒ ``MissingMetric``；非法切片 ⇒ ``MetricError``；
    **绝不静默返回 0 或 NaN**；
  * 本模块不含算子名单、不含桶名单、不含阈值、不选训练目标、不判停机。
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

def _conv1d_types() -> Tuple[type, ...]:
    """GPT-2 家族用 ``Conv1D`` 而不是 ``nn.Linear``；惰性导入（PY-10：导入期不拉重依赖）。

    取不到（没装 transformers）⇒ 返回空元组，``linear_like`` 只认 ``nn.Linear``。
    """
    try:
        from transformers.pytorch_utils import Conv1D
        return (Conv1D,)
    except Exception:                       # pragma: no cover
        return ()


class MetricError(Exception):
    """采集/寻址失败（非法输入、非法切片、非有限值）。"""


class MissingMetric(MetricError):
    """缺张量或缺模块 —— 必须显式报错，不允许补 0/NaN。"""


def _torch():
    """torch 惰性导入（PY-10：模块导入无副作用，重依赖不在导入期拉起来）。"""
    import torch
    return torch


def _np():
    """numpy 惰性导入（同上）。"""
    import numpy
    return numpy


# --------------------------------------------------------------------- 地址
def validate_address(address: Any) -> None:
    """校验一个读出地址：``{"atom": <桶名>, "module": <模块名>, "slice"?: {"dim": [lo, hi]}}``。

    ``atom`` 是**张量桶的名字**（由调用方 / IR 的地址段给出），不是算子名；
    本模块没有、也不允许有桶名单或算子名单。
    """
    if not isinstance(address, dict):
        raise ValueError("地址必须是 dict，得到 %r" % (type(address).__name__,))
    if "atom" not in address or "module" not in address:
        raise ValueError("地址必须含 atom 与 module：%s" % sorted(address))
    extra = set(address) - {"atom", "module", "slice"}
    if extra:
        raise ValueError("地址只允许键 atom/module/slice：%s" % sorted(extra))
    if not isinstance(address["atom"], str) or not isinstance(address["module"], str):
        raise ValueError("地址的 atom/module 必须是字符串：%r" % (address,))
    if "slice" in address:
        validate_slice(address["slice"])


def validate_slice(spec: Any) -> None:
    """校验可选的切片：``{"dim": [lo, hi]}``，仅允许键 ``dim``，半开区间 0<=lo<hi。"""
    if not isinstance(spec, dict):
        raise ValueError("slice 必须是 dict，得到 %r" % (type(spec).__name__,))
    if set(spec) != {"dim"}:
        raise ValueError("slice 只允许键 'dim'：%s" % sorted(set(spec)))
    dim = spec["dim"]
    if not isinstance(dim, (list, tuple)) or len(dim) != 2:
        raise ValueError("slice.dim 必须是两个整数的列表：[lo, hi]")
    lo, hi = dim
    if (not isinstance(lo, int) or isinstance(lo, bool)
            or not isinstance(hi, int) or isinstance(hi, bool)):
        raise ValueError("slice.dim 必须是两个整数，得到 %r" % (list(dim),))
    if lo < 0 or lo >= hi:
        raise ValueError("slice.dim 必须满足 0 <= lo < hi，得到 [%d, %d]" % (lo, hi))


def address_modules(addresses: Sequence[Dict[str, Any]]) -> List[Tuple[str, str]]:
    """一组地址 ⇒ ``[(桶名, 模块名)]``（确定序，去重）。"""
    out: List[Tuple[str, str]] = []
    for address in addresses:
        validate_address(address)
        pair = (address["atom"], address["module"])
        if pair not in out:
            out.append(pair)
    return out


def modules_in_bucket(addresses: Sequence[Dict[str, Any]], bucket: str) -> List[str]:
    """某个桶要哪些模块（按地址顺序去重）。桶名由调用方给，这里只做筛选。"""
    out: List[str] = []
    for address in addresses:
        validate_address(address)
        if address["atom"] == bucket and address["module"] not in out:
            out.append(address["module"])
    return out


def to_2d(t: Any) -> Any:
    """把张量折成 (行, 末轴) 的二维视图：切片永远切**最后一维**。

    只是形状变换，不产生新数值；维度 > 4 或 < 1 ⇒ 明确报错，不猜布局。
    """
    np = _np()
    arr = t.detach().cpu().numpy() if hasattr(t, "detach") else np.asarray(t)
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 0:
        raise MetricError("标量没有可切片的末轴（shape=()）")
    if arr.ndim == 1:
        return arr.reshape(1, -1)
    if arr.ndim <= 4:
        return arr.reshape(-1, arr.shape[-1])
    raise MetricError("to_2d 只处理 1-4 维张量，得到 shape=%s" % (arr.shape,))


# --------------------------------------------------------------------- 模块寻址
#: 包装器前缀（peft / HF ``PreTrainedModel`` 注入的层），不是模型家族名：
#: 剥掉它们才能把「声明里的模块名」和「named_modules() 里的名字」对上。
WRAPPER_PREFIXES = ("base_model.model.", "base_model.")


def module_map(model: Any, prefixes: Sequence[str] = WRAPPER_PREFIXES) -> Dict[str, Any]:
    """模块名表；带包装前缀的条目额外登记一份剥掉前缀的名字，还原声明里的模块名。"""
    out: Dict[str, Any] = {}
    for name, mod in model.named_modules():
        out.setdefault(name, mod)
        for prefix in prefixes:
            if name.startswith(prefix):
                out.setdefault(name[len(prefix):], mod)
    return out


def linear_like(module: Any) -> bool:
    """结构判定（不看名字）：一个权重矩阵的线性映射（``nn.Linear`` 或 HF ``Conv1D``）。"""
    torch = _torch()
    if isinstance(module, torch.nn.Linear):
        return True
    types = _conv1d_types()
    return bool(types) and isinstance(module, types[0])


def linear_like_modules(model: Any, manifest: Dict[str, Any],
                        roles: Sequence[str]) -> List[str]:
    """声明里若干角色下的全部线性投影（确定序）。

    ``roles`` 由调用方给出 —— 角色名单是输入，不是本模块的规则（ATLAS.md §1.4）。
    声明里的角色模块不存在 ⇒ ``MissingMetric``，不静默跳过。
    """
    mods = module_map(model)
    out: List[str] = []
    for role in roles:
        for name in ((manifest or {}).get("roles") or {}).get(role, []) or []:
            mod = mods.get(name)
            if mod is None:
                raise MissingMetric("声明里的角色模块不存在：%r（role=%s）" % (name, role))
            for sub, child in mod.named_modules():
                if sub and linear_like(child):
                    full = "%s.%s" % (name, sub)
                    if full not in out:
                        out.append(full)
    return out


def primary_param(module: Any) -> Any:
    """模块的代表参数：递归取**最大**参数（同大小按名字升序），确定且可复算。"""
    best: Optional[Tuple[int, str, Any]] = None
    for name, p in module.named_parameters():
        key = (-int(p.numel()), name)
        if best is None or key < (best[0], best[1]):
            best = (-int(p.numel()), name, p)
    if best is None:
        raise MissingMetric("模块 %r 没有参数，无法取代表参数" % (type(module).__name__,))
    return best[2]


def batch_ids(batch: Sequence[Sequence[int]], device: str) -> Any:
    """一个 batch（若干条 id 序列）⇒ 模型输入张量。"""
    torch = _torch()
    return torch.tensor([list(row) for row in batch], dtype=torch.long, device=device)


# --------------------------------------------------------------------- 采集（只读）
def forward_capture(model: Any, ids: Any, act_modules: Sequence[str],
                    labels: Any = None, use_grad: bool = False,
                    modules: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], Any]:
    """一次前向，把需要的模块输出抓下来（forward hook）⇒ ``(captured, output)``。

    captured 里的张量已 detach：这是**读出**，不改参数、不建优化器、不做反向累积。
    缺模块或该模块这次没有输出 ⇒ ``MissingMetric``。
    """
    torch = _torch()
    mods = modules if modules is not None else module_map(model)
    captured: Dict[str, Any] = {}
    handles = []

    def make(name: str):
        def fn(mod, inp, out):
            t = out
            if isinstance(t, (tuple, list)):
                t = t[0] if t else None
            if torch.is_tensor(t):
                captured[name] = t.detach()
        return fn

    for name in act_modules:
        mod = mods.get(name)
        if mod is None:
            raise MissingMetric("缺少模块：%r（无法抓 act）" % (name,))
        handles.append(mod.register_forward_hook(make(name)))
    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    try:
        with ctx:
            out = model(input_ids=ids, labels=labels)
    finally:
        for h in handles:
            h.remove()
    missing = [n for n in act_modules if n not in captured]
    if missing:
        raise MissingMetric("模块这次前向没有输出可用：%s" % ", ".join(missing))
    return captured, out


def gradients_for(model: Any, ids: Any, params: Sequence[Any], loss_fn: Any) -> List[Any]:
    """**一次导数读出**：``torch.autograd.grad`` 求 loss 对给定参数的梯度。

    与 ``loss.backward()`` 的分别是这条边的语义：不写 ``p.grad``、不累积、
    没有优化器 ⇒ 读的是导数，不是训练步骤（设计 §3.2 PY-3）。
    ``loss_fn(out)`` 由调用方给出（本模块不认识任何损失名）。
    """
    torch = _torch()
    out = model(input_ids=ids)
    loss = loss_fn(out)
    grads = torch.autograd.grad(loss, tuple(params), retain_graph=False,
                                allow_unused=True)
    return [torch.zeros_like(p) if g is None else g for p, g in zip(tuple(params), grads)]


# --------------------------------------------------------------------- 桶组装
def param_provider(modules: Dict[str, Any]) -> Any:
    """⇒ ``provider(module_name)``：该模块的代表参数。"""
    def fetch(name: str) -> Any:
        mod = modules.get(name)
        if mod is None:
            raise MissingMetric("缺少模块：%r（无法取参数）" % (name,))
        return primary_param(mod)
    return fetch


def dict_provider(mapping: Dict[str, Any], bucket: str) -> Any:
    """⇒ ``provider(module_name)``：从调用方给的字典取（已捕获的 act / grad / update…）。

    没有这个 module ⇒ ``MissingMetric``（不补 0、不返回 None 让下游折）。
    """
    def fetch(name: str) -> Any:
        if name not in mapping or mapping[name] is None:
            raise MissingMetric("桶 %r 里没有 module=%r（调用方没提供）" % (bucket, name))
        return mapping[name]
    return fetch


def resolve_tensors(addresses: Sequence[Dict[str, Any]],
                    providers: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """按地址取张量 ⇒ ``{桶名: {模块名: 张量}}``。

    ``providers`` 是 ``{桶名: callable(module_name) -> tensor}``，由调用方组装
    （``dict_provider`` / ``param_provider`` / 自定义）。本模块**不认识任何桶名**，
    因此也没有名单与按名分派链（PY-4）。桶没有 provider ⇒ ``MissingMetric``。
    """
    out: Dict[str, Dict[str, Any]] = {}
    for address in addresses:
        validate_address(address)
        kind, name = address["atom"], address["module"]
        if kind not in providers:
            raise MissingMetric("没有为桶 %r 提供数据来源（已有 provider：%s）"
                                % (kind, ", ".join(sorted(providers)) or "无"))
        bucket = out.setdefault(kind, {})
        if name not in bucket:
            bucket[name] = providers[kind](name)
    return out


def tensor_at(tensors: Dict[str, Any], address: Dict[str, Any]) -> Any:
    """按地址取张量并按需切末轴 ⇒ 二维 numpy 视图。缺失 ⇒ MissingMetric。"""
    np = _np()
    validate_address(address)
    kind, module = address["atom"], address["module"]
    bucket = (tensors or {}).get(kind)
    if bucket is None:
        raise MissingMetric("没有 %r 桶的张量（本次只提供了 %s）"
                            % (kind, ", ".join(sorted((tensors or {}).keys())) or "无"))
    if module not in bucket or bucket[module] is None:
        have = ", ".join(sorted(str(k) for k in bucket)[:8]) or "空"
        raise MissingMetric("缺少 %s 张量：module=%r（已有：%s）" % (kind, module, have))
    arr = to_2d(bucket[module])
    if "slice" in address:
        lo, hi = address["slice"]["dim"]
        validate_slice(address["slice"])
        width = int(arr.shape[-1])
        if lo < 0 or hi > width or lo >= hi:
            raise MetricError("切片越界：module=%r 最后一维宽 %d，请求 [%d:%d]"
                              % (module, width, lo, hi))
        arr = arr[..., lo:hi]
    return arr


def require_finite(value: Any, who: str) -> float:
    """标量合法性检查（不做任何折叠：非有限 ⇒ 直接报错）。"""
    np = _np()
    if isinstance(value, np.ndarray):
        if value.size != 1:
            raise MetricError("%s 需要标量，得到 shape=%s" % (who, value.shape))
        value = float(value.reshape(-1)[0])
    v = float(value)
    if not math.isfinite(v):
        raise MetricError("%s 得到非有限值 %r" % (who, v))
    return v
