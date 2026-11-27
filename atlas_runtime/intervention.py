# -*- coding: utf-8 -*-
"""intervention.py —— 切片级**因果干预**原语（forward hook 实现）。

三个原语都作用在模块**输出**（默认）或**输入**（``spec["where"]="input"``）
的最后一维（与 selfdirect 的 slice 同口径）：

* ``ablate``      —— 把 ``[lo, hi)`` 置零；
* ``scale``       —— 把 ``[lo, hi)`` 乘以 ``s``；
* ``project_out`` —— 从 ``[lo, hi)`` 中减去其在**标定平均激活方向**上的分量
  （方向只在标定 batch 上算一次）；
* ``mean_ablate`` —— 用标定 batch 上该切片的**逐维均值**替换它的每个位置
  （保留量级/分布，只去掉样本特有信息）；
* ``shuffle``     —— 在每条序列内按 ``dim=-2`` 置换该切片的位置，
  保留边缘分布、破坏位置信息；置换由 ``spec["seed"]`` 固定。

``where="input"`` 用 forward_pre_hook 改输入：对 GPT-2 的
``transformer.h.L.attn.c_proj`` 输入（head 拼接后的 768 维）切片，
``[64h, 64h+64)`` 就是**精确的 head 消融**；而 ``attn`` 模块输出已是
``c_proj`` 之后的线性混合，不能当成 head。

约束：只改这次前向的张量，不改底座权重；hook 一律在 ``finally`` 里移除。
本模块不记录成本；调用方每跑一次前向计一次 forward cost。
"""
from __future__ import annotations
from atlas_runtime.py_discipline import default
from . import data_tables, ir_eval

from typing import Any, Dict, List, Optional, Sequence, Tuple


from atlas_runtime.tensor_capture import MetricError, validate_slice

PRIMITIVES = data_tables.ref("protocol_tables", "intervention.primitives", kind="tuple")

#: 需要**标定向量**的原语：方向 = 标定 batch 上该切片的平均激活。
#: 谁是"调用前必须先标定"的权威只有这一处；probe_impact / flow / worker 都读它。
CALIBRATED_PRIMITIVES = ("project_out", "mean_ablate")


def needs_calibration(spec: Dict[str, Any]) -> bool:
    """这条干预是否要求先算 direction（否则求值时会缺标定向量）。"""
    return bool(spec) and spec.get("primitive") in CALIBRATED_PRIMITIVES


def _specific_slice(spec: Dict[str, Any]) -> Tuple[int, int]:
    # 切片的合法形态只有一个定义处（tensor_capture）；这里不再各写一份校验规则。
    sl = spec.get("slice")
    validate_slice(sl)
    lo, hi = sl["dim"]
    return int(lo), int(hi)


def _where(spec: Dict[str, Any]) -> str:
    where = spec.get("where", "output")
    if where not in ("input", "output"):
        raise ValueError("where 只能是 'input' 或 'output'，得到 %r" % (where,))
    return where


def _first_tensor(out: Any) -> Any:
    import torch
    while isinstance(out, (tuple, list)):
        if not out:
            raise MetricError("模块输出是空序列")
        out = out[0]
    if not torch.is_tensor(out):
        raise MetricError("模块输出不是张量：%r" % (type(out).__name__,))
    return out


def _replace_first(out: Any, new: Any) -> Any:
    if isinstance(out, tuple):
        return (new,) + tuple(out[1:])
    if isinstance(out, list):
        return [new] + list(out[1:])
    return new


def _apply_tensor(t: torch.Tensor, spec: Dict[str, Any],
                  direction: Optional[torch.Tensor]) -> torch.Tensor:
    import torch
    lo, hi = _specific_slice(spec)
    _where(spec)
    width = int(t.shape[-1])
    if hi > width:
        raise MetricError("切片越界：张量最后一维宽 %d，请求 [%d:%d]"
                          % (width, lo, hi))
    prim = spec.get("primitive")
    xs = t[..., lo:hi]

    def _ablate():
        t[..., lo:hi] = torch.zeros_like(xs)
        return t

    def _scale():
        s = spec.get("scale", default("scale"))
        if not isinstance(s, (int, float)) or isinstance(s, bool):
            raise ValueError("scale 参数必须是数值，得到 %r" % (s,))
        t[..., lo:hi] = xs * float(s)
        return t

    def _shuffle():
        seed = int(spec.get("seed", default("seed")))
        gen = torch.Generator(device=t.device)
        gen.manual_seed(seed)
        seq = int(t.shape[-2])
        perm = torch.randperm(seq, generator=gen, device=t.device)
        t[..., lo:hi] = xs.index_select(-2, perm)
        return t

    def _mean_ablate():
        t[..., lo:hi] = v
        return t

    def _project_out():
        vv = torch.dot(v, v)
        if float(vv.detach().float().cpu()) <= 1e-24:
            return t                   # 退化方向：没有可去掉的分量
        coef = xs @ v / vv             # [..., 1] 形状的系数
        t[..., lo:hi] = xs - coef.unsqueeze(-1) * v
        return t

    # 原语 ⇒ 处理函数（查表，不是 name-dispatch 链；PY-4 对干预原语同样成立）。
    # 原语名表仍来自 protocol_tables（`PRIMITIVES`），这里只决定「谁来实现」。
    direct = {"ablate": _ablate, "scale": _scale, "shuffle": _shuffle}
    calibrated = {"mean_ablate": _mean_ablate, "project_out": _project_out}
    if prim in direct:
        return direct[prim]()
    if prim in calibrated:
        if direction is None:
            raise MetricError("%s 需要标定向量（direction=None）" % (prim,))
        v = direction.to(device=t.device, dtype=t.dtype)
        return calibrated[prim]()
    raise ValueError("未知干预原语 %r（允许：%s）" % (prim, ", ".join(PRIMITIVES)))


def make_hook(spec: Dict[str, Any], direction: Optional[torch.Tensor]):
    """构造一个只改输出的 forward hook。"""

    def hook(module: nn.Module, inputs: Any, output: Any) -> Any:
        t = _first_tensor(output)
        return _replace_first(output, _apply_tensor(t, spec, direction))

    return hook


def make_pre_hook(spec: Dict[str, Any], direction: Optional[torch.Tensor]):
    """构造一个只改输入的 forward_pre_hook（拷贝后修改，避免污染上游张量）。"""

    def hook(module: nn.Module, args: Any) -> Any:
        if not args:
            raise MetricError("模块输入是空序列")
        t = _first_tensor(args[0]).clone()
        return _replace_first(tuple(args), _apply_tensor(t, spec, direction))

    return hook


def calibration_direction(model: nn.Module, modules: Dict[str, nn.Module],
                          ids: Any, spec: Dict[str, Any]) -> torch.Tensor:
    """在标定 batch 上算切片 ``[lo, hi)`` 的平均激活方向（L2 未归一化）。

    ``where="input"`` 时方向取自模块输入，否则取自输出。
    """
    import torch
    name = spec.get("module")
    if name not in modules:
        raise MetricError("缺少模块：%r（无法标定方向）" % (name,))
    lo, hi = _specific_slice(spec)
    where = _where(spec)
    captured: Dict[str, Any] = {}
    handles = []

    def cap_out(mod, inp, out):
        captured["act"] = _first_tensor(out).detach()

    def cap_in(mod, args):
        if args:
            captured["act"] = _first_tensor(args[0]).detach()

    if where == "input":
        handles.append(modules[name].register_forward_pre_hook(cap_in))
    else:
        handles.append(modules[name].register_forward_hook(cap_out))
    try:
        with torch.no_grad():
            model(input_ids=ids)
    finally:
        for h in handles:
            h.remove()
    t = captured.get("act")
    if t is None:
        raise MetricError("标定前向没有抓到模块%s：%r"
                          % ("输入" if where == "input" else "输出", name))
    if hi > int(t.shape[-1]):
        raise MetricError("切片越界：标定激活最后一维宽 %d，请求 [%d:%d]"
                          % (int(t.shape[-1]), lo, hi))
    flat = t.reshape(-1, int(t.shape[-1]))[:, lo:hi].float()
    # 均值是 L2：交公式库 ``row_mean``（PY-1），Python 只把激活交出去。
    direction = ir_eval.evaluate("row_mean", [("x", flat.tolist(), "scalar")],
                                 out_unit="scalar")
    return torch.tensor(direction, dtype=t.dtype, device=t.device)


def run_intervention(model: nn.Module, ids: Any,
                     modules: Dict[str, nn.Module],
                     spec: Optional[Dict[str, Any]] = None,
                     direction: Optional[torch.Tensor] = None,
                     capture: Sequence[str] = (),
                     use_grad: bool = False) -> Tuple[Any, Dict[str, Any], int]:
    """一次前向：可选干预 + 可选激活抓取。

    返回 ``(output, captured, cost_forward)``；cost_forward 恒为 1。
    ``where="output"`` 时抓取看到干预后的输出；``where="input"`` 的 pre-hook
    也会在该模块（若同时被抓取）的 forward hook 之前生效。
    """
    import torch
    captured: Dict[str, Any] = {}
    handles: List[Any] = []
    mods = modules
    if spec is not None:
        name = spec.get("module")
        if name not in mods:
            raise MetricError("缺少模块：%r（无法干预）" % (name,))
        if _where(spec) == "input":
            handles.append(mods[name].register_forward_pre_hook(
                make_pre_hook(spec, direction)))
        else:
            handles.append(mods[name].register_forward_hook(
                make_hook(spec, direction)))

    def make_cap(cname: str):
        def fn(mod, inp, out):
            t = _first_tensor(out)
            if torch.is_tensor(t):
                captured[cname] = t.detach()
        return fn

    for cname in capture:
        if cname not in mods:
            raise MetricError("缺少模块：%r（无法抓 act）" % (cname,))
        handles.append(mods[cname].register_forward_hook(make_cap(cname)))

    ctx = torch.enable_grad() if use_grad else torch.no_grad()
    try:
        with ctx:
            out = model(input_ids=ids, labels=ids)
    finally:
        for h in handles:
            h.remove()
    return out, captured, 1
