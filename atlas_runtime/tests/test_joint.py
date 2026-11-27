#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""atlas_runtime 自检之「联合模型」：模型 + 若干槽 = 一个可声明、可计量、可换装的系统

对应目标里的三条：
  J1 **联合模型也能体现**：模型 + 外部槽（LoRA/适配器/外部表…）组成的系统，
     仍然走同一套「声明 → 剖面 → 判决」通路，槽的贡献**可计量**。
  J2 **换装零改代码**：换一个 checkpoint / 换一组槽 ⇒ 只换 snapshot，判据代码一行不改。
  J3 **槽的四个必答问题**：挂哪 / 怎么生效 / 能被谁测到 / 怎么计量。

零 GPU、CPU、秒级。
"""
import os
import sys
import tempfile

import numpy as np
import torch
import torch.nn as nn

PKG_PARENT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PKG_PARENT)

from atlas_runtime.contract import Caliber, Criterion, Snapshot          # noqa: E402
from atlas_runtime.criteria.core import judge, judge_all                 # noqa: E402
from atlas_runtime.declaration import declare                            # noqa: E402
from atlas_runtime.probes.base import Batch, ProbeContext, ProbeRegistry  # noqa: E402
from atlas_runtime.probes.readout import ReadoutProbe                    # noqa: E402
from atlas_runtime.probes.transport import TransportProbe                # noqa: E402
from atlas_runtime.slots import Slot, SlotRegistry, SlotSpec             # noqa: E402
from atlas_runtime.synth import dense_toy                                # noqa: E402

FAILED = []


def chk(name, cond, detail=""):
    print(("  PASS  " if cond else "  FAIL  ") + name + ("" if cond else "   << " + str(detail)[:220]))
    if not cond:
        FAILED.append(name)


class DeltaSlot(Slot):
    """外部增量槽（模拟 LoRA / 适配器 / 任何"不属于模型本身但影响模型"的东西）。

    挂法：**按角色**（attach.roles），不按模块名 ⇒ 换模型不用改槽。
    生效：前向改写（out ← out + Δ）
    可见：探针通过 ctx.cache['slot_deltas'] 看到增量 ⇒ transport.slot_ratio / slot_cos
    计量：‖Δ‖/‖out‖ 与 cos(Δ, out)
    """
    kind = "delta"

    def __init__(self, spec: SlotSpec):
        super().__init__(spec)
        self.deltas = {}

    def attach(self, model, manifest) -> None:
        mods = dict(model.named_modules())
        scale = float(self.spec.params.get("scale", 0.1))
        for role in self.spec.attach.get("roles", ["mlp-like"]):
            for nm in manifest.get("roles", {}).get(role, []):
                m = mods.get(nm)
                if m is None:
                    continue
                self.handles.append(m.register_forward_hook(self._mk(nm, scale)))

    def _mk(self, nm, scale):
        def f(mod, inp, out):
            # 增量必须**与输出同尺度且非同向**：常数 delta 会被 LayerNorm/RMSNorm 归一化掉
            # （实测 logits 只差 5e-7 ⇒ 等于没加）⇒ 用按 out.std() 成比例的固定随机方向
            g = torch.Generator(device=out.device)
            g.manual_seed(abs(hash(nm)) % (2 ** 31))
            d = (scale * out.std().clamp_min(1e-6)
                 * torch.randn(out.shape, generator=g, device=out.device, dtype=out.dtype))
            self.deltas[nm] = d
            return out + d
        return f


def make_batch(vocab=64, T=48, seed=0):
    torch.manual_seed(seed)
    ids = torch.randint(0, vocab, (1, T))
    tgt = torch.roll(ids, -1, dims=1)
    half = T // 2
    seg = torch.zeros(1, T, dtype=torch.long)
    seg[0, half:] = 1
    pos = torch.zeros(1, T, dtype=torch.bool)
    pos[0, half:] = True
    return Batch(sample_id="s0", input_ids=ids, target_ids=tgt, seg_ids=seg,
                 seg_names=["prompt", "body"], positions=pos,
                 extra={"rowset": "synth", "scope": "n/a"})


def build(snapshot_id, scale=None, seed=0):
    """建一个（模型 [+ 槽]）的 snapshot。scale=None ⇒ 裸模型；否则挂一个 DeltaSlot。"""
    model = dense_toy(seed=seed)
    man = declare(model, name="joint")
    reg = SlotRegistry()
    slot = None
    if scale is not None:
        spec = SlotSpec(key="delta.s1", kind="delta",
                        attach={"roles": ["mlp-like"]}, effect="forward",
                        applies_at="both", visible=["transport.slot_ratio", "transport.slot_cos"],
                        metric={"scale": scale}, params={"scale": scale})
        reg.register(spec, builder=lambda s: DeltaSlot(s))
        slot = reg.load("delta.s1", model, man)
    batch = make_batch(seed=seed)
    ctx = ProbeContext(model, man, batch, device="cpu", snapshot_id=snapshot_id,
                       script="tests", model_hash=man.get("weight_hash", ""))
    if slot is not None:
        ctx.cache["slot_deltas"] = slot.deltas
    pr = ProbeRegistry()
    pr.register(ReadoutProbe())
    pr.register(TransportProbe())
    bundles = pr.run(ctx)
    snap = Snapshot(tempfile.mkdtemp(), snapshot_id,
                    {"model": "joint", "slots": [s.summary() for s in reg.instances.values()]})
    for b in bundles:
        snap.put(b)
    snap.save()
    if slot is not None:
        slot.detach()
    return model, man, snap, reg


def main():
    print("=" * 92)
    print("J1 联合模型：模型 + 外部槽，走同一套通路")
    print("=" * 92)
    m0, man0, snap0, reg0 = build("joint_base")
    m1, man1, snap1, reg1 = build("joint_slotted", scale=1.0)
    chk("裸模型 snapshot 有读数", snap0.has("readout.hit"))
    chk("带槽模型 snapshot 有读数", snap1.has("readout.hit"))
    chk("带槽模型量到搬运量", snap1.has("transport.self_cos"), str(snap1.keys()))
    chk("槽的增量被 transport 探针看见（slot_ratio 存在）", snap1.has("transport.slot_ratio"),
        str(snap1.keys()))
    if snap1.has("transport.slot_ratio"):
        v = np.asarray(snap1.get("transport.slot_ratio").value)
        chk("slot_ratio 为正（增量确实进到了前向）", float(np.nanmax(v)) > 0, str(v))
    chk("槽清单进了 snapshot 元信息", bool(snap1.model.get("slots")), str(snap1.model))
    if snap1.model.get("slots"):
        s = snap1.model["slots"][0]
        chk("槽四要素齐全（挂哪/生效/可见/计量）",
            all(k in s for k in ("attach", "effect", "visible", "metric")), str(s))
        chk("槽按角色挂载（不写死模块名）", "roles" in s.get("attach", {}), str(s.get("attach")))

    print()
    print("=" * 92)
    print("J2 换装零改代码：换 checkpoint / 换槽 ⇒ 只换 snapshot，判据不改")
    print("=" * 92)
    crit = Criterion(key="joint.nll", proposition="联合系统的读数型判决（证明判据与状态解耦）",
                     fn=lambda ctx: {"verdict": "nll %.6f" % float(np.asarray(ctx.bundle("readout.nll").value).mean()),
                                     "value": float(np.asarray(ctx.bundle("readout.nll").value).mean()),
                                     "detail": "同一批判据对两个不同状态的 snapshot 求值"},
                     inputs=["readout.nll"], unit="nll")
    j0 = judge(snap0, crit)
    j1 = judge(snap1, crit)
    chk("两个 snapshot 都出判决", j0.status == "ok" and j1.status == "ok",
        "%s / %s" % (j0.reason, j1.reason))
    # 用 **连续量 nll** 判别状态（hit 在随机模型上几乎恒为 0，判别力不够）
    chk("两个状态读数不同（状态确实变了）", abs(j0.value - j1.value) > 1e-9,
        "%s vs %s" % (j0.value, j1.value))
    chk("判据对象在两次求值之间未改（纯函数）", judge(snap0, crit).to_dict() == j0.to_dict())

    # 再换一次"checkpoint"（不同随机种子 = 另一个权重状态）
    _, _, snap2, _ = build("joint_seed7", scale=None, seed=7)
    j2 = judge(snap2, crit)
    chk("第三个状态也能用同一批判据求值", j2.status == "ok", j2.reason)
    chk("三个状态读数互不相同",
        len({round(j0.value, 9), round(j1.value, 9), round(j2.value, 9)}) == 3,
        "%s %s %s" % (j0.value, j1.value, j2.value))

    print()
    print("=" * 92)
    print("J3 槽的声明式登记：n-gram 表也是同一种对象")
    print("=" * 92)
    from atlas_runtime.slots import NGramTableSlot
    reg = SlotRegistry()
    spec = SlotSpec(key="ngram.fullbook", kind="ngram_table",
                    attach={"role": "internal-ngram-path"}, effect="forward",
                    applies_at="both", visible=["corpus.supply", "transport.slot_ratio"],
                    metric={"supply_scope": "train"}, params={"n": 2})
    reg.register(spec, builder=lambda s: NGramTableSlot(s))
    inst = reg.load("ngram.fullbook", None, {})
    chk("n-gram 表可作为槽注册并装载", inst.summary()["mode"] == "declarative", str(inst.summary()))
    chk("n-gram 槽声明了挂点（模型内的查表通路）",
        inst.summary()["attach"].get("role") == "internal-ngram-path", str(inst.summary()["attach"]))
    chk("n-gram 槽声明了可见性（能被哪些判据引用）",
        "corpus.supply" in inst.summary()["visible"], str(inst.summary()["visible"]))
    chk("槽可序列化（可存成配置）", isinstance(inst.summary(), dict))

    print()
    print("=" * 92)
    if FAILED:
        print("RESULT: FAIL %d -> %s" % (len(FAILED), FAILED))
        return 1
    print("RESULT: ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
