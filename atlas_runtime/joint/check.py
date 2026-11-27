#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""组合校验：把 `atlas.coupling_route/1` 的主路真正接进联合前向再测一次。

一阶求解给的是「每个格点单独接上时能省多少 CE」；它**不是**训练收益，也没有
回答多个交换点同时在位时会不会互相抵消。这里只做一件事：

* 用测量侧的基（`bases.npz`）与求解器导出的算子（`atlas.coupling_maps/1`），
  把主路的每个交换点还原成该层输入上的增量；
* 在同一分支上分别测：骨架 / 主路全接 / 每个交换点单独接；
* 报 `ΔCE`、单点之和、交互 `ΔΔ`、路径读数 `ΔS` 与实际位移比。

`ΔΔ = ΔCE(全接) − Σ ΔCE(单点)`：负值说明组合比线性相加更差（互相抵消），
正值说明有协同。两者都不等于训练收益，但足以否掉「一阶高分 = 可执行」的推断。
"""
from __future__ import annotations

import copy
from typing import Dict, List, Sequence


from .. import ir_eval
from .aligned import AlignedTower, Injection


def build_specs(route: dict, maps: dict, bases_path: str, scale: float = 1.0) -> List[Injection]:
    """从路、算子导出与测量基构造可执行交换点。"""
    import numpy as np
    npz = np.load(bases_path)
    tap_pos = {int(t): i for i, t in enumerate(npz["big_taps"])}
    layer_pos = {int(l): i for i, l in enumerate(npz["small_layers"])}
    by_key = {
        (int(m["small_layer"]), int(m["big_tap"])): m for m in maps["maps"]
    }
    specs: List[Injection] = []
    for ex in route["primary"]["exchanges"]:
        key = (int(ex["small_layer"]), int(ex["big_tap"]))
        if key not in by_key:
            raise RuntimeError(f"算子导出缺少格点 {key}")
        if key[0] not in layer_pos or key[1] not in tap_pos:
            raise RuntimeError(f"测量基缺少格点 {key}")
        item = by_key[key]
        dim_b, dim_g = int(item["dim_b"]), int(item["dim_g"])
        w = np.asarray(item["operator"], dtype=np.float32).reshape(dim_b, dim_g)
        specs.append(
            Injection(
                small_layer=key[0],
                big_tap=key[1],
                w=w * scale,
                phi=npz["phi"][tap_pos[key[1]]],
                mu_b=npz["mu_b"][tap_pos[key[1]]],
                psi=npz["psi"][layer_pos[key[0]]],
            )
        )
    specs.sort(key=lambda s: s.small_layer)
    return specs


def _self_text(tower: AlignedTower, branch: dict) -> str:
    """用一步预测构造自轨迹分支文本（与测量侧同口径）。"""
    import torch
    enc = branch["enc"]
    tokens = torch.tensor(enc.ids_s, device=tower.device, dtype=torch.long)
    tokens[1:] = branch["next_ids"]
    text = tower.tok_s.decode(
        tokens.tolist(), skip_special_tokens=True, clean_up_tokenization_spaces=False
    )
    return text


def run_check(
    tower: AlignedTower,
    texts: Sequence[str],
    route: dict,
    maps: dict,
    bases_path: str,
    seq_len: int = 384,
    scale: float = 1.0,
) -> dict:
    """逐章测骨架 / 全接 / 单点，返回聚合与逐章读数。"""
    import numpy as np
    specs = build_specs(route, maps, bases_path, scale)
    if not specs:
        raise RuntimeError("主路没有交换点，无法做组合校验")
    npz = np.load(bases_path)
    layer_pos = {int(l): i for i, l in enumerate(npz["small_layers"])}
    h_rms = {int(l): float(npz["h_rms"][i]) for l, i in layer_pos.items()}
    d_small = int(npz["d_small"][0])
    ceiling = route.get("displacement_ceiling")

    per_chapter = []
    total_n = {"a": 0, "b": 0}
    acc = {
        "hard0_a": 0.0, "hard0_b": 0.0,
        "hard_route_a": 0.0, "hard_route_b": 0.0,
    }
    single_a = [[0.0, 0] for _ in specs]     # (weighted CE 和, 权重)
    disp_sq: Dict[int, float] = {s.small_layer: 0.0 for s in specs}
    disp_n = 0
    taps = sorted({s.big_tap for s in specs})

    for ci, text in enumerate(texts):
        a = tower.branch(text, taps, seq_len)
        text_b = _self_text(tower, a)
        b = tower.branch(text_b, taps, seq_len)
        n_a, n_b = int(a["n"]), int(b["n"])
        route_a = tower.measure_with(a, specs)["hard"]
        route_b = tower.measure_with(b, specs)["hard"]
        detail = {
            "chapter": ci,
            "n_a": n_a,
            "n_b": n_b,
            "hard0_a": a["hard"],
            "hard0_b": b["hard"],
            "hard_route_a": route_a,
            "hard_route_b": route_b,
            "singles_a": [],
        }
        for si, spec in enumerate(specs):
            hard_single = tower.measure_with(a, [spec])["hard"]
            detail["singles_a"].append(hard_single)
            single_a[si][0] += hard_single * n_a
            single_a[si][1] += n_a
        actual = tower.measure_with(a, specs)["displacement_sq"]
        for layer, sq in actual.items():
            disp_sq[layer] += sq
        disp_n += n_a
        acc["hard0_a"] += a["hard"] * n_a
        acc["hard0_b"] += b["hard"] * n_b
        acc["hard_route_a"] += route_a * n_a
        acc["hard_route_b"] += route_b * n_b
        total_n["a"] += n_a
        total_n["b"] += n_b
        per_chapter.append(detail)

    # 逐路由 CE 是 L2 比值：交公式库 `ratio`（PY-1）。Python 只出 L1 累计量与计数。
    ce0_a = ir_eval.ratio_of(acc["hard0_a"], total_n["a"], "scalar")
    ce0_b = ir_eval.ratio_of(acc["hard0_b"], total_n["b"], "scalar")
    ce_route_a = ir_eval.ratio_of(acc["hard_route_a"], total_n["a"], "scalar")
    ce_route_b = ir_eval.ratio_of(acc["hard_route_b"], total_n["b"], "scalar")
    delta_route = ce0_a - ce_route_a
    singles = []
    for (sum_ce, n), spec in zip(single_a, specs):
        ce_single = ir_eval.ratio_of(sum_ce, n, "scalar")
        singles.append({
            "small_layer": spec.small_layer,
            "big_tap": spec.big_tap,
            "hard_single_a": ce_single,
            "delta_hard_a": ce0_a - ce_single,
        })
    delta_single_sum = sum(item["delta_hard_a"] for item in singles)
    interaction = delta_route - delta_single_sum

    predicted = {
        (int(e["small_layer"]), int(e["big_tap"])): float(e["displacement_ratio"])
        for e in route["primary"]["exchanges"]
    }
    displacement = []
    for spec in specs:
        # 位移比是 L2 比值：交公式库 `ratio`（PY-1）。
        ratio = ir_eval.ratio_of(
            float(np.sqrt(ir_eval.ratio_of(disp_sq[spec.small_layer],
                                           max(disp_n, 1) * d_small, "scalar"))),
            max(h_rms[spec.small_layer], 1e-30), "scalar")
        displacement.append({
            "small_layer": spec.small_layer,
            "big_tap": spec.big_tap,
            "predicted_ratio": predicted.get((spec.small_layer, spec.big_tap)),
            "measured_ratio": ratio,
        })

    # 幅度扫描：对预测增益最大的几个交换点，单独扫正负尺度。
    # 若 CE 在 +ε 就上升而在 −ε 下降，说明符号/作用点错了；
    # 若 +ε 下降、放大后才上升，说明是有限步非线性，需要按实测找安全幅度。
    gain_by_key = {
        (int(e["small_layer"]), int(e["big_tap"])): float(e["gain"])
        for e in route["primary"]["exchanges"]
    }
    ranked = sorted(
        specs, key=lambda item: gain_by_key[(item.small_layer, item.big_tap)]
    )[-3:]
    scale_sweep = []
    if per_chapter:
        a0 = tower.branch(texts[0], taps, seq_len)
        for spec in ranked:
            points = {}
            for scale in (-1.0, -0.25, -0.05, 0.0, 0.05, 0.25, 0.5, 1.0):
                if scale == 0.0:
                    points["0.0"] = a0["hard"]
                    continue
                scaled = Injection(
                    small_layer=spec.small_layer,
                    big_tap=spec.big_tap,
                    w=spec.w * scale,
                    phi=spec.phi,
                    mu_b=spec.mu_b,
                    psi=spec.psi,
                )
                points[str(scale)] = tower.measure_with(a0, [scaled])["hard"]
            scale_sweep.append({
                "small_layer": spec.small_layer,
                "big_tap": spec.big_tap,
                "predicted_gain": gain_by_key.get((spec.small_layer, spec.big_tap)),
                "hard": points,
            })

    s0 = ce0_b - ce0_a
    s_route = ce_route_b - ce_route_a
    delta_s = s_route - s0
    measured_max = max(item["measured_ratio"] for item in displacement)
    result = {
        "kind": "coupling_check_report",
        "route_run": route.get("run"),
        "route_id": route["primary"]["id"],
        "operator_scale": scale,
        "exchanges": len(specs),
        "chapters": len(texts),
        "seq_len": seq_len,
        "units": "nat/token; A=human chapters, B=self-trajectory",
        "hard_ce": {
            "skeleton_a": ce0_a,
            "skeleton_b": ce0_b,
            "route_a": ce_route_a,
            "route_b": ce_route_b,
            "delta_route_a": delta_route,
            "delta_single_sum": delta_single_sum,
            "interaction_delta_delta": interaction,
            "relative_delta_route": (ir_eval.ratio_of(delta_route, ce0_a, "scalar")
                                      if ce0_a else None),
        },
        "path": {
            "S_skeleton": s0,
            "S_route": s_route,
            "delta_S": delta_s,
            "path_ok": delta_s <= 0.0,
        },
        "singles": singles,
        "displacement": displacement,
        "measured_max_displacement_ratio": measured_max,
        "ceiling": ceiling,
        "ceiling_ok": (ceiling is None) or (measured_max <= float(ceiling)),
        "support_ok": delta_route > 0.0 and ((ceiling is None) or measured_max <= float(ceiling)),
        "scale_sweep": scale_sweep,
        "per_chapter": per_chapter,
        "why": [
            "ΔΔ=全接−单点之和；负值=交换点互相抵消，正=协同",
            "路径读数 S=CE_self−CE_corpus；ΔS≤0 表示路没有把状态差推大",
            "位移比按实际增量重算；与一阶 predicted_ratio 的差异是线性化误差",
            "这不是训练收益：只在固定 holdout 章、冻结两塔、无优化的条件下测一次前向",
        ],
    }
    return result


def greedy_search(
    tower: AlignedTower,
    texts: Sequence[str],
    route: dict,
    maps: dict,
    bases_path: str,
    seq_len: int = 384,
    scale: float = 1.0,
    tolerance: float = 0.0,
) -> dict:
    """在调参章上逐个加入交换点，用**联合前向**的 CE 决定去留。

    目标函数是真实可测的 holdout（这里用调参章）hard CE，不是一阶增益之和。
    每一轮把当前集合与一个候选同时接上，只有严格降低 CE 才接纳；
    没有候选能再降低就停。返回选中的子集与逐轮读数，子集可直接成路。
    """
    specs = build_specs(route, maps, bases_path, scale)
    taps = sorted({spec.big_tap for spec in specs})
    branches = [tower.branch(text, taps, seq_len) for text in texts]
    weights = [int(branch["n"]) for branch in branches]

    def mean_ce(chosen: List[Injection]) -> float:
        total = 0.0
        for branch, weight in zip(branches, weights):
            total += tower.measure_with(branch, chosen)["hard"] * weight
        return ir_eval.ratio_of(total, ir_eval.sum_of(weights, "count"), "scalar")

    baseline = mean_ce([])
    chosen: List[Injection] = []
    chosen_keys = set()
    rounds = []
    current = baseline
    while True:
        best = None
        for spec in specs:
            if (spec.small_layer, spec.big_tap) in chosen_keys:
                continue
            value = mean_ce(chosen + [spec])
            if value < current - tolerance and (best is None or value < best[1]):
                best = (spec, value)
        if best is None:
            break
        chosen.append(best[0])
        chosen_keys.add((best[0].small_layer, best[0].big_tap))
        rounds.append({
            "round": len(rounds) + 1,
            "small_layer": best[0].small_layer,
            "big_tap": best[0].big_tap,
            "hard_ce": best[1],
            "delta_from_previous": current - best[1],
        })
        current = best[1]

    subset = copy.deepcopy(route)
    keep = {(spec.small_layer, spec.big_tap) for spec in chosen}
    subset["primary"]["exchanges"] = [
        ex for ex in subset["primary"]["exchanges"]
        if (int(ex["small_layer"]), int(ex["big_tap"])) in keep
    ]
    return {
        "selected": [
            {"small_layer": spec.small_layer, "big_tap": spec.big_tap} for spec in chosen
        ],
        "rounds": rounds,
        "baseline_hard_ce": baseline,
        "final_hard_ce": current,
        "delta_hard_ce": baseline - current,
        "tolerance": tolerance,
        "operator_scale": scale,
        "tune_chapters": len(texts),
        "route": subset,
    }
