"""联合场读数汇总：能量加权的按秩容量与总量分解。

拆出来是为了单文件 < 800 行（设计 PY-10「禁止巨石文件」）；口径与 ``field.py`` 同源，
桶顺序仍来自声明数据表（``joint_composition``），不在代码里写塔名。
"""
from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, Sequence

from .. import ir_eval
from .model import tower_names


def _towers() -> Sequence[str]:
    return tuple(tower_names())


def _energy(row: Dict[str, Any]) -> float:
    """RMS 权重平方 × 元素数（L2：平方交公式库 ``square``，Python 不写 `**`）。"""
    sq = ir_eval.evaluate("square", [("x", row["target_rms_weight"], "scalar")],
                          out_unit="scalar")
    return sq * row["weight_numel"]


def capacity_summary(rows: Sequence[Dict[str, Any]], ranks: Sequence[int]) -> Dict[str, Any]:
    """能量加权的按秩捕获；只统计真正测到容量的模块。"""
    out: Dict[str, Any] = {}
    for r in ranks:
        key = str(r)
        buckets = {t: [0.0, 0.0, 0.0, 0.0, 0] for t in _towers()}
        # [best_num, random_num, den, n_modules, random_missing_rows]
        for row in rows:
            cap = row["capacity_by_rank"].get(key)
            if not cap or cap.get("best") is None:
                continue
            e = _energy(row)
            if e <= 0.0:
                continue
            b = buckets.setdefault(row["tower"], [0.0, 0.0, 0.0, 0.0, 0])
            b[0] += e * cap["best"]
            b[2] += e
            b[3] += 1
            random_cap = cap.get("random")
            if random_cap is None:
                # 随机对照容量没测到：这一行**不参与**随机加权，并计数标记该桶不完整。
                # 以前 `or 0.0` 会把缺测当成"随机捕获率为 0"计入分子，压低 random_weighted。
                b[4] += 1
            else:
                b[1] += e * float(random_cap)
        total_den = sum(v[2] for v in buckets.values())
        # 随机加权只在**所有**参与行都有对照时成立；分母也只按有对照的行算，
        # 不让缺测行以 0 的身份进入分母（否则"缺"会伪装成"低捕获"）。
        random_missing = int(sum(v[4] for v in buckets.values()))
        random_den = sum(v[2] for v in buckets.values() if v[4] == 0)
        out[key] = {
            "best_weighted": (
                ir_eval.ratio_of(ir_eval.sum_of([v[0] for v in buckets.values()], "scalar"),
                                 total_den, "scalar")
                if total_den > 0 else None
            ),
            "random_weighted": (
                ir_eval.ratio_of(ir_eval.sum_of([v[1] for v in buckets.values()], "scalar"),
                                 random_den, "scalar")
                if random_den > 0 and random_missing == 0 else None
            ),
            # 缺随机对照的行不折叠成 0：整体结论要么成立，要么明确标 missing/partial
            "random_missing_rows": random_missing,
            "energy_measured": total_den,
            "random_energy_measured": random_den,
            "by_tower": {
                t: {
                    "best_weighted": (ir_eval.ratio_of(v[0], v[2], "scalar")
                                      if v[2] > 0 else None),
                    "random_weighted": (ir_eval.ratio_of(v[1], v[2], "scalar")
                                        if v[2] > 0 and v[4] == 0 else None),
                    "random_missing_rows": int(v[4]),
                    "energy_measured": v[2],
                    "n_modules": int(v[3]),
                }
                for t, v in buckets.items()
            },
        }
    return out


def summarize(rows: Sequence[Dict[str, Any]], ranks: Sequence[int]) -> Dict[str, Any]:
    """联合结构读数：总能量、结构包裹、真正在图上、以及塔/角色分解。"""
    total = sum(_energy(r) for r in rows)
    wrap = sum(_energy(r) for r in rows if r["reach_lora"])
    active = sum(_energy(r) for r in rows if r["reach_lora"] and r["joint_path"])
    on_path = sum(_energy(r) for r in rows if r["joint_path"])
    by_tower: Dict[str, Dict[str, float]] = {
        t: {"total": 0.0, "wrap": 0.0, "active": 0.0, "on_path": 0.0} for t in _towers()
    }
    by_role: Dict[str, Dict[str, float]] = defaultdict(
        lambda: {"total": 0.0, "wrap": 0.0, "active": 0.0}
    )
    for row in rows:
        e = _energy(row)
        t = row["tower"]
        role = row["role"]
        bt = by_tower.setdefault(t, {"total": 0.0, "wrap": 0.0, "active": 0.0, "on_path": 0.0})
        bt["total"] += e
        bt["on_path"] += e if row["joint_path"] else 0.0
        if row["reach_lora"]:
            bt["wrap"] += e
            bt["active"] += e if row["joint_path"] else 0.0
        by_role[role]["total"] += e
        if row["reach_lora"]:
            by_role[role]["wrap"] += e
            by_role[role]["active"] += e if row["joint_path"] else 0.0
    denom = total if total > 0 else 1e-12
    return {
        "target_energy_total": total,
        "target_energy_reachable_lora": wrap,
        "reachable_energy_frac": ir_eval.ratio_of(wrap, denom, "scalar"),
        "joint_active_energy": active,
        "joint_active_energy_frac": ir_eval.ratio_of(active, denom, "scalar"),
        "inert_wrapped_energy_frac": ir_eval.ratio_of(wrap - active, denom, "scalar"),
        "joint_path_energy_frac": ir_eval.ratio_of(on_path, denom, "scalar"),
        "target_energy_by_tower": {t: v["total"] for t, v in by_tower.items()},
        "structurally_wrapped_energy_frac_by_tower": {
            t: (ir_eval.ratio_of(v["wrap"], v["total"], "scalar")
                if v["total"] > 0 else None)
            for t, v in by_tower.items()
        },
        "active_energy_frac_by_tower": {
            t: (ir_eval.ratio_of(v["active"], v["total"], "scalar")
                if v["total"] > 0 else None)
            for t, v in by_tower.items()
        },
        "target_energy_by_role": {k: v["total"] for k, v in by_role.items()},
        "active_energy_frac_by_role": {
            k: (ir_eval.ratio_of(v["active"], v["total"], "scalar")
                if v["total"] > 0 else None)
            for k, v in by_role.items()
        },
        "capacity_by_rank": capacity_summary(rows, ranks),
        "inert_wrapped_modules": {
            "count": sum(1 for r in rows if r["reach_lora"] and not r["joint_path"]),
            "by_tower": {
                t: sum(
                    1
                    for r in rows
                    if r["tower"] == t and r["reach_lora"] and not r["joint_path"]
                )
                for t in _towers()
            },
            "sample": [
                r["module"]
                for r in rows
                if r["reach_lora"] and not r["joint_path"]
            ][:20],
        },
        "joint_path_check": {
            "inert_with_energy": [
                r["module"]
                for r in rows
                if r["joint_path"] == 0 and _energy(r) > 0.0
            ]
        },
    }


