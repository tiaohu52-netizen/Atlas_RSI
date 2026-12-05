"""虚构模型体系的形式化证书发射点（注册表侧）。

为什么有这个模块：虚构模型体系的角色（F1/F2/F3）、精度层级（P0-P4）与虚拟变量
分层（V1/V2/V3）在仓内的权威来源是注册表数据表 atlas_runtime/data/fictional_models.json
与读取它的 atlas_runtime.specimens.registry。形式化层能判定的只有**注册表自己的
读数**，所以本模块把注册表的读数投影成一份可判定的证书。

本模块不做任何判定：判定由 Lean 内核在 atlas-formal/scripts/fiction_obligations.py
生成的判定程序里完成。
"""

from __future__ import annotations

from typing import Any, Dict, List

from .specimens import registry

ARTIFACT_TAG = "fiction_registry_certificate"


def _axis_payload(axis: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "name": axis.get("name", ""),
        "kind": axis.get("kind", ""),
        "tolerance": axis.get("tolerance"),
    }


def certificate() -> Dict[str, Any]:
    """虚构模型注册表的证书：逐条对象的角色、精度层级、虚拟分层与安慰剂维度。"""
    catalogue = registry.describe()
    entries: List[Dict[str, Any]] = []
    for row in catalogue["entries"]:
        entries.append({
            "id": row.get("id", ""),
            "role": row.get("role", ""),
            "precision": row.get("precision", ""),
            "strata": list(row.get("dummy_strata", ())),
            "axes": [_axis_payload(axis) for axis in row.get("placebo_axes", ())],
        })
    return {
        "schema": ARTIFACT_TAG,
        "contract": catalogue.get("contract"),
        "count": catalogue.get("count"),
        "roles": list(registry.ROLES),
        "precisions": list(registry.PRECISIONS),
        "strata": list(registry.DUMMY_STRATA),
        "entries": entries,
    }
