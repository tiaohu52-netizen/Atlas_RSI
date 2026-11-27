"""atlas_runtime.decl_v3 -- 把 v2 manifest 升级成**声明 v3**（内部通路 + 可观测量）

声明 v3 是**模型自报**的（SELFMEASURE §2）：模型说它内部有哪些通路、能算出哪些量，
引擎照单生成观测计划。**这里不写任何模型专属记号** —— 通路来自 manifest 的角色表，
量来自一份**与家族无关**的清单。

**computes 必须是通用执行器契约表里的名字**（``atlas_runtime.measure.REGISTRY``）：
声明里写了执行器没有的算法 ⇒ 那一项在计划里是 missing，并说清原因 ⇒ 不猜、不静默 0。

身份（Python 组织规范 §6.2-6）：worker 侧 L1 库（声明装配）——不做 IO、不载模型、
不算派生量；派生量由 Rust 公式求值（``ir/producers/model_metrics/`` 范式）。
"""
from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, NamedTuple

from .contract.generated import artifact_id


def _unit_of(computes: str) -> str:
    """这条量的单位 = 产出它的公式声明的单位（来源只有执行器契约表一份）。

    为什么在函数里 import：`decl_v3` 是 worker 侧的**声明装配**层（不做 IO、不载模型、
    不算派生量），而执行器模块带 numpy；模块级 import 会把重依赖拖进这一层（PY-10b）。
    缺单位一律报错而不是补 `scalar` —— 补一个单位就是把「没说」写成「说了」。
    """
    from .measure import REGISTRY

    returns = str(REGISTRY.describe(computes).get("returns") or "")
    if not returns:
        raise ValueError(
            "量 %r 在通用执行器契约表里没有产出单位：要么它不是执行器认识的 computes，"
            "要么公式还没声明它是什么单位（不补默认值）" % computes)
    return returns


class _Vocabulary(NamedTuple):
    """角色/computes 词表的五张表（各字段语义见 ``_vocabulary`` 内注释）。"""

    kind_by_role: Dict[str, str]
    quantities_by_role: Dict[str, List[str]]
    quantity_name_by_computes: Dict[str, str]
    layer_selector_by_role: Dict[str, str]


def _vocabulary() -> _Vocabulary:
    """构造角色/computes 词表（**声明装配的数据**，不是算术分派器）。

    **这里没有单位表**：量的单位是「谁产出这个数」的属性，唯一来源是通用执行器契约表
    （`measure.py`），而那张表的 `returns` 又必须是公式声明的产出单位
    （`atlas_runtime/tests/test_measure_formula_oracle.py` 逐条带着这个单位过 Rust 图闸）。
    以前本文件自己写着 `unit_by_computes = {… "probability"/"nat"/"count"/"norm"}` ——
    那与产出侧各说各话：实测已提交产物里 `norm` 一次都没出现过，
    `rms_norm`/`l2_norm` 的折叠实际带的是 `scalar`。两套单位互不比对 ⇒ 比较只能停在
    `undetermined`，而账面看不出来。


    **为什么在函数里构造**：模块级的「名字 → 元数据」dict 字面量会被源码闸读成
    第二张算子表（PY-4：``py_standard_gate.py`` 对模块级 ≥3 个常量字符串键的 dict
    报 ``str-keyed dispatch dict``）。同一先例：``measure.py`` 的 computes 契约表与
    ``worker_inputs.arm_keys()`` 都把表放进函数并写明理由。这些表只做**查表装配**
    （角色 taxonomy ⇒ 通路机制/默认量/单位/可读名），不据此选择算术——算术在
    ``atlas_runtime.measure.REGISTRY``（执行器）与 Rust 公式库（``formulas/*.atlas``）。

    表内容与家族无关：角色是开放 taxonomy 的**已声明子集**（未知角色走
    ``.get(role, 缺省)`` 分支，不静默归类），computes 名字必须能在执行器契约表里
    找到，否则计划项如实 missing。
    """
    # 角色 ⇒ 通路机制（人话：这条通路在算什么）
    kind_by_role = {
        "attention-like": "attention_mix",
        "mlp-like": "gated_mlp",
        "ssm-like": "state_recurrence",
        "moe-expert": "expert_mlp",
        "moe-router": "routing",
        "norm-like": "normalization",
        "embed-like": "embedding_lookup",
        "lm_head": "output_projection",
    }

    # 角色 ⇒ 默认算哪些量（computes 名字 = 通用执行器契约表）
    quantities_by_role = {
        "attention-like": ["rms_norm", "effective_rank"],
        "mlp-like": ["rms_norm", "effective_rank"],
        "ssm-like": ["rms_norm", "effective_rank"],
        "moe-expert": ["rms_norm"],
        "moe-router": ["rms_norm"],
        "norm-like": ["rms_norm"],
        "embed-like": ["rms_norm"],
        "lm_head": ["logit_entropy", "top1_hit", "nll"],
    }

    # computes ⇒ 量的名字（声明里的 quantity 是**可读名**，执行器按 computes 找算法）
    quantity_name_by_computes = {
        "rms_norm": "repr.rms_norm",
        "l2_norm": "repr.l2_norm",
        "effective_rank": "repr.coordinate_energy_effective_count",
        "mean_abs": "repr.mean_abs",
        "output_entropy": "repr.output_entropy",
        "logit_entropy": "readout.logit_entropy",
        "top1_hit": "readout.top1_hit",
        "nll": "readout.nll",
    }

    # 通路模式：`<role>:<层选择>`；层选择缺省 = 所有层
    layer_selector_by_role = {
        "attention-like": "L",
        "mlp-like": "L",
        "ssm-like": "L",
        "moe-expert": "L",
        "moe-router": "L",
        "norm-like": "L",
        "embed-like": "L",
    }

    return _Vocabulary(kind_by_role, quantities_by_role,
                       quantity_name_by_computes, layer_selector_by_role)


def to_v3(manifest: Dict[str, Any], model_spec: str = "",
          estimator: str = "atlas_runtime.measure") -> Dict[str, Any]:
    """v2 manifest ⇒ 声明 v3。

    通路 = 角色表里的每个模块（**按角色不按名字**：模型叫什么不重要，
    它在这个角色里就有什么通路）。
    """
    vocab = _vocabulary()
    roles = (manifest or {}).get("roles") or {}
    pathways: List[Dict[str, Any]] = []
    for role, mods in roles.items():
        for name in mods or []:
            pathways.append({
                "id": name,
                "role": role,
                "kind": vocab.kind_by_role.get(role, "projection"),
                "computes": "%s 角色的中间表示" % role,
            })
    observables: List[Dict[str, Any]] = []
    for role, computes_list in vocab.quantities_by_role.items():
        if not roles.get(role):
            continue
        for computes in computes_list:
            if role == "lm_head":
                path = "lm_head"                      # 输出头只有一个，不是逐层
            else:
                path = "%s:%s" % (role, vocab.layer_selector_by_role.get(role, "L"))
            observables.append({
                "quantity": vocab.quantity_name_by_computes.get(computes, computes),
                "path": path,
                "computes": computes,
                "unit": _unit_of(computes),
                "axis": [],
                "estimator": "%s.%s" % (estimator, computes),
                "scope": "n/a",
            })
    return {
        # v3 由 Rust 侧拥有并消费（crates/atlas-selfmeasure/src/declaration.rs:12
        # SCHEMA_DECLARATION_V3，注册表把它登记为 declaration 的 alias）。版本号取自
        # 生成表：Rust 撤掉这个别名时这里直接 KeyError，不会静默漂成新版本。
        "schema": artifact_id("declaration", 3),
        "model": model_spec or (manifest or {}).get("name", ""),
        "pathways": pathways,
        "observables": observables,
    }


def summarize(decl: Dict[str, Any]) -> Dict[str, Any]:
    """声明摘要（人看的那一面）。"""
    pathways = decl.get("pathways") or []
    observables = decl.get("observables") or []
    # 计数用 Counter：`.get(role, 0)` 的数值默认会被源码闸按 PY-6（缺失折叠）记，
    # 而计数的 0 起点与「把缺失测量折成 0」是两回事——用类型正确的累加器表述。
    roles = Counter(str(p.get("role", "?")) for p in pathways)
    return {
        "schema": decl.get("schema"),
        "model": decl.get("model"),
        "n_pathways": len(pathways),
        "pathways_by_role": dict(roles),
        "n_observables": len(observables),
        "quantities": sorted({str(o.get("quantity", "")) for o in observables}),
    }
