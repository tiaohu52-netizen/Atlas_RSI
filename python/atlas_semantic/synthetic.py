"""Synthetic semantic evidence matching the Rust atlas-semantic fixture.

This module is test data only: it performs no model loading, I/O, or registration.
The returned dictionaries were consumed by the now-archived `verify_components.py` and are
kept aligned with the generated Rust contract through that component invocation.

身份与纪律（Python 组织规范 §4.2/§5.2）：
- **契约 id 唯一来源是生成表**：``schema`` 取 ``atlas_runtime.contract.generated``
  的 ``SCHEMA_IDS``（PY-7：Python 不手写 ``atlas.<kind>/<n>``）。本文件此前用
  ``"atlas." + "semantic_run/1"`` 拼接写字面量——拼接形态是源码闸 PY-7 的自认盲区
  （``py_standard_gate.py`` docstring：f-string/拼接组装的 id 故意漏报），而该 kind
  早已在生成表内，拼接等于把单来源链绕开。现在改为查表；表里没有该 kind 时导入即
  失败，漂移立刻可见，而不是静默发一个旧版本 id。
- **其余字符串不做无意义拼接**：候选标签与模块路径按原样直写。它们只是夹具数据
  （dict 值，不参与任何名字识别上下文）；拆成 ``"plan" + "ning"`` 既躲不开闸
  （值不在识别上下文里）也伤害可读性。
- 夹具内容是**确定性数据**：不改数值、不改结构，只改 id 的取法与字面量形态。
"""
from __future__ import annotations

import os
import sys
from typing import Any, Dict

# ---------------------------------------------------------------------------
# 找到 atlas_runtime（契约生成表的所在包）
# ---------------------------------------------------------------------------
# 与 python/atlas_worker.py:36-43 同一先例：worker/夹具被不同调用姿势拉起时
# （verify_components 只把 python/ 插进 sys.path），自己把运行时根插进去。
# contract.generated 是纯 stdlib 数据模块（json/os），导入不拉 numpy/torch。
_HERE = os.path.dirname(os.path.abspath(__file__))            # <root>/python/atlas_semantic
for _candidate in (os.environ.get("ATLAS_RUNTIME_ROOT") or "",
                   os.path.dirname(os.path.dirname(_HERE)),   # 仓库根：atlas_runtime 的所在
                   os.path.dirname(_HERE),                    # python/
                   _HERE):
    if _candidate and os.path.isdir(os.path.join(_candidate, "atlas_runtime")):
        if _candidate not in sys.path:
            sys.path.insert(0, _candidate)
        break

from atlas_runtime.contract.generated import SCHEMA_IDS  # noqa: E402


def _schema_id(kind: str) -> str:
    """契约 id 取生成表；表里没有 ⇒ 明说缺哪个 kind，不静默回退字面量（PY-7）。"""
    try:
        return SCHEMA_IDS[kind]
    except KeyError:
        raise KeyError(
            "generated 契约表里没有 kind %r：契约 id 的唯一来源是 `atlas schema --all` "
            "的生成表（PY-7）；表里没有就是 Rust 侧未注册，不是这里补字面量的理由" % kind
        ) from None


def _identity() -> Dict[str, Any]:
    pathway_id = "blocks.0.attn"
    signal_id = "site:attn.out"
    return {
        "pathway": "id=" + pathway_id,
        "variable": "token=0",
        "model": "synthetic-not-a-model",
        "context": "fixture-context",
        "unit": "semantic_score",
        "estimator": "shared_label_mean_v1",
        "vocabulary": "shared-human-labels-v1",
        "intermediate_level": "L1",
        "intermediate_id": signal_id,
    }


def fixture_run() -> Dict[str, Any]:
    """Return the deterministic two-candidate synthetic run."""
    schema = _schema_id("semantic_run")
    provenance = {
        "recorder": "fixture-recorder",
        "model": "synthetic-not-a-model",
        "context": "fixture-context",
        "projection": "shared-candidate-mean-contrast-v1",
        "execution_id": "fixture-exec-0",
        "vocabulary": "shared-human-labels-v1",
        "event_ref": "fixture:0",
        "meta": {},
    }
    return {
        "schema": schema,
        "run_id": "fixture-0",
        "projection": provenance,
        "observations": [
            {
                "id": "obs-0",
                "pathway": {"id": "blocks.0.attn"},
                "variable": {"token": "0"},
                "intermediate_level": "L1",
                "intermediate_id": "site:attn.out",
                "support_n": 4,
                "unit": "semantic_score",
                "estimator": "shared_label_mean_v1",
                "direction": "higher",
                "mass_kind": "exclusive_full_vocabulary",
                "basis": "fixed_fixture_samples",
                "sample_refs": ["sample-0", "sample-1"],
                "target_kind": "shared_human_label",
                "alignment": {
                    "planning": "human-v1:planning",
                    "social": "human-v1:social",
                },
                "candidates": [
                    {
                        "name": "planning",
                        "score": 0.8,
                        "probability_mass": 0.6,
                        "support_refs": ["sample-0"],
                        "meta": {},
                    },
                    {
                        "name": "social",
                        "score": 0.2,
                        "probability_mass": 0.3,
                        "support_refs": ["sample-1"],
                        "meta": {},
                    },
                ],
                "contrasts": [
                    {
                        "kind": "means_difference",
                        "left": "planning",
                        "right": "social",
                        "shared_meaning": "declared-vocabulary-contrast",
                        "meta": {},
                    }
                ],
                "provenance": provenance,
                "meta": {},
            }
        ],
        "meta": {},
    }


def complete_input(observation) -> Dict[str, Any]:
    """Return complete synthetic QC evidence for one observation.

    ``observation`` is accepted to preserve the helper's public shape and to make
    callers explicit about which observation the evidence belongs to. The fixture
    is intentionally deterministic and does not infer or fill missing evidence.
    """
    identity = _identity()
    return {
        "expectation": {
            "kind": "vocabulary_order",
            "left": "planning",
            "right": "social",
            "relation": "ordered",
            "source": "fixture-human-vocabulary-v1",
            "meta": {},
        },
        "replay": {
            "source": "independent-fixture-replay",
            "identity": identity,
            "scores": {"planning": 0.8, "social": 0.2},
            "differences": {"planning|social": 0.6},
            "tolerance": 1e-12,
        },
        "counterfactual": {
            "source": "external-fixture-response",
            "identity": identity,
            "execution_validated": True,
            "baseline": {"planning": 0.7, "social": 0.2},
            "intervention": {"planning": 0.8, "social": 0.1},
            "differences": {},
        },
        "baseline": {
            "source": "fixture-checkpoint-before",
            "identity": identity,
            "scores": {"planning": 0.5, "social": 0.3},
        },
        "family": {
            "name": "all-fixture-cases",
            "member_ids": ["obs-0", "obs-1"],
            "observed_ids": ["obs-0"],
            "source": "fixture-family-v1",
        },
        "residual_mass": 0.1,
        "alignment_assessed": True,
        "thresholds": {
            "tolerance": 1e-12,
            "score_tolerance": 1e-12,
            "support_cut": 2,
            "required_family_coverage": 0.5,
            "coverage_min": 0.8,
            "entropy_max": 0.95,
            "residual_max": 0.2,
        },
        "meta": {
            "confidence_mapping": {
                "kind": "exp_negative_max_deviation",
                "scale": 1.0,
            }
        },
    }


__all__ = ["complete_input", "fixture_run"]
