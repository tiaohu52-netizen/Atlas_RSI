# py-generated: 由 scripts/gen_python_contract.py 从 `atlas schema --list` 生成，不要手改
"""ARTIFACT_ID_STATES 聚合器：把 _families/ 下按 family 切开的分片合成一张真 dict。

键顺序 == 来源输出（`atlas schema --list` / `atlas schema --versions`）的顺序：
分片条目带原始序号，_families/__init__.py 已按序号归并。
"""
from __future__ import annotations

from ._families import ARTIFACT_ID_STATES_ENTRIES

ARTIFACT_ID_STATES = {key: value for _ordinal, key, value in ARTIFACT_ID_STATES_ENTRIES}
