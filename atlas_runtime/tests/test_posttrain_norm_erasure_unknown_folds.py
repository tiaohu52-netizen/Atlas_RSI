"""W30：posttrain norm erasure 家族的 default=0 静默折叠必须不存在。

W21 把 G6.1–G6.5 拆到 atlas_runtime/posttrain_norm_erasure_*.py，于是
atlas_runtime/tests/test_specimen_unknown_folds.py 的扫描范围
（atlas_runtime/specimens/**）**看不见**这两个文件了——判据在拆分后对它们失明。

这个文件把那两个点补回来：

* 两处 max(..., default=0.0) 都不许再出现（缺失不折成 0）；
* 空谱 ⇒ 具名错误（不是「最大特征值为 0」）；
* 没有同伴的候选列 ⇒ **没有相干度这个测量**（None），不是「相干度为 0」；
* 字典构造的行为**逐位不变**（第一列仍是第一个合格候选）。
"""
from __future__ import annotations

import math
import random
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from atlas_runtime.posttrain_norm_erasure_leace import _max_eigenvalue
from atlas_runtime.posttrain_norm_erasure_sae import _incoherent_dictionary, _max_coherence

FAMILY = sorted((ROOT / "atlas_runtime").glob("posttrain_norm_erasure_*.py"))
DEFAULT_ZERO = re.compile(r"default\s*=\s*0(\.0)?\b")


def test_the_posttrain_family_has_no_default_zero_fold():
    """两个家族文件里不许再有「缺失折成 0」的写法。"""
    assert FAMILY, "找不到 posttrain_norm_erasure_*.py"
    offenders = []
    for path in FAMILY:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if DEFAULT_ZERO.search(line):
                offenders.append("%s:%d: %s" % (path.name, number, line.strip()))
    assert offenders == [], "缺失折成 0：\n" + "\n".join(offenders)


def test_an_empty_spectrum_is_refused_not_scored_zero():
    """空谱不是「最大特征值为 0」：它是「没有谱」，必须具名拒绝。"""
    with pytest.raises(ValueError, match="unknown, not zero"):
        _max_eigenvalue([])


def test_a_measured_spectrum_still_reports_its_maximum():
    assert _max_eigenvalue([2.0, -5.0, 1.0]) == 2.0


def test_a_candidate_without_peers_has_no_coherence_measurement():
    """没有同伴 ⇒ 没有相干度这个测量（None），不是「相干度为 0」。"""
    assert _max_coherence([1.0, 0.0], []) is None
    assert _max_coherence([1.0, 0.0], [[0.0, 1.0], [1.0, 0.0]]) == 1.0


def test_the_dictionary_construction_is_unchanged():
    """行为不变：第一列仍取第一个合格候选，各列仍是单位向量。"""
    matrix = _incoherent_dictionary(5, 8, seed=611)
    assert len(matrix) == 5 and all(len(row) == 8 for row in matrix)
    for column in range(8):
        norm = math.sqrt(sum(matrix[row][column] ** 2 for row in range(5)))
        assert abs(norm - 1.0) < 1e-12
    rng = random.Random(611)
    first = [rng.gauss(0.0, 1.0) for _ in range(5)]
    norm = math.sqrt(sum(v * v for v in first)) or 1.0
    first = [v / norm for v in first]
    assert [matrix[row][0] for row in range(5)] == first
