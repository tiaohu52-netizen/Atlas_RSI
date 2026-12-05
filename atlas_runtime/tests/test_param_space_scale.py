"""参数空间口径（‖scale·B·A‖_F）与不成对 adapter 的失败纪律。

PY-8 之后 ``atlas_runtime.commands.param_space`` 没有第二进程入口，只有
``main(ParamSpaceArgs(...)) -> int``；原先这两个用例用 ``python -m …`` 起子进程
去驱动它，现在直接调同一个函数——**断言的义务一条没减**：
scale 仍必须是 alpha/rank、Gram 范数仍必须等于 2·√2、不成对仍必须失败且不落快照。
"""
import os
import sys

import numpy as np
import pytest
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNTIME = os.path.dirname(HERE)
ROOT = os.path.dirname(RUNTIME)
for _p in (RUNTIME, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from atlas_runtime.commands.param_space import ParamSpaceArgs, main   # noqa: E402
from atlas_runtime.contract import Snapshot                             # noqa: E402

def snapshot_artifacts(root) -> list:
    """输出树里所有**快照产物**（清单 + sidecar + 值 blob）。

    按权威契约判定，不写死某一次布局的具体路径：清单在
    `snapshots/<id>/manifest.json`（另有根上的兼容别名 `manifest.json`），
    blob 在 `objects/<hash[0:2]>/<hash>`（PROTOCOL §2）。
    「失败时不许留下部分快照」这条义务因此不会因为布局再变而失守。
    """
    from pathlib import Path
    base = Path(root)
    if not base.exists():
        return []
    found = [p for p in base.rglob("manifest.json") if p.is_file()]
    objects = base / "objects"
    if objects.is_dir():
        found.extend(p for p in objects.rglob("*") if p.is_file())
    return found


def test_checkpoint_alpha_over_rank_scales_gram_norm(tmp_path):
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'args': {'rank': 2, 'alpha': 4},
                'lora': {'layer.A': torch.eye(2), 'layer.B': torch.eye(2)}}, checkpoint)
    output = tmp_path / 'snapshot'
    torch.set_num_threads(1)                 # 小算子别被多线程同步拖慢（原用例的 OMP_NUM_THREADS=1）
    rc = main(ParamSpaceArgs(ckpt=str(checkpoint), out=str(output)))
    assert rc == 0, rc
    # 通过权威契约读回（Snapshot.load 走 store 布局：清单 → digest → sidecar/值 blob）。
    # 不写死落盘路径：布局再变，这条断言也不用改。
    snap = Snapshot.load(str(output))
    bundle = snap.get('paramspace.delta_norm')
    assert bundle.meta['scale'] == 2.0
    value = np.asarray(bundle.value)
    assert np.allclose(value, [2 * np.sqrt(2)])


def test_unpaired_adapter_fails_instead_of_partial_success(tmp_path):
    checkpoint = tmp_path / 'incomplete.pt'
    torch.save({'args': {'rank': 2, 'alpha': 2}, 'lora': {'layer.A': torch.eye(2)}}, checkpoint)
    out = tmp_path / 'out'
    torch.set_num_threads(1)
    # 原用例看的是子进程 rc != 0 + stderr 里有「不成对」；函数形态下这条义务
    # 就是「抛出带原因的异常，并且不写快照」。
    with pytest.raises(ValueError) as excinfo:
        main(ParamSpaceArgs(ckpt=str(checkpoint), out=str(out)))
    assert '不成对' in str(excinfo.value)
    # 失败时不许留下部分快照（按权威契约判：输出树里不许有任何清单 / sidecar / 值 blob）
    assert not snapshot_artifacts(out), \
        "失败时留下了部分快照产物：%s" % snapshot_artifacts(out)
