"""参数空间口径（‖scale·B·A‖_F）与不成对 adapter 的失败纪律。

PY-8 之后 ``atlas_runtime.commands.param_space`` 没有第二进程入口，只有
``main(ParamSpaceArgs(...)) -> int``；原先这两个用例用 ``python -m …`` 起子进程
去驱动它，现在直接调同一个函数——**断言的义务一条没减**：
scale 仍必须是 alpha/rank、Gram 范数仍必须等于 2·√2、不成对仍必须失败且不落快照。
"""
import json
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


def test_checkpoint_alpha_over_rank_scales_gram_norm(tmp_path):
    checkpoint = tmp_path / 'checkpoint.pt'
    torch.save({'args': {'rank': 2, 'alpha': 4},
                'lora': {'layer.A': torch.eye(2), 'layer.B': torch.eye(2)}}, checkpoint)
    output = tmp_path / 'snapshot'
    torch.set_num_threads(1)                 # 小算子别被多线程同步拖慢（原用例的 OMP_NUM_THREADS=1）
    rc = main(ParamSpaceArgs(ckpt=str(checkpoint), out=str(output)))
    assert rc == 0, rc
    info = json.loads((output / 'bundles' / 'paramspace__delta_norm.json').read_text())
    assert info['meta']['scale'] == 2.0
    data = np.load(output / 'bundles' / 'paramspace__delta_norm.npz')
    assert any(np.allclose(data[k], [2 * np.sqrt(2)]) for k in data.files)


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
    assert not (out / 'manifest.json').exists()        # 失败时不许留下部分快照
    assert not (out / 'bundles').exists()
